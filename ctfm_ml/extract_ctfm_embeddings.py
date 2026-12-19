#!/usr/bin/env python3
"""
CT-FM Breath-Invariance Study: Select strictly patient-disjoint NLST cohort, stream CT DICOMs
in disk-safe batches from IDC, preprocess to 128^3 SPL isotropic body-cropped
volumes, extract frozen 3D CT-FM embeddings (SegResEncoder, 512-d final stage
+ multi-scale s3/s4 pooled features), and generate 2 physics-based synthetic
mass-preserving breath warps per training patient (scan 1).

Disk budget: packs batches <= 700 MB (max 14 series) with at most 1 prefetched
batch on disk; deletes raw DICOMs immediately after each batch so peak disk
inside ctfm_ml stays well below 2.5 GB.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from idc_index import IDCClient
from monai.networks.nets.segresnet_ds import SegResEncoder
from safetensors.torch import load_file

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WORK_DIR = BASE_DIR / "ctfm_ml"
WEIGHTS_DIR = WORK_DIR / "weights"
OUT_DIR = WORK_DIR / "data"
TMP_DIR = WORK_DIR / "tmp_dicom"
BATCH_CACHE_DIR = OUT_DIR / "batch_cache"

OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)
BATCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = 128
MAX_BATCH_MB = 700.0
MAX_BATCH_SERIES = 14
RANDOM_SEED = 42


def dir_size_mb(path: Path) -> float:
    total = 0
    if not path.exists():
        return 0.0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total / (1024 ** 2)


def load_ctfm(device: str = "mps") -> SegResEncoder:
    cfg = json.loads((WEIGHTS_DIR / "config.json").read_text())
    model = SegResEncoder(
        spatial_dims=cfg["spatial_dims"],
        in_channels=cfg["in_channels"],
        init_filters=cfg["init_filters"],
        blocks_down=tuple(cfg["blocks_down"]),
        norm="batch",
        act="relu",
    )
    sd = load_file(str(WEIGHTS_DIR / "model.safetensors"))
    res = model.load_state_dict(sd, strict=False)
    assert len(res.missing_keys) == 0, f"Missing keys: {res.missing_keys}"
    assert len(res.unexpected_keys) == 0, f"Unexpected keys: {res.unexpected_keys}"
    print(f"[CT-FM] Loaded {sum(p.numel() for p in model.parameters())/1e6:.2f}M params "
          f"(missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)}) on {device}")
    model.eval().to(device)
    return model


def select_cohort(client: IDCClient) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    df = pd.read_parquet(DATA_DIR / "nlst_same_kernel_pairs.parquet")
    # Non-Toshiba, same scanner (prefer same slice thickness too)
    f = df[(df["mfr_norm_1"] != "TOSHIBA") & (df["same_scanner"] == True) & (df["same_slice"] == True)].copy()
    print(f"[Cohort] Base pool (non-Toshiba, same_scanner, same_slice): {len(f)} pairs, {f['PatientID'].nunique()} pts")

    # Helper: pick 1 random pair per unique patient, excluding already-used PatientIDs
    def sample_unique_patients(sub: pd.DataFrame, n: int, used: set, label: str, sub_stratum: str, reserve: int = 8) -> pd.DataFrame:
        cand = sub[~sub["PatientID"].isin(used)].copy()
        # Shuffle rows first, then keep 1 random pair per patient
        perm = rng.permutation(len(cand))
        cand = cand.iloc[perm].drop_duplicates(subset=["PatientID"], keep="first")
        need = n + reserve
        if len(cand) < n:
            raise RuntimeError(f"Not enough patients for {label}/{sub_stratum}: need {n}, have {len(cand)}")
        take = cand.iloc[:min(need, len(cand))].copy()
        take["split"] = label
        take["sub_stratum"] = sub_stratum
        take["is_reserve"] = False
        if len(take) > n:
            take.iloc[n:, take.columns.get_loc("is_reserve")] = True
        return take

    used: set = set()
    parts = []

    # 1. Breath-only real pairs: |dvol_pct| > 10 and |dmass_pct| < 3 (100 primary + reserves)
    bo = f[(f["dvol_pct"].abs() > 10.0) & (f["dmass_pct"].abs() < 3.0)]
    bo_pool = sample_unique_patients(bo, 100, used, "bo_pool", "bo", reserve=12)
    bo_primary = bo_pool[~bo_pool["is_reserve"]].copy().reset_index(drop=True)
    bo_reserve = bo_pool[bo_pool["is_reserve"]].copy().reset_index(drop=True)
    # Assign 70 train / 15 val / 15 test
    splits = ["train_bo"] * 70 + ["val_bo"] * 15 + ["test_bo"] * 15
    bo_primary["split"] = splits
    used.update(bo_pool["PatientID"].tolist())
    parts.extend([bo_primary, bo_reserve])

    # 2. Extra held-out radiologist-flagged breath_one_only == True (20 primary + reserves)
    bflag = f[f["breath_one_only"] == True]
    bf_pool = sample_unique_patients(bflag, 20, used, "test_bflag", "breath_one_only", reserve=8)
    used.update(bf_pool["PatientID"].tolist())
    parts.append(bf_pool)

    # 3. Downstream disease-eval: fibrosis61_both == True (20 large swing + 20 stable)
    fib = f[f["fibrosis61_both"] == True]
    fib_hi = sample_unique_patients(fib[fib["dvol_pct"].abs() > 10.0], 20, used, "eval_fib_pos", "fib_dvol_gt10", reserve=6)
    used.update(fib_hi["PatientID"].tolist())
    fib_lo = sample_unique_patients(fib[fib["dvol_pct"].abs() < 5.0], 20, used, "eval_fib_pos", "fib_dvol_lt5", reserve=6)
    used.update(fib_lo["PatientID"].tolist())
    parts.extend([fib_hi, fib_lo])

    # 4. Clean negatives: fibrosis61_any==False & emphysema59_any==False & pleural_atel_consol_any==False
    neg = f[(~f["fibrosis61_any"]) & (~f["emphysema59_any"]) & (~f["pleural_atel_consol_any"])]
    neg_hi = sample_unique_patients(neg[neg["dvol_pct"].abs() > 10.0], 20, used, "eval_neg", "neg_dvol_gt10", reserve=6)
    used.update(neg_hi["PatientID"].tolist())
    neg_lo = sample_unique_patients(neg[neg["dvol_pct"].abs() < 5.0], 20, used, "eval_neg", "neg_dvol_lt5", reserve=6)
    used.update(neg_lo["PatientID"].tolist())
    parts.extend([neg_hi, neg_lo])

    all_cand = pd.concat(parts, ignore_index=True)

    # Query IDC index for exact series existence and size (skip any missing or giant > 350MB series)
    all_uids = sorted(set(all_cand["CT_SeriesInstanceUID_1"].tolist() + all_cand["CT_SeriesInstanceUID_2"].tolist()))
    print(f"[Cohort] Querying IDC index for {len(all_uids)} candidate series...")
    chunks = []
    for i in range(0, len(all_uids), 200):
        sub_u = all_uids[i:i + 200]
        q = f"SELECT SeriesInstanceUID, series_size_MB, instanceCount FROM index WHERE SeriesInstanceUID IN ({','.join(repr(u) for u in sub_u)})"
        chunks.append(client.sql_query(q))
    idc_meta = pd.concat(chunks, ignore_index=True).drop_duplicates("SeriesInstanceUID")
    size_map = dict(zip(idc_meta["SeriesInstanceUID"], idc_meta["series_size_MB"]))
    cnt_map = dict(zip(idc_meta["SeriesInstanceUID"], idc_meta["instanceCount"]))

    all_cand["size_mb_1"] = all_cand["CT_SeriesInstanceUID_1"].map(size_map)
    all_cand["size_mb_2"] = all_cand["CT_SeriesInstanceUID_2"].map(size_map)
    all_cand["slices_1"] = all_cand["CT_SeriesInstanceUID_1"].map(cnt_map)
    all_cand["slices_2"] = all_cand["CT_SeriesInstanceUID_2"].map(cnt_map)

    valid = all_cand[
        all_cand["size_mb_1"].notna() & all_cand["size_mb_2"].notna()
        & (all_cand["slices_1"] >= 40) & (all_cand["slices_2"] >= 40)
        & (all_cand["size_mb_1"] <= 260) & (all_cand["size_mb_2"] <= 260)
    ].copy()

    # Rebuild exact primary counts from valid rows (promoting reserves if needed)
    final_parts = []
    def pick_exact(sub: pd.DataFrame, n: int, split_name: str, sub_stratum: str | None = None) -> pd.DataFrame:
        s = sub.sort_values("is_reserve", kind="stable").iloc[:n].copy()
        assert len(s) == n, f"Shortfall for {split_name}/{sub_stratum}: {len(s)} < {n}"
        s["split"] = split_name
        if sub_stratum is not None:
            s["sub_stratum"] = sub_stratum
        s["is_reserve"] = False
        return s

    bo_v = valid[valid["sub_stratum"] == "bo"].sort_values("is_reserve", kind="stable")
    assert len(bo_v) >= 100, f"bo_v shortfall: {len(bo_v)}"
    bo_100 = bo_v.iloc[:100].copy()
    bo_100["split"] = ["train_bo"] * 70 + ["val_bo"] * 15 + ["test_bo"] * 15
    bo_100["is_reserve"] = False
    final_parts.append(bo_100)

    final_parts.append(pick_exact(valid[valid["sub_stratum"] == "breath_one_only"], 20, "test_bflag", "breath_one_only"))
    final_parts.append(pick_exact(valid[valid["sub_stratum"] == "fib_dvol_gt10"], 20, "eval_fib_pos", "fib_dvol_gt10"))
    final_parts.append(pick_exact(valid[valid["sub_stratum"] == "fib_dvol_lt5"], 20, "eval_fib_pos", "fib_dvol_lt5"))
    final_parts.append(pick_exact(valid[valid["sub_stratum"] == "neg_dvol_gt10"], 20, "eval_neg", "neg_dvol_gt10"))
    final_parts.append(pick_exact(valid[valid["sub_stratum"] == "neg_dvol_lt5"], 20, "eval_neg", "neg_dvol_lt5"))

    manifest = pd.concat(final_parts, ignore_index=True)

    # Assert strict PatientID and SeriesInstanceUID disjointness across all splits
    assert manifest["PatientID"].nunique() == len(manifest), "Duplicate PatientID"
    split_sets = {sp: set(g["PatientID"]) for sp, g in manifest.groupby("split")}
    keys = list(split_sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ov = split_sets[keys[i]] & split_sets[keys[j]]
            assert len(ov) == 0, f"Overlap between {keys[i]} and {keys[j]}: {ov}"
    all_s = manifest["CT_SeriesInstanceUID_1"].tolist() + manifest["CT_SeriesInstanceUID_2"].tolist()
    assert len(all_s) == len(set(all_s)), "Duplicate SeriesInstanceUID"

    print("[Cohort] Final manifest counts by split/sub_stratum:")
    print(manifest.groupby(["split", "sub_stratum"]).size().to_string())
    tot_gb = (manifest["size_mb_1"].sum() + manifest["size_mb_2"].sum()) / 1024.0
    print(f"[Cohort] Total patients={len(manifest)}, total series={len(all_s)}, est total DICOM={tot_gb:.2f} GB")
    ev = manifest[manifest["split"].isin(["eval_fib_pos", "eval_neg"])]
    print(f"[Cohort] Eval disease counts: fib_both={ev['fibrosis61_both'].sum()}, fib_any={ev['fibrosis61_any'].sum()}, "
          f"emp_any={ev['emphysema59_any'].sum()}, emp_both={ev['emphysema59_both'].sum()}")
    return manifest


def read_ct_spl(series_dir: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Read DICOM series with SimpleITK, orient to ITK LPS so numpy (Z,Y,X) matches
    MONAI Orientation(axcodes='SPL') exactly (verified bit-for-bit)."""
    reader = sitk.ImageSeriesReader()
    names = reader.GetGDCMSeriesFileNames(str(series_dir))
    if len(names) < 20:
        raise ValueError(f"Too few DICOM slices ({len(names)}) in {series_dir}")
    reader.SetFileNames(names)
    img = reader.Execute()
    img_lps = sitk.DICOMOrient(img, "LPS")
    arr_zyx = sitk.GetArrayFromImage(img_lps).astype(np.float32)  # (S, P, L)
    sx, sy, sz = img_lps.GetSpacing()  # (L, P, S) in mm
    return arr_zyx, (float(sz), float(sy), float(sx))


def largest_cc_mask(mask: np.ndarray) -> np.ndarray:
    labeled, n = ndi.label(mask)
    if n == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == counts.argmax()


def preprocess_to_128_hu(arr_spl: np.ndarray, sp_spl: tuple[float, float, float]) -> tuple[np.ndarray, dict]:
    """Body/thorax foreground crop (largest CC with HU > -500, 10mm margin),
    isotropic physical-aspect-preserving resize + air padding to 128^3 HU."""
    air_p1 = float(np.percentile(arr_spl[::4, ::4, ::4], 1))
    body_vox = arr_spl[::4, ::4, ::4] > -500.0
    if body_vox.sum() < 50:
        raise ValueError("Empty body mask (HU > -500)")
    body_med = float(np.median(arr_spl[::4, ::4, ::4][body_vox]))

    # Fast 2x downsampled mask for robust largest-CC body bbox (drops table & air)
    ds = (arr_spl[::2, ::2, ::2] > -500.0)
    cc = largest_cc_mask(ds)
    coords = np.argwhere(cc)
    if len(coords) < 50:
        raise ValueError("Largest body CC too small")
    z0, y0, x0 = coords.min(axis=0) * 2
    z1, y1, x1 = (coords.max(axis=0) + 1) * 2

    # Add 10mm margin on each side
    mz = int(round(10.0 / sp_spl[0]))
    my = int(round(10.0 / sp_spl[1]))
    mx = int(round(10.0 / sp_spl[2]))
    S, P, L = arr_spl.shape
    z0, z1 = max(0, z0 - mz), min(S, z1 + mz)
    y0, y1 = max(0, y0 - my), min(P, y1 + my)
    x0, x1 = max(0, x0 - mx), min(L, x1 + mx)

    crop = arr_spl[z0:z1, y0:y1, x0:x1]
    crop_mm = np.array([crop.shape[0] * sp_spl[0], crop.shape[1] * sp_spl[1], crop.shape[2] * sp_spl[2]], dtype=np.float32)
    max_mm = float(crop_mm.max())
    iso_mm = max_mm / TARGET_SIZE

    # Target resized shape preserving exact physical aspect ratio
    new_shape = np.clip(np.round(crop_mm / iso_mm).astype(int), 1, TARGET_SIZE)
    t = torch.from_numpy(crop)[None, None]  # (1,1,D,H,W)
    resized = F.interpolate(t, size=tuple(int(v) for v in new_shape), mode="trilinear", align_corners=False)[0, 0].numpy()

    # Center-pad symmetrically with air (-1024 HU)
    out = np.full((TARGET_SIZE, TARGET_SIZE, TARGET_SIZE), -1024.0, dtype=np.float32)
    starts = [(TARGET_SIZE - int(new_shape[k])) // 2 for k in range(3)]
    out[
        starts[0]:starts[0] + int(new_shape[0]),
        starts[1]:starts[1] + int(new_shape[1]),
        starts[2]:starts[2] + int(new_shape[2]),
    ] = resized

    info = {
        "orig_slices": int(S),
        "orig_sp_z": float(sp_spl[0]),
        "orig_sp_xy": float(sp_spl[2]),
        "crop_mm_z": float(crop_mm[0]),
        "crop_mm_y": float(crop_mm[1]),
        "crop_mm_x": float(crop_mm[2]),
        "iso_mm": float(iso_mm),
        "air_p1": air_p1,
        "body_med_hu": body_med,
    }
    return out, info


def estimate_lung_mask(hu_128: np.ndarray) -> np.ndarray:
    """Interior lung mask on 128^3 HU volume: 2D axial border flood-fill so the
    open superior trachea / inferior cut plane cannot leak exterior air into the lungs."""
    air = hu_128 <= -320.0
    interior = np.zeros_like(air, dtype=bool)
    for z in range(air.shape[0]):
        sl = air[z]
        if not sl.any():
            continue
        lab, _ = ndi.label(sl)
        border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])
        ext_ids = np.unique(border)
        ext_ids = ext_ids[ext_ids != 0]
        interior[z] = sl & (~np.isin(lab, ext_ids))
    # Keep large 3D connected components (>= 500 voxels ~ 11 mL at 2.8mm iso)
    lab3, n3 = ndi.label(interior)
    if n3 == 0:
        return (hu_128 > -990.0) & (hu_128 < -250.0)
    counts = np.bincount(lab3.ravel())
    counts[0] = 0
    keep = np.where(counts >= 500)[0]
    if len(keep) == 0:
        keep = [int(counts.argmax())]
    mask = np.isin(lab3, keep) & (hu_128 >= -1000.0)
    # Rare open-abdomen artifacts at the bottom of the thorax are not removed here
    return mask


def synthetic_mass_preserving_warp(hu_128: np.ndarray, vol_scale: float) -> tuple[np.ndarray, dict]:
    """Apply physical synthetic breath warp with volume change dV/V = vol_scale - 1.
    Uses anisotropic expansion (s_z = s^0.60 diaphragm SI + s_y = s^0.20 + s_x = s^0.20)
    centered on the lung centroid, with mass-preserving HU dilution inside lung parenchyma:
      (HU + 1000)_new = (HU + 1000)_old / s
    so air (-1000 HU) stays -1000 HU while lung tissue density drops on inspiration
    and rises on expiration, conserving total lung tissue mass.
    """
    mask = estimate_lung_mask(hu_128)
    coords = np.argwhere(mask)
    if len(coords) < 200:
        # Fallback to volume center
        center = np.array([TARGET_SIZE / 2.0] * 3, dtype=np.float32)
    else:
        center = coords.mean(axis=0).astype(np.float32)

    # Pre-warp lung mass (proportional to sum((HU+1000)/1000))
    pre_vol = float(mask.sum())
    pre_mass = float(((np.clip(hu_128[mask], -1000.0, 2048.0) + 1000.0) / 1000.0).sum())

    # Apply exact mass-preserving dilution inside lung parenchyma in source space before spatial resampling
    rho = np.clip(hu_128 + 1000.0, 0.0, 3048.0)
    hu_diluted = (rho / vol_scale) - 1000.0
    hu_src = np.where(mask, hu_diluted, hu_128).astype(np.float32)

    # Spatial scaling factors (product = vol_scale)
    sz = vol_scale ** 0.60
    sy = vol_scale ** 0.20
    sx = vol_scale ** 0.20

    # Inverse mapping for grid_sample: normalized grid [-1, 1], axes order (x=L, y=P, z=S)
    c_norm = (center / (TARGET_SIZE - 1.0)) * 2.0 - 1.0  # (z, y, x)
    g = torch.linspace(-1.0, 1.0, TARGET_SIZE)
    zz, yy, xx = torch.meshgrid(g, g, g, indexing="ij")
    zz_in = (zz - float(c_norm[0])) / sz + float(c_norm[0])
    yy_in = (yy - float(c_norm[1])) / sy + float(c_norm[1])
    xx_in = (xx - float(c_norm[2])) / sx + float(c_norm[2])
    grid = torch.stack([xx_in, yy_in, zz_in], dim=-1).unsqueeze(0)  # (1, D, H, W, 3)

    t_in = torch.from_numpy(hu_src)[None, None]
    warped_hu = F.grid_sample(t_in, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0].numpy()

    # Warp binary mask with nearest-neighbor (exact volume check) & check mass conservation
    m_in = torch.from_numpy(mask.astype(np.float32))[None, None]
    warped_m_nn = F.grid_sample(m_in, grid, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0].numpy() > 0.5
    post_vol = float(warped_m_nn.sum())
    # Pure interior check (avoids chest-wall HU=0 bilinear bleed across pleural boundary)
    hu_warped_src_nn = F.grid_sample(t_in, grid, mode="nearest", padding_mode="border", align_corners=True)[0, 0].numpy()
    post_mass_exact = float(((np.clip(hu_warped_src_nn[warped_m_nn], -1000.0, 2048.0) + 1000.0) / 1000.0).sum())
    post_mass_bilin = float(((np.clip(warped_hu[warped_m_nn], -1000.0, 2048.0) + 1000.0) / 1000.0).sum())

    dvol_sim = (post_vol / max(pre_vol, 1.0) - 1.0) * 100.0
    dmass_sim = (post_mass_exact / max(pre_mass, 1e-6) - 1.0) * 100.0
    dmass_bilin = (post_mass_bilin / max(pre_mass, 1e-6) - 1.0) * 100.0
    return warped_hu.astype(np.float32), {
        "target_s": float(vol_scale),
        "dvol_sim_pct": float(dvol_sim),
        "dmass_sim_pct": float(dmass_sim),
        "dmass_bilin_pct": float(dmass_bilin),
        "pre_lung_vox": int(pre_vol),
        "post_lung_vox": int(post_vol),
    }


def hu_to_ctfm_tensor(hu_128: np.ndarray, device: str) -> torch.Tensor:
    norm = (np.clip(hu_128, -1024.0, 2048.0) + 1024.0) / 3072.0
    return torch.from_numpy(norm.astype(np.float32))[None, None].to(device)


@torch.no_grad()
def extract_pyramid_embs(model: SegResEncoder, hu_128: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = hu_to_ctfm_tensor(hu_128, device)
    feats = model(x)
    s3 = F.adaptive_avg_pool3d(feats[-3], 1).squeeze().cpu().numpy().astype(np.float32)  # 128-d
    s4 = F.adaptive_avg_pool3d(feats[-2], 1).squeeze().cpu().numpy().astype(np.float32)  # 256-d
    s5 = F.adaptive_avg_pool3d(feats[-1], 1).squeeze().cpu().numpy().astype(np.float32)  # 512-d
    return s5, s4, s3


def build_batches(manifest: pd.DataFrame) -> list[list[tuple[str, float]]]:
    """Pack all 400 series into disk-safe batches <= MAX_BATCH_MB and <= MAX_BATCH_SERIES."""
    rows = []
    for _, r in manifest.iterrows():
        rows.append((r["CT_SeriesInstanceUID_1"], float(r["size_mb_1"])))
        rows.append((r["CT_SeriesInstanceUID_2"], float(r["size_mb_2"])))
    batches: list[list[tuple[str, float]]] = []
    cur: list[tuple[str, float]] = []
    cur_mb = 0.0
    for uid, mb in rows:
        if cur and (cur_mb + mb > MAX_BATCH_MB or len(cur) >= MAX_BATCH_SERIES):
            batches.append(cur)
            cur = []
            cur_mb = 0.0
        cur.append((uid, mb))
        cur_mb += mb
    if cur:
        batches.append(cur)
    return batches


S5CMD_BIN = os.environ.get("S5CMD_BIN") or shutil.which("s5cmd") or str(Path(sys.executable).with_name("s5cmd"))


def query_aws_urls(client: IDCClient, uids: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for i in range(0, len(uids), 200):
        sub = uids[i:i + 200]
        q = f"SELECT SeriesInstanceUID, series_aws_url FROM index WHERE SeriesInstanceUID IN ({','.join(repr(u) for u in sub)})"
        df = client.sql_query(q)
        for _, r in df.iterrows():
            out[r["SeriesInstanceUID"]] = r["series_aws_url"]
    return out


def download_batch(url_map: dict[str, str], batch_idx: int, uids: list[str]) -> tuple[Path, float]:
    """Download a batch via s5cmd with bounded --numworkers 16 (avoids 256-worker
    NAT/TCP stalls and straggler hangs on macOS)."""
    t0 = time.perf_counter()
    bdir = TMP_DIR / f"batch_{batch_idx:03d}"
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    lines = []
    for u in uids:
        sdir = bdir / u
        sdir.mkdir(parents=True, exist_ok=True)
        lines.append(f"cp {url_map[u]} {sdir}/\n")
    with tempfile.NamedTemporaryFile("w", suffix=".s5cmd", delete=False) as tf:
        tf.writelines(lines)
        cmdfile = tf.name
    try:
        try:
            proc = subprocess.run(
                [S5CMD_BIN, "--no-sign-request", "--numworkers", "16", "--retry-count", "3", "run", cmdfile],
                capture_output=True, text=True, timeout=150,
            )
            if proc.returncode != 0:
                print(f"[WARN] Batch {batch_idx} s5cmd rc={proc.returncode}: {proc.stderr[:250]}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[WARN] Batch {batch_idx} s5cmd timed out at 150s; retrying missing series individually", flush=True)
            for u in uids:
                sdir = bdir / u
                if not any(sdir.iterdir()):
                    try:
                        subprocess.run(
                            [S5CMD_BIN, "--no-sign-request", "--numworkers", "8", "--retry-count", "2", "cp", url_map[u], f"{sdir}/"],
                            capture_output=True, text=True, timeout=60,
                        )
                    except subprocess.TimeoutExpired:
                        print(f"[WARN] Series {u[-12:]} timed out individually", flush=True)
    finally:
        if os.path.exists(cmdfile):
            os.unlink(cmdfile)
    return bdir, time.perf_counter() - t0


def main() -> None:
    t_start = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = load_ctfm(device)
    client = IDCClient()

    manifest_path = OUT_DIR / "manifest.parquet"
    if manifest_path.exists():
        print(f"[Cohort] Loading existing manifest: {manifest_path}")
        manifest = pd.read_parquet(manifest_path)
    else:
        manifest = select_cohort(client)
        manifest.to_parquet(manifest_path, index=False)

    # Identify training scan-1 UIDs for synthetic mass-preserving warps
    train_scan1_map = {}
    train_rows = manifest[manifest["split"] == "train_bo"].reset_index(drop=True)
    rng_w = np.random.default_rng(12345)
    for i, r in train_rows.iterrows():
        # Balanced: 1 inspiration (+10%..+18%) and 1 expiration (-10%..-18%) per patient
        mag_in = float(rng_w.uniform(0.10, 0.18))
        mag_ex = float(rng_w.uniform(0.10, 0.18))
        scales = [1.0 + mag_in, 1.0 - mag_ex]
        if i % 2 == 1:
            scales = scales[::-1]
        train_scan1_map[r["CT_SeriesInstanceUID_1"]] = (int(r["PatientID"]), scales)

    batches = build_batches(manifest)
    print(f"[Run] {len(batches)} batches packed (max {MAX_BATCH_MB} MB / {MAX_BATCH_SERIES} series per batch)")

    # Clean stale tmp_dicom before starting
    if TMP_DIR.exists():
        for p in TMP_DIR.iterdir():
            shutil.rmtree(p) if p.is_dir() else p.unlink()

    all_s5: dict[str, np.ndarray] = {}
    all_s4: dict[str, np.ndarray] = {}
    all_s3: dict[str, np.ndarray] = {}
    scan_meta: dict[str, dict] = {}
    warp_records: list[dict] = []
    warp_s5: dict[str, list[np.ndarray]] = {}
    warp_s4: dict[str, list[np.ndarray]] = {}
    warp_s3: dict[str, list[np.ndarray]] = {}
    failures: list[tuple[str, str]] = []
    peak_ctfm_mb = 0.0

    # Filter out already-cached batches (for resumability)
    pending_indices = []
    for b_idx, batch in enumerate(batches):
        cpath = BATCH_CACHE_DIR / f"batch_{b_idx:03d}.npz"
        jpath = BATCH_CACHE_DIR / f"batch_{b_idx:03d}.json"
        if cpath.exists() and jpath.exists():
            d = np.load(cpath)
            m = json.loads(jpath.read_text())
            for uid in m["uids"]:
                all_s5[uid] = d[f"s5_{uid}"]
                all_s4[uid] = d[f"s4_{uid}"]
                all_s3[uid] = d[f"s3_{uid}"]
                scan_meta[uid] = m["scan_meta"][uid]
            for wr in m["warp_records"]:
                uid = wr["uid"]
                w_idx = wr["warp_idx"]
                warp_records.append(wr)
                warp_s5.setdefault(uid, [None, None])[w_idx] = d[f"ws5_{uid}_{w_idx}"]
                warp_s4.setdefault(uid, [None, None])[w_idx] = d[f"ws4_{uid}_{w_idx}"]
                warp_s3.setdefault(uid, [None, None])[w_idx] = d[f"ws3_{uid}_{w_idx}"]
        else:
            pending_indices.append(b_idx)

    print(f"[Run] Cached batches: {len(batches) - len(pending_indices)}, pending: {len(pending_indices)}")

    if pending_indices:
        all_manifest_uids = sorted(set(manifest["CT_SeriesInstanceUID_1"].tolist() + manifest["CT_SeriesInstanceUID_2"].tolist()))
        url_map = query_aws_urls(client, all_manifest_uids)
        print(f"[Run] Queried {len(url_map)}/{len(all_manifest_uids)} S3 URLs; using s5cmd --numworkers 16", flush=True)

        with ThreadPoolExecutor(max_workers=1) as pool:
            first_b = pending_indices[0]
            next_fut = pool.submit(download_batch, url_map, first_b, [u for u, _ in batches[first_b]])

            for pos, b_idx in enumerate(pending_indices):
                t_b = time.perf_counter()
                uids = [u for u, _ in batches[b_idx]]
                b_mb = sum(mb for _, mb in batches[b_idx])
                bdir, dl_s = next_fut.result()

                # Prefetch next batch while GPU processes current batch
                if pos + 1 < len(pending_indices):
                    nb = pending_indices[pos + 1]
                    next_fut = pool.submit(download_batch, url_map, nb, [u for u, _ in batches[nb]])

                b_arrays = {}
                b_meta = {"uids": [], "scan_meta": {}, "warp_records": []}
                gpu_ms_list = []

                for uid in uids:
                    sdir = bdir / uid
                    try:
                        arr_spl, sp_spl = read_ct_spl(sdir)
                        hu_128, info = preprocess_to_128_hu(arr_spl, sp_spl)
                        t0 = time.perf_counter()
                        s5, s4, s3 = extract_pyramid_embs(model, hu_128, device)
                        if device == "mps":
                            torch.mps.synchronize()
                        gpu_ms_list.append((time.perf_counter() - t0) * 1000.0)

                        assert np.isfinite(s5).all(), f"Non-finite s5 for {uid}"
                        b_arrays[f"s5_{uid}"] = s5
                        b_arrays[f"s4_{uid}"] = s4
                        b_arrays[f"s3_{uid}"] = s3
                        b_meta["uids"].append(uid)
                        b_meta["scan_meta"][uid] = info

                        all_s5[uid] = s5
                        all_s4[uid] = s4
                        all_s3[uid] = s3
                        scan_meta[uid] = info

                        if uid in train_scan1_map:
                            pid, scales = train_scan1_map[uid]
                            for w_idx, sc in enumerate(scales):
                                w_hu, w_info = synthetic_mass_preserving_warp(hu_128, sc)
                                ws5, ws4, ws3 = extract_pyramid_embs(model, w_hu, device)
                                assert np.isfinite(ws5).all(), f"Non-finite warp s5 for {uid}"
                                b_arrays[f"ws5_{uid}_{w_idx}"] = ws5
                                b_arrays[f"ws4_{uid}_{w_idx}"] = ws4
                                b_arrays[f"ws3_{uid}_{w_idx}"] = ws3
                                wr = {"uid": uid, "PatientID": pid, "warp_idx": w_idx, **w_info}
                                b_meta["warp_records"].append(wr)
                                warp_records.append(wr)
                                warp_s5.setdefault(uid, [None, None])[w_idx] = ws5
                                warp_s4.setdefault(uid, [None, None])[w_idx] = ws4
                                warp_s3.setdefault(uid, [None, None])[w_idx] = ws3
                    except Exception as e:
                        print(f"[WARN] Batch {b_idx} UID {uid[-12:]} failed: {e}", flush=True)
                        failures.append((uid, str(e)))

                # Delete the raw DICOMs before moving on
                shutil.rmtree(bdir, ignore_errors=True)
                if device == "mps":
                    torch.mps.empty_cache()

                # Save compact batch cache
                np.savez_compressed(BATCH_CACHE_DIR / f"batch_{b_idx:03d}.npz", **b_arrays)
                (BATCH_CACHE_DIR / f"batch_{b_idx:03d}.json").write_text(json.dumps(b_meta))

                cur_mb = dir_size_mb(WORK_DIR)
                peak_ctfm_mb = max(peak_ctfm_mb, cur_mb)
                elapsed = time.perf_counter() - t_start
                avg_gpu = float(np.mean(gpu_ms_list)) if gpu_ms_list else 0.0
                print(
                    f"[Batch {b_idx+1:02d}/{len(batches)}] {len(b_meta['uids'])}/{len(uids)} ok "
                    f"({b_mb:.0f} MB in {dl_s:.1f}s = {b_mb/max(dl_s,0.1):.1f} MB/s, "
                    f"{len(b_meta['warp_records'])} warps, gpu={avg_gpu:.0f}ms/vol, "
                    f"wall={time.perf_counter()-t_b:.1f}s, disk={cur_mb:.0f}MB, elapsed={elapsed/60:.1f}m)",
                    flush=True,
                )

    # Assemble clean aligned arrays aligned strictly to manifest order (dropping any rare failed pair)
    ok_mask = [
        (r["CT_SeriesInstanceUID_1"] in all_s5) and (r["CT_SeriesInstanceUID_2"] in all_s5)
        for _, r in manifest.iterrows()
    ]
    manifest_ok = manifest[ok_mask].reset_index(drop=True)
    if len(manifest_ok) < len(manifest):
        print(f"[WARN] Dropped {len(manifest) - len(manifest_ok)} failed pairs; remaining={len(manifest_ok)}")

    # Verify warp completeness for train_bo
    tr_ok = manifest_ok[manifest_ok["split"] == "train_bo"]
    tr_uids_with_warps = [u for u in tr_ok["CT_SeriesInstanceUID_1"] if u in warp_s5 and all(v is not None for v in warp_s5[u])]
    assert len(tr_uids_with_warps) == len(tr_ok), f"Missing warps: {len(tr_uids_with_warps)}/{len(tr_ok)}"

    # Save HU / spacing metadata onto manifest
    for k in ["orig_slices", "orig_sp_z", "orig_sp_xy", "iso_mm", "air_p1", "body_med_hu"]:
        manifest_ok[f"{k}_1"] = [scan_meta[u][k] for u in manifest_ok["CT_SeriesInstanceUID_1"]]
        manifest_ok[f"{k}_2"] = [scan_meta[u][k] for u in manifest_ok["CT_SeriesInstanceUID_2"]]

    emb_s5_1 = np.stack([all_s5[u] for u in manifest_ok["CT_SeriesInstanceUID_1"]], axis=0)
    emb_s5_2 = np.stack([all_s5[u] for u in manifest_ok["CT_SeriesInstanceUID_2"]], axis=0)
    emb_s4_1 = np.stack([all_s4[u] for u in manifest_ok["CT_SeriesInstanceUID_1"]], axis=0)
    emb_s4_2 = np.stack([all_s4[u] for u in manifest_ok["CT_SeriesInstanceUID_2"]], axis=0)
    emb_s3_1 = np.stack([all_s3[u] for u in manifest_ok["CT_SeriesInstanceUID_1"]], axis=0)
    emb_s3_2 = np.stack([all_s3[u] for u in manifest_ok["CT_SeriesInstanceUID_2"]], axis=0)

    train_pids = tr_ok["PatientID"].to_numpy()
    train_s1_uids = tr_ok["CT_SeriesInstanceUID_1"].tolist()
    warp_pids = np.repeat(train_pids, 2)
    warp_idx_arr = np.tile(np.array([0, 1]), len(train_pids))
    warp_s5_arr = np.stack([warp_s5[u][w] for u in train_s1_uids for w in (0, 1)], axis=0)
    warp_s4_arr = np.stack([warp_s4[u][w] for u in train_s1_uids for w in (0, 1)], axis=0)
    warp_s3_arr = np.stack([warp_s3[u][w] for u in train_s1_uids for w in (0, 1)], axis=0)
    # Matching original scan-1 index in manifest_ok for each warp
    uid_to_row = {u: i for i, u in enumerate(manifest_ok["CT_SeriesInstanceUID_1"])}
    warp_orig_row = np.array([uid_to_row[u] for u in train_s1_uids for _ in (0, 1)], dtype=np.int64)

    # Sanity checks: zero NaNs/Infs, strict disjointness
    for name, arr in [
        ("emb_s5_1", emb_s5_1), ("emb_s5_2", emb_s5_2),
        ("warp_s5", warp_s5_arr), ("emb_s4_1", emb_s4_1), ("emb_s3_1", emb_s3_1),
    ]:
        assert np.isfinite(arr).all(), f"Non-finite values in {name}"
    assert manifest_ok["PatientID"].nunique() == len(manifest_ok)

    # Final save
    manifest_ok.to_parquet(manifest_path, index=False)
    warp_df = pd.DataFrame(warp_records)
    warp_df.to_parquet(OUT_DIR / "warp_manifest.parquet", index=False)
    np.savez_compressed(
        OUT_DIR / "ctfm_embeddings.npz",
        patient_id=manifest_ok["PatientID"].to_numpy(),
        split=manifest_ok["split"].to_numpy(dtype=str),
        sub_stratum=manifest_ok["sub_stratum"].to_numpy(dtype=str),
        emb_s5_1=emb_s5_1,
        emb_s5_2=emb_s5_2,
        emb_s4_1=emb_s4_1,
        emb_s4_2=emb_s4_2,
        emb_s3_1=emb_s3_1,
        emb_s3_2=emb_s3_2,
        warp_patient_id=warp_pids,
        warp_orig_row=warp_orig_row,
        warp_idx=warp_idx_arr,
        warp_s5=warp_s5_arr,
        warp_s4=warp_s4_arr,
        warp_s3=warp_s3_arr,
    )

    # Summary stats JSON
    summary = {
        "n_patients": int(len(manifest_ok)),
        "n_scans": int(2 * len(manifest_ok)),
        "n_warps": int(len(warp_s5_arr)),
        "failures": failures,
        "split_counts": manifest_ok["split"].value_counts().to_dict(),
        "sub_stratum_counts": manifest_ok["sub_stratum"].value_counts().to_dict(),
        "hu_air_p1_median": float(np.median(manifest_ok["air_p1_1"])),
        "hu_body_med_median": float(np.median(manifest_ok["body_med_hu_1"])),
        "iso_mm_median": float(np.median(manifest_ok["iso_mm_1"])),
        "iso_mm_iqr": [float(np.percentile(manifest_ok["iso_mm_1"], 25)), float(np.percentile(manifest_ok["iso_mm_1"], 75))],
        "warp_abs_dvol_sim_mean": float(warp_df["dvol_sim_pct"].abs().mean()),
        "warp_dvol_sim_range": [float(warp_df["dvol_sim_pct"].min()), float(warp_df["dvol_sim_pct"].max())],
        "warp_abs_dmass_sim_mean": float(warp_df["dmass_sim_pct"].abs().mean()),
        "warp_dmass_sim_max": float(warp_df["dmass_sim_pct"].abs().max()),
        "peak_ctfm_dir_mb": float(peak_ctfm_mb),
        "final_ctfm_dir_mb": float(dir_size_mb(WORK_DIR)),
        "total_runtime_sec": float(time.perf_counter() - t_start),
        "device": device,
        "emb_s5_shape": list(emb_s5_1.shape),
        "emb_s5_mean_std": float(emb_s5_1.std(axis=0).mean()),
    }
    (OUT_DIR / "extraction_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EXTRACTION COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
