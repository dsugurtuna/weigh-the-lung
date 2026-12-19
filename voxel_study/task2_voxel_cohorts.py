"""Task 2 (Cohorts A, B, C): Real 3D CT voxel validation on NLST + TotalSegmentator SEG.

Selects:
  - Cohort A (fibrosis61_both, G/S/P same-scanner): 40 pairs (25 |dV|>10%, 15 |dV|<5%, balanced GE/Siemens/Philips)
  - Cohort B (breath_one_only, G/S/P): 20 pairs (unbiased random sample excluding Cohort A patients)
  - Cohort C (Toshiba Aquilion same-scanner): 10 pairs (unbiased random sample, audits corner air vs trachea vs aorta)

Downloads in batches of 5 pairs (10 CTs + 10 SEGs, ~1.0-1.5 GB peak), asserts PyRadiomics alignment
(<2% volume, <5 HU mean HU) on EVERY scan, extracts all voxel metrics, appends to CSV, and IMMEDIATELY
deletes each batch's raw DICOMs.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import idc_index
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dicom_utils as du

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
TMP_ROOT = BASE / "tmp_dicom"
OUT_CSV = DATA_DIR / "voxel_metrics_nlst.csv"
MANIFEST_CSV = DATA_DIR / "nlst_cohort_manifest.csv"
S5CMD_BIN = os.environ.get("S5CMD_BIN") or shutil.which("s5cmd") or str(Path(sys.executable).with_name("s5cmd"))
SEED = 20261219
BATCH_PAIRS = 2


def s5cmd_download(uid_to_url: dict[str, str], uid_to_mod: dict[str, str], uids: list[str], out_dir: Path, numworkers: int = 16, timeout_s: int = 600) -> list[str]:
    """Download DICOM series via bounded s5cmd (--numworkers 16 --retry-count 3) with timeout."""
    lines = []
    for uid in uids:
        if uid not in uid_to_url:
            continue
        prefix = uid_to_mod.get(uid, "CT")
        dest = out_dir / f"{prefix}_{uid}"
        dest.mkdir(parents=True, exist_ok=True)
        # Skip if already downloaded non-empty (ignore partial temp files ending in digits after .dcm)
        existing = [f for f in dest.glob("*") if f.is_file() and f.name.endswith(".dcm")]
        if existing:
            continue
        lines.append(f'cp {uid_to_url[uid]} "{dest}/"')
    if not lines:
        return []
    with tempfile.NamedTemporaryFile("w", suffix=".s5cmd", delete=False) as tf:
        tf.write("\n".join(lines) + "\n")
        tpath = tf.name
    try:
        # Try AWS S3 first, fallback to GCS on failure/timeout
        for endpoint, bucket_src, bucket_dst in [
            ("https://s3.amazonaws.com", "s3://idc-open-data/", "s3://idc-open-data/"),
            ("https://storage.googleapis.com", "s3://idc-open-data/", "s3://idc-open-data/"),
        ]:
            cmd = [
                S5CMD_BIN,
                "--no-sign-request",
                "--numworkers", str(numworkers),
                "--retry-count", "3",
                "--endpoint-url", endpoint,
                "run", tpath,
            ]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
                if p.returncode == 0:
                    return []
                print(f"  s5cmd rc={p.returncode} on {endpoint}: {p.stderr[:240]}", flush=True)
            except subprocess.TimeoutExpired:
                print(f"  s5cmd timeout ({timeout_s}s) on {endpoint}, cleaning partial files...", flush=True)
                for f in out_dir.rglob("*.dcm[0-9]*"):
                    f.unlink(missing_ok=True)
        return uids
    finally:
        Path(tpath).unlink(missing_ok=True)


def dir_size_mb(path: Path) -> float:
    total = 0
    if not path.exists():
        return 0.0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total / (1024.0 * 1024.0)


def select_cohorts(pairs: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    valid_seg = pairs["seg_uid_1"].notna() & pairs["seg_uid_2"].notna() & (pairs["trach_median_1"].notna()) & (pairs["trach_median_2"].notna()) & (pairs["aorta_median_1"].notna()) & (pairs["aorta_median_2"].notna())
    p = pairs[valid_seg].copy()

    gsp_same = p["mfr_norm_1"].isin(["GE MEDICAL SYSTEMS", "SIEMENS", "PHILIPS"]) & p["same_scanner"]
    chosen = []
    used_pts: set[str] = set()

    def sample_balanced(df_pool: pd.DataFrame, quotas: dict[str, int], cohort: str, subtag: str) -> None:
        for mfr, q in quotas.items():
            sub = df_pool[(df_pool["mfr_norm_1"] == mfr) & (~df_pool["PatientID"].isin(used_pts))].copy()
            # Ensure 1 pair per unique patient
            sub = sub.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))).drop_duplicates("PatientID")
            take = sub.head(q).copy()
            if len(take) < q:
                print(f"WARNING: {cohort}/{subtag}/{mfr} only had {len(take)} < {q}")
            take["cohort"] = cohort
            take["cohort_subtag"] = subtag
            used_pts.update(take["PatientID"].tolist())
            chosen.append(take)

    # Cohort A: 25 with |dV| > 10% (9 GE, 8 Siemens, 8 Philips) + 15 with |dV| < 5% (5, 5, 5)
    pool_a_hi = p[gsp_same & p["fibrosis61_both"] & (p["dvol_pct"].abs() > 10.0)]
    pool_a_lo = p[gsp_same & p["fibrosis61_both"] & (p["dvol_pct"].abs() < 5.0)]
    sample_balanced(pool_a_hi, {"GE MEDICAL SYSTEMS": 9, "SIEMENS": 8, "PHILIPS": 8}, "A_fib61_both", "abs_dV_gt_10")
    sample_balanced(pool_a_lo, {"GE MEDICAL SYSTEMS": 5, "SIEMENS": 5, "PHILIPS": 5}, "A_fib61_both", "abs_dV_lt_5")

    # Cohort B: 20 breath_one_only G/S/P (unbiased within vendor balance: 8 GE, 8 Siemens, 4 Philips)
    pool_b = p[p["breath_one_only"] & p["mfr_norm_1"].isin(["GE MEDICAL SYSTEMS", "SIEMENS", "PHILIPS"])]
    sample_balanced(pool_b, {"GE MEDICAL SYSTEMS": 8, "SIEMENS": 8, "PHILIPS": 4}, "B_breath_submax", "breath_one_only")

    # Cohort C: 10 Toshiba Aquilion same-scanner (unbiased random: 8 FC51, 2 FC10 matching ~82/18 mix)
    pool_c = p[(p["mfr_norm_1"] == "TOSHIBA") & p["same_scanner"] & (~p["PatientID"].isin(used_pts))]
    pool_c = pool_c.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))).drop_duplicates("PatientID")
    fc51 = pool_c[pool_c["kernel_norm_1"] == "FC51"].head(8)
    fc10 = pool_c[pool_c["kernel_norm_1"] == "FC10"].head(2)
    take_c = pd.concat([fc51, fc10], ignore_index=True)
    take_c["cohort"] = "C_toshiba_audit"
    take_c["cohort_subtag"] = take_c["kernel_norm_1"]
    chosen.append(take_c)

    out = pd.concat(chosen, ignore_index=True)
    out["pair_id"] = [f"{r['cohort'][:1]}_{i:03d}" for i, r in out.iterrows()]
    return out


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)

    if MANIFEST_CSV.exists():
        manifest = pd.read_csv(MANIFEST_CSV, dtype={"PatientID": str})
        print(f"Loaded existing manifest: {len(manifest)} pairs")
    else:
        pairs = pd.read_parquet(DATA_DIR / "nlst_pairs_with_seg.parquet")
        manifest = select_cohorts(pairs)
        manifest.to_csv(MANIFEST_CSV, index=False)
        print(f"Saved manifest: {len(manifest)} pairs")
    print(manifest.groupby(["cohort", "cohort_subtag", "mfr_norm_1"]).size().to_string())

    done_keys: set[tuple[str, int]] = set()
    rows: list[dict] = []
    if OUT_CSV.exists():
        existing = pd.read_csv(OUT_CSV, dtype={"patient_id": str})
        rows = existing.to_dict("records")
        for r in rows:
            done_keys.add((str(r["pair_id"]), int(r["visit"])))
        print(f"Resuming with {len(rows)} completed scans ({len(done_keys)} keys)")

    todo_indices = [
        i for i, r in manifest.iterrows()
        if (str(r["pair_id"]), 1) not in done_keys or (str(r["pair_id"]), 2) not in done_keys
    ]
    print(f"Pairs remaining: {len(todo_indices)} / {len(manifest)}")

    client = idc_index.IDCClient()
    idx_df = client.index[["SeriesInstanceUID", "series_aws_url", "Modality"]].copy()
    uid_to_url = dict(zip(idx_df["SeriesInstanceUID"].astype(str), idx_df["series_aws_url"].astype(str)))
    uid_to_mod = dict(zip(idx_df["SeriesInstanceUID"].astype(str), idx_df["Modality"].astype(str)))
    del idx_df
    peak_mb = 0.0
    t_start = time.time()

    for bstart in range(0, len(todo_indices), BATCH_PAIRS):
        b_idx = todo_indices[bstart : bstart + BATCH_PAIRS]
        b_df = manifest.loc[b_idx]
        batch_dir = TMP_ROOT / f"nlst_batch_{bstart // BATCH_PAIRS:02d}"
        du.safe_rmtree(batch_dir)
        batch_dir.mkdir(parents=True, exist_ok=True)

        uids = []
        for _, r in b_df.iterrows():
            for k in ["1", "2"]:
                if (str(r["pair_id"]), int(k)) not in done_keys:
                    uids.append(str(r[f"CT_SeriesInstanceUID_{k}"]))
                    uids.append(str(r[f"seg_uid_{k}"]))
        uids = list(dict.fromkeys(uids))

        print(f"\n[Batch {bstart // BATCH_PAIRS + 1}/{(len(todo_indices)+BATCH_PAIRS-1)//BATCH_PAIRS}] Downloading {len(b_df)} pairs ({len(uids)} series)...", flush=True)
        t0 = time.time()
        try:
            s5cmd_download(uid_to_url, uid_to_mod, uids, batch_dir, numworkers=8, timeout_s=480)
            dl_mb = dir_size_mb(batch_dir)
            peak_mb = max(peak_mb, dl_mb)
            print(f"  Downloaded {dl_mb:.1f} MB in {time.time() - t0:.1f}s (peak={peak_mb:.1f} MB)", flush=True)
            if dl_mb > 2400:
                print(f"  WARNING: batch size {dl_mb:.1f} MB near 2.5 GB limit")

            for _, r in b_df.iterrows():
                pid = str(r["pair_id"])
                for k in ["1", "2"]:
                    vi = int(k)
                    if (pid, vi) in done_keys:
                        continue
                    ct_uid = str(r[f"CT_SeriesInstanceUID_{k}"])
                    seg_uid = str(r[f"seg_uid_{k}"])
                    ct_dir = batch_dir / f"CT_{ct_uid}"
                    seg_dir = batch_dir / f"SEG_{seg_uid}"
                    try:
                        m = du.analyze_nlst_scan(ct_dir, seg_dir, compute_corner_air=True)
                    except Exception as exc:
                        print(f"  ERROR {pid} v{k}: {exc}", flush=True)
                        continue

                    py_vol = float(r[f"vol_ml_{k}"])
                    py_hu = float(r[f"mean_hu_{k}"])
                    vol_err_pct = 100.0 * (m["lobe_sum_vol_ml"] - py_vol) / py_vol
                    hu_err = m["lobe_sum_mean_hu"] - py_hu
                    assert abs(vol_err_pct) < 2.0, f"{pid} v{k} vol err {vol_err_pct:.3f}% >= 2%"
                    assert abs(hu_err) < 5.0, f"{pid} v{k} hu err {hu_err:.3f} HU >= 5 HU"

                    rec = {
                        "cohort": str(r["cohort"]),
                        "cohort_subtag": str(r["cohort_subtag"]),
                        "pair_id": pid,
                        "patient_id": str(r["PatientID"]),
                        "pair_label": str(r["pair_label"]),
                        "visit": vi,
                        "dt_days": float(r["dt_days"]),
                        "same_scanner": bool(r["same_scanner"]),
                        "mfr_norm": str(r[f"mfr_norm_{k}"]),
                        "kernel_norm": str(r[f"kernel_norm_{k}"]),
                        "fibrosis61_both": bool(r["fibrosis61_both"]),
                        "breath_one_only": bool(r["breath_one_only"]),
                        "py_vol_ml": py_vol,
                        "py_mean_hu": py_hu,
                        "py_trach_median": float(r[f"trach_median_{k}"]),
                        "py_trach_p10": float(r[f"trach_percentile_10th_{k}"]),
                        "py_trach_min": float(r[f"trach_minimum_grey_level_{k}"]),
                        "py_trach_iqr": float(r[f"trach_interquartile_range_{k}"]),
                        "py_aorta_median": float(r[f"aorta_median_{k}"]),
                        "py_vol_err_pct": vol_err_pct,
                        "py_hu_err": hu_err,
                        "py_trach_med_err": m["trach_raw_median"] - float(r[f"trach_median_{k}"]),
                        "py_aorta_med_err": m["aorta_raw_median"] - float(r[f"aorta_median_{k}"]),
                    }
                    rec.update(m)
                    rows.append(rec)
                    done_keys.add((pid, vi))

                print(f"  OK {pid} ({r['cohort_subtag']}, {r['mfr_norm_1'][:7]})", flush=True)

            # Checkpoint CSV after each batch
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        finally:
            du.safe_rmtree(batch_dir)
            print(f"  Deleted batch dir; tmp_dicom now {dir_size_mb(TMP_ROOT):.1f} MB", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nDONE Cohorts A-C: {len(df_out)} scans saved to {OUT_CSV} in {(time.time()-t_start)/60:.1f} min (peak disk={peak_mb:.1f} MB)")
    print(f"Alignment check across all {len(df_out)} NLST scans:")
    print(f"  max |vol_err_pct| = {df_out['py_vol_err_pct'].abs().max():.5f}%")
    print(f"  max |hu_err|      = {df_out['py_hu_err'].abs().max():.5f} HU")
    print(f"  max |trach_err|   = {df_out['py_trach_med_err'].abs().max():.5f} HU")
    print(f"  max |aorta_err|   = {df_out['py_aorta_med_err'].abs().max():.5f} HU")
    print(f"  total unmatched frames = {df_out['align_unmatched'].sum()}")

    meta = {"nlst_peak_batch_mb": peak_mb, "n_nlst_scans": int(len(df_out)), "elapsed_s": time.time() - t_start}
    (DATA_DIR / "nlst_voxel_run_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
