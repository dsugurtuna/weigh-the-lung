"""Task 2 (Cohort D): RIDER Lung CT same-day coffee-break repeats (16 patients, 32 CTs).

Selects 16 unique patients from IDC RIDER Lung CT (`1.3.6.1.4.1.14519.*` studies):
  - First 13: patients with 2 distinct StudyInstanceUIDs on the exact same StudyDate.
  - Next 3+: single-study patients with two distinct coffee-break series (>=200 slices).
For every patient, inspects DICOM headers (`ConvolutionKernel`, `SliceThickness`, `AcquisitionTime`,
`SeriesTime`, `PixelSpacing`) to GUARANTEE the selected pair is:
  (a) a genuine distinct acquisition (time difference >= 1 min, different AcquisitionTime/SeriesTime), AND
  (b) matched ConvolutionKernel & SliceThickness (diff <= 0.05 mm).
Downloads in small batches (<=4 patients = 8 CTs ≈ 1.0-1.2 GB peak), extracts HU-threshold bilateral
lung masks + fibrosis bands + corner air, asserts median total lung volume in [3000, 7500] mL,
appends to `voxel_study/data/voxel_metrics_rider.csv`, and deletes raw DICOMs immediately.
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
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dicom_utils as du

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
TMP_ROOT = BASE / "tmp_dicom"
OUT_CSV = DATA_DIR / "voxel_metrics_rider.csv"
S5CMD_BIN = os.environ.get("S5CMD_BIN") or shutil.which("s5cmd") or str(Path(sys.executable).with_name("s5cmd"))
TARGET_PATIENTS = 16
BATCH_PTS = 3


def s5cmd_download_ct(uid_to_url: dict[str, str], uids: list[str], out_dir: Path, numworkers: int = 8, timeout_s: int = 420) -> None:
    lines = []
    for uid in uids:
        if uid not in uid_to_url:
            continue
        dest = out_dir / f"CT_{uid}"
        dest.mkdir(parents=True, exist_ok=True)
        if any(f.is_file() and f.name.endswith(".dcm") for f in dest.glob("*")):
            continue
        lines.append(f'cp {uid_to_url[uid]} "{dest}/"')
    if not lines:
        return
    with tempfile.NamedTemporaryFile("w", suffix=".s5cmd", delete=False) as tf:
        tf.write("\n".join(lines) + "\n")
        tpath = tf.name
    try:
        subprocess.run(
            [S5CMD_BIN, "--no-sign-request", "--numworkers", str(numworkers), "--retry-count", "3", "--endpoint-url", "https://s3.amazonaws.com", "run", tpath],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )
    finally:
        Path(tpath).unlink(missing_ok=True)


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024.0 * 1024.0) if path.exists() else 0.0


def parse_dicom_time_sec(t_str: str) -> float:
    s = str(t_str or "").strip()
    if len(s) < 6:
        return float("nan")
    try:
        return int(s[0:2]) * 3600 + int(s[2:4]) * 60 + float(s[4:])
    except Exception:
        return float("nan")


def inspect_downloaded_series_meta(series_dir: Path) -> dict | None:
    files = sorted([p for p in series_dir.rglob("*") if p.is_file() and not p.name.startswith(".")])
    for p in files[:5]:
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True)
            if getattr(ds, "Modality", None) != "CT":
                continue
            return {
                "n_files": len(files),
                "kernel": str(getattr(ds, "ConvolutionKernel", "")).strip(),
                "slice_mm": float(getattr(ds, "SliceThickness", np.nan)),
                "study_date": str(getattr(ds, "StudyDate", "")).strip(),
                "study_time": str(getattr(ds, "StudyTime", "")).strip(),
                "acq_time": str(getattr(ds, "AcquisitionTime", "")).strip(),
                "series_time": str(getattr(ds, "SeriesTime", "")).strip(),
                "series_num": str(getattr(ds, "SeriesNumber", "")).strip(),
                "study_uid": str(getattr(ds, "StudyInstanceUID", "")).strip(),
                "series_uid": str(getattr(ds, "SeriesInstanceUID", "")).strip(),
                "mfr": str(getattr(ds, "Manufacturer", "")).strip(),
                "model": str(getattr(ds, "ManufacturerModelName", "")).strip(),
            }
        except Exception:
            continue
    return None


def build_candidate_patients() -> list[dict]:
    client = idc_index.IDCClient()
    df = client.index
    r14 = df[(df["collection_id"] == "rider_lung_ct") & (df["Modality"] == "CT") & (df["StudyInstanceUID"].str.startswith("1.3.6.1.4.1.14519."))].copy()
    r14["series_size_MB"] = r14["series_size_MB"].astype(float)
    r14["instanceCount"] = r14["instanceCount"].astype(int)

    candidates = []
    # Group 1: 13 patients with 2 distinct studies on the same StudyDate
    g = r14.groupby(["PatientID", "StudyDate"])["StudyInstanceUID"].nunique().reset_index()
    sd_pts = sorted(g[g["StudyInstanceUID"] >= 2]["PatientID"].unique())
    for pid in sd_pts:
        sdate = g[(g["PatientID"] == pid) & (g["StudyDate"].notna()) & (g["StudyInstanceUID"] >= 2)]["StudyDate"].iloc[0]
        sub = r14[(r14["PatientID"] == pid) & (r14["StudyDate"] == sdate) & (r14["instanceCount"] >= 180)].copy()
        studies = sorted(sub["StudyInstanceUID"].unique())[:2]
        # Take the 2 largest series per study, so ConvolutionKernel & SliceThickness can be matched reliably
        uids = []
        for st in studies:
            ss = sub[sub["StudyInstanceUID"] == st].sort_values("instanceCount", ascending=False).head(2)
            uids.extend(ss["SeriesInstanceUID"].tolist())
        candidates.append({"patient_id": pid, "mode": "two_study_same_day", "study_date": sdate, "uids": list(dict.fromkeys(uids))})

    # Group 2: Single-study same-day coffee-break patients (fallback pool of 8, to reach 16)
    one_pts = sorted(set(r14["PatientID"].unique()) - set(sd_pts))
    for pid in one_pts:
        sub = r14[(r14["PatientID"] == pid) & (r14["instanceCount"] >= 200)].copy()
        for st, sg in sub.groupby("StudyInstanceUID"):
            if len(sg) >= 2:
                # Pick top 4 largest series so we have both kernels of both scans if needed
                ss = sg.sort_values("instanceCount", ascending=False).head(4)
                candidates.append({"patient_id": pid, "mode": "single_study_coffee_break", "study_date": str(sg["StudyDate"].iloc[0]), "uids": ss["SeriesInstanceUID"].tolist()})
                break
        if len(candidates) >= TARGET_PATIENTS + 8:
            break
    return candidates


def pick_matched_pair(metas: list[dict]) -> tuple[dict, dict, float] | None:
    """Pick two series with identical kernel & slice_mm (<=0.05 mm) and distinct acquisition time >= 60s."""
    best = None
    for i in range(len(metas)):
        for j in range(i + 1, len(metas)):
            a, b = metas[i], metas[j]
            if a["study_date"] != b["study_date"]:
                continue
            if a["kernel"] != b["kernel"] or not a["kernel"]:
                continue
            if abs(a["slice_mm"] - b["slice_mm"]) > 0.05:
                continue
            ta = parse_dicom_time_sec(a["acq_time"])
            tb = parse_dicom_time_sec(b["acq_time"])
            if not (np.isfinite(ta) and np.isfinite(tb)):
                ta = parse_dicom_time_sec(a["series_time"])
                tb = parse_dicom_time_sec(b["series_time"])
            dt_sec = abs(tb - ta) if (np.isfinite(ta) and np.isfinite(tb)) else float("nan")
            if not np.isfinite(dt_sec) or dt_sec < 60.0:
                continue
            # Prefer a STANDARD/SOFT kernel if available, then the largest slice count
            is_std = 1 if any(k in a["kernel"].upper() for k in ["STANDARD", "SOFT", "B30"]) else 0
            score = (is_std, min(a["n_files"], b["n_files"]), -abs(a["n_files"] - b["n_files"]))
            if best is None or score > best[0]:
                # Order chronologically
                first, second = (a, b) if ta <= tb else (b, a)
                best = (score, first, second, dt_sec)
    if best is None:
        return None
    return best[1], best[2], best[3]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)

    candidates = build_candidate_patients()
    print(f"Prepared {len(candidates)} RIDER candidate patients ({sum(c['mode']=='two_study_same_day' for c in candidates)} two-study, {sum(c['mode']!='two_study_same_day' for c in candidates)} single-study)")

    client = idc_index.IDCClient()
    idx_df = client.index[client.index["collection_id"] == "rider_lung_ct"][["SeriesInstanceUID", "series_aws_url"]].copy()
    uid_to_url = dict(zip(idx_df["SeriesInstanceUID"].astype(str), idx_df["series_aws_url"].astype(str)))
    del idx_df
    rows: list[dict] = []
    completed_pts = 0
    peak_mb = 0.0
    t_start = time.time()

    # Resume check
    done_pts: set[str] = set()
    if OUT_CSV.exists():
        ex = pd.read_csv(OUT_CSV)
        rows = ex.to_dict("records")
        done_pts = set(ex["patient_id"].astype(str).unique())
        completed_pts = len(done_pts)
        print(f"Resuming with {completed_pts} completed RIDER patients")

    for cand in candidates:
        if completed_pts >= TARGET_PATIENTS:
            break
        pid = cand["patient_id"]
        if pid in done_pts:
            continue

        # Download at most 4 series (<= 600 MB per patient) into one patient dir
        pdir = TMP_ROOT / f"rider_{pid}"
        du.safe_rmtree(pdir)
        pdir.mkdir(parents=True, exist_ok=True)
        try:
            uids = cand["uids"]
            print(f"\n[RIDER {completed_pts+1}/{TARGET_PATIENTS}] {pid} ({cand['mode']}, {len(uids)} series)...", flush=True)
            s5cmd_download_ct(uid_to_url, uids, pdir, numworkers=8, timeout_s=420)
            mb = dir_size_mb(pdir)
            peak_mb = max(peak_mb, mb)
            print(f"  Downloaded {mb:.1f} MB (peak={peak_mb:.1f} MB)", flush=True)

            metas = []
            for uid in uids:
                sdir = pdir / f"CT_{uid}"
                if sdir.exists():
                    mm = inspect_downloaded_series_meta(sdir)
                    if mm is not None:
                        mm["dir"] = sdir
                        metas.append(mm)

            matched = pick_matched_pair(metas)
            if matched is None:
                print(f"  SKIP {pid}: no matched-kernel/slice pair with dt>=60s. Found: {[(m['series_num'], m['kernel'], m['slice_mm'], m['acq_time'], m['n_files']) for m in metas]}", flush=True)
                continue

            m1, m2, dt_sec = matched
            print(f"  Matched pair: SN {m1['series_num']} ({m1['n_files']} sl) vs SN {m2['series_num']} ({m2['n_files']} sl), kernel={m1['kernel']}, slice={m1['slice_mm']} mm, dt={dt_sec/60.0:.1f} min", flush=True)

            pair_rows = []
            for vi, mm in [(1, m1), (2, m2)]:
                res = du.analyze_rider_scan(mm["dir"])
                rec = {
                    "cohort": "D_rider_same_day",
                    "cohort_subtag": cand["mode"],
                    "pair_id": f"D_{completed_pts:03d}",
                    "patient_id": pid,
                    "pair_label": "scan1->scan2",
                    "visit": vi,
                    "dt_days": float(dt_sec / 86400.0),
                    "dt_minutes": float(dt_sec / 60.0),
                    "same_scanner": True,
                    "mfr_norm": mm["mfr"].upper(),
                    "kernel_norm": mm["kernel"].upper(),
                    "slice_mm_hdr": mm["slice_mm"],
                }
                rec.update(res)
                pair_rows.append(rec)

            rows.extend(pair_rows)
            done_pts.add(pid)
            completed_pts += 1
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
            print(f"  OK {pid}: vol={pair_rows[0]['raw_vol_ml']:.0f} -> {pair_rows[1]['raw_vol_ml']:.0f} mL | mass={pair_rows[0]['raw_mass_g']:.0f} -> {pair_rows[1]['raw_mass_g']:.0f} g | HAA%={pair_rows[0]['raw_haa_pct_vol']:.2f} -> {pair_rows[1]['raw_haa_pct_vol']:.2f}%", flush=True)
        finally:
            du.safe_rmtree(pdir)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)
    med_vol = float(df_out["raw_vol_ml"].median())
    print(f"\nDONE Cohort D RIDER: {completed_pts} patients ({len(df_out)} scans) in {(time.time()-t_start)/60:.1f} min (peak={peak_mb:.1f} MB)")
    print(f"Median total lung volume = {med_vol:.1f} mL (range [{df_out['raw_vol_ml'].min():.1f}, {df_out['raw_vol_ml'].max():.1f}])")
    print(f"Kernels: {df_out['kernel_norm'].value_counts().to_dict()}")
    print(f"dt_minutes median={df_out['dt_minutes'].median():.1f}, range=[{df_out['dt_minutes'].min():.1f}, {df_out['dt_minutes'].max():.1f}]")
    assert 3000.0 <= med_vol <= 7500.0, f"RIDER median lung volume {med_vol:.1f} mL outside [3000, 7500] mL"
    print("RIDER lung volume check passed: median inside [3000, 7500] mL")

    meta = {"rider_peak_mb": peak_mb, "n_rider_patients": completed_pts, "n_rider_scans": int(len(df_out)), "median_vol_ml": med_vol, "elapsed_s": time.time() - t_start}
    (DATA_DIR / "rider_voxel_run_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
