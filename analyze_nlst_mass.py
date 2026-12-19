#!/usr/bin/env python3
"""Weigh the Lung: Longitudinal Lung Volume vs. Tissue Mass Analysis on Open NLST Data.

Reproduces and scales the longitudinal lung-volume vs. lung-tissue-mass
analysis on NCI IDC / Zenodo TotalSegmentator v1.5.6 PyRadiomics tables
(10.5281/zenodo.8347011 / latest record 13900142, CC BY 4.0) joined to
idc-index v26 metadata, ct_index acquisition tags, and open IDC v26 NLST
clinical tables (nlst_screen, nlst_ctab, nlst_ctabc, nlst_prsn).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import idc_index
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LOBE_DIR = DATA / "lobes" / "pyradiomics_features_parquet"

LOBE_FILES = {
    "lul": "Upper lobe of lung_Left.parquet",
    "lll": "Lower lobe of lung_Left.parquet",
    "rul": "Upper lobe of lung_Right.parquet",
    "rml": "Middle lobe of right lung.parquet",
    "rll": "Lower lobe of lung_Right.parquet",
}

STUDY_DATE_TO_YR = {
    "1999-01-02": 0,
    "2000-01-02": 1,
    "2001-01-02": 2,
}

# Soft/standard kernels preferred when multiple reconstructions exist in a study year
SOFT_KERNELS = {"STANDARD", "B30F", "B31F", "B20F", "B", "A", "C", "FC10", "FC01", "FC02", "FC13", "SMOOTH", "SOFT"}


def norm_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "MISSING"
    if isinstance(val, (list, tuple, np.ndarray)):
        parts = [str(v).strip().upper() for v in val if v is not None and str(v).strip() != ""]
        return "|".join(sorted(parts)) if parts else "MISSING"
    s = str(val).strip()
    return s.upper() if s else "MISSING"


def norm_mfr(val: Any) -> str:
    s = norm_str(val)
    # Fix single observed typo in IDC raw DICOM metadata: 'GE MEDICAL S]STEMS'
    if s == "GE MEDICAL S]STEMS":
        return "GE MEDICAL SYSTEMS"
    return s


def robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def iqr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    q25, q75 = np.percentile(x, [25, 75])
    return float(q75 - q25)


def pct_over_10(rel_pct: np.ndarray) -> float:
    x = np.asarray(rel_pct, dtype=float)
    x = x[np.isfinite(x)]
    return float(100.0 * np.mean(np.abs(x) > 10.0)) if len(x) else float("nan")


def false_move_rate(ratio_d1_over_d2: np.ndarray, baseline_pct: float, thresh_pp: float = 2.0) -> float:
    """Worst-case constant non-inflating scar: F_new = F0 * (D1 / D2)."""
    r = np.asarray(ratio_d1_over_d2, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan")
    f_new = baseline_pct * r
    return float(100.0 * np.mean(np.abs(f_new - baseline_pct) >= thresh_pp))


def cluster_bootstrap_slope(
    patient_ids: np.ndarray,
    log_vol: np.ndarray,
    log_dens: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """OLS slope of log(density) vs log(volume) with patient-cluster bootstrap 95% CI."""
    mask = np.isfinite(log_vol) & np.isfinite(log_dens)
    pids = patient_ids[mask]
    x = log_vol[mask]
    y = log_dens[mask]

    # Point estimate
    xm = x - x.mean()
    ym = y - y.mean()
    denom_full = float(np.dot(xm, xm))
    slope = float(np.dot(xm, ym) / denom_full) if denom_full > 0 else float("nan")
    intercept = float(y.mean() - slope * x.mean()) if np.isfinite(slope) else float("nan")
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and denom_full > 0 else float("nan")

    # Also compute Huber/trimmed robust slope (trim |x| and |y| outside [0.5%, 99.5%])
    if len(x) >= 100:
        xlo, xhi = np.percentile(x, [0.5, 99.5])
        ylo, yhi = np.percentile(y, [0.5, 99.5])
        tm = (x >= xlo) & (x <= xhi) & (y >= ylo) & (y <= yhi)
        xt, yt = x[tm], y[tm]
        xtm, ytm = xt - xt.mean(), yt - yt.mean()
        trimmed_slope = float(np.dot(xtm, ytm) / np.dot(xtm, xtm))
    else:
        trimmed_slope = float("nan")

    out = {
        "slope": slope,
        "trimmed_slope_0p5_99p5": trimmed_slope,
        "intercept": intercept,
        "pearson_r": r,
        "r2": r * r if np.isfinite(r) else float("nan"),
        "n_scans": int(len(x)),
        "n_patients": int(len(np.unique(pids))),
        "n_boot": int(n_boot),
    }
    if n_boot <= 0 or len(x) < 20:
        return out

    # Pre-aggregate per patient sufficient statistics for exact, super-fast cluster bootstrap
    df_tmp = pd.DataFrame({"pid": pids, "x": x, "y": y, "xx": x * x, "xy": x * y, "n": 1.0})
    agg = df_tmp.groupby("pid", sort=False).sum()
    n_p = agg["n"].to_numpy()
    sx_p = agg["x"].to_numpy()
    sy_p = agg["y"].to_numpy()
    sxx_p = agg["xx"].to_numpy()
    sxy_p = agg["xy"].to_numpy()
    k = len(agg)

    rng = np.random.default_rng(seed)
    boot_slopes = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        w = rng.multinomial(k, np.full(k, 1.0 / k))
        N = np.dot(w, n_p)
        sx = np.dot(w, sx_p)
        sy = np.dot(w, sy_p)
        sxx = np.dot(w, sxx_p)
        sxy = np.dot(w, sxy_p)
        denom = sxx - (sx * sx) / N
        boot_slopes[b] = (sxy - (sx * sy) / N) / denom

    lo, hi = np.percentile(boot_slopes, [2.5, 97.5])
    out["ci95_low"] = float(lo)
    out["ci95_high"] = float(hi)
    out["n_patients"] = int(k)
    return out


def cluster_bootstrap_pair_metrics(df_pairs: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Compute core volume vs mass metrics plus patient-cluster bootstrap 95% CIs for robust SD."""
    if len(df_pairs) == 0:
        return {"n_pairs": 0, "n_patients": 0}

    dv_pct = df_pairs["dvol_pct"].to_numpy(dtype=float)
    dm_pct = df_pairs["dmass_pct"].to_numpy(dtype=float)
    dv_log = df_pairs["dlog_vol_pct"].to_numpy(dtype=float)
    dm_log = df_pairs["dlog_mass_pct"].to_numpy(dtype=float)
    v_ratio = (df_pairs["vol_ml_1"] / df_pairs["vol_ml_2"]).to_numpy(dtype=float)
    m_ratio = (df_pairs["mass_g_1"] / df_pairs["mass_g_2"]).to_numpy(dtype=float)

    out: dict[str, Any] = {
        "n_pairs": int(len(df_pairs)),
        "n_patients": int(df_pairs["PatientID"].nunique()),
        "vol": {
            "median_pct": float(np.median(dv_pct)),
            "mean_pct": float(np.mean(dv_pct)),
            "sd_pct": float(np.std(dv_pct, ddof=1)) if len(dv_pct) > 1 else float("nan"),
            "robust_sd_pct": robust_sd(dv_pct),
            "iqr_pct": iqr(dv_pct),
            "robust_sd_log_pct": robust_sd(dv_log),
            "sd_log_pct": float(np.std(dv_log, ddof=1)) if len(dv_log) > 1 else float("nan"),
            "pct_gt_10": pct_over_10(dv_pct),
            "pct_log_gt_10": pct_over_10(dv_log),
            "false_2pp_at_10": false_move_rate(v_ratio, 10.0),
            "false_2pp_at_20": false_move_rate(v_ratio, 20.0),
            "false_2pp_at_30": false_move_rate(v_ratio, 30.0),
            "false_2pp_sym_10": false_move_rate(np.exp(-np.abs(df_pairs["dlog_vol"].to_numpy())), 10.0),
        },
        "mass": {
            "median_pct": float(np.median(dm_pct)),
            "mean_pct": float(np.mean(dm_pct)),
            "sd_pct": float(np.std(dm_pct, ddof=1)) if len(dm_pct) > 1 else float("nan"),
            "robust_sd_pct": robust_sd(dm_pct),
            "iqr_pct": iqr(dm_pct),
            "robust_sd_log_pct": robust_sd(dm_log),
            "sd_log_pct": float(np.std(dm_log, ddof=1)) if len(dm_log) > 1 else float("nan"),
            "pct_gt_10": pct_over_10(dm_pct),
            "pct_log_gt_10": pct_over_10(dm_log),
            "false_2pp_at_10": false_move_rate(m_ratio, 10.0),
            "false_2pp_at_20": false_move_rate(m_ratio, 20.0),
            "false_2pp_at_30": false_move_rate(m_ratio, 30.0),
        },
        "dhu_median": float(np.median(df_pairs["dhu"])),
        "dhu_robust_sd": robust_sd(df_pairs["dhu"].to_numpy(dtype=float)),
        "dtrachea_hu_median": float(np.median(df_pairs["dtrachea_hu"].dropna())) if df_pairs["dtrachea_hu"].notna().any() else None,
        "dtrachea_hu_robust_sd": robust_sd(df_pairs["dtrachea_hu"].dropna().to_numpy(dtype=float)) if df_pairs["dtrachea_hu"].notna().any() else None,
    }
    if out["mass"]["robust_sd_pct"] > 0:
        out["robust_sd_reduction_factor"] = float(out["vol"]["robust_sd_pct"] / out["mass"]["robust_sd_pct"])
        out["robust_sd_reduction_pct"] = float(100.0 * (1.0 - out["mass"]["robust_sd_pct"] / out["vol"]["robust_sd_pct"]))

    # Also compute log-change slope Δlog(density) vs Δlog(volume)
    dlv = df_pairs["dlog_vol"].to_numpy(dtype=float)
    dld = df_pairs["dlog_dens"].to_numpy(dtype=float)
    out["delta_log_slope"] = cluster_bootstrap_slope(
        df_pairs["PatientID"].to_numpy(), dlv, dld, n_boot=n_boot, seed=seed
    )

    # Bootstrap CI on robust SDs (for main groups with >= 50 pairs)
    if len(df_pairs) >= 50 and n_boot > 0:
        pids = df_pairs["PatientID"].to_numpy()
        uniq_pids, inv = np.unique(pids, return_inverse=True)
        k = len(uniq_pids)
        # Group indices per patient for fast resampling
        order = np.argsort(inv)
        counts = np.bincount(inv, minlength=k)
        starts = np.empty(k + 1, dtype=int)
        starts[0] = 0
        np.cumsum(counts, out=starts[1:])
        dv_s = dv_pct[order]
        dm_s = dm_pct[order]
        rng = np.random.default_rng(seed)
        # Only bootstrap 500 draws when k > 5000 for speed while keeping SE tight
        nb = min(n_boot, 400) if k > 5000 else n_boot
        # Vectorized approximation: sample patient indices; for 2-row-max patients, flatten quickly
        b_vol = np.empty(nb, dtype=float)
        b_mass = np.empty(nb, dtype=float)
        # Fast bucket by patient pair count (almost all patients have 1 or 2 pairs)
        p_idx1 = counts == 1
        p_idx2 = counts == 2
        if np.all(p_idx1 | p_idx2):
            v1 = dv_s[starts[:-1][p_idx1]]
            m1 = dm_s[starts[:-1][p_idx1]]
            v2a = dv_s[starts[:-1][p_idx2]]
            v2b = dv_s[starts[:-1][p_idx2] + 1]
            m2a = dm_s[starts[:-1][p_idx2]]
            m2b = dm_s[starts[:-1][p_idx2] + 1]
            n1 = len(v1)
            n2 = len(v2a)
            for b in range(nb):
                # Draw cluster bootstrap preserving exact total number of clusters k
                pick = rng.integers(0, k, size=k)
                m_one = pick < n1
                # Map counts properly using original ordering
                i1 = pick[m_one]
                i2 = pick[~m_one] - n1
                vb = np.concatenate([v1[i1], v2a[i2], v2b[i2]]) if (len(i1) and len(i2)) else (v1[i1] if len(i1) else np.concatenate([v2a[i2], v2b[i2]]))
                mb = np.concatenate([m1[i1], m2a[i2], m2b[i2]]) if (len(i1) and len(i2)) else (m1[i1] if len(i1) else np.concatenate([m2a[i2], m2b[i2]]))
                b_vol[b] = 1.4826 * np.median(np.abs(vb - np.median(vb)))
                b_mass[b] = 1.4826 * np.median(np.abs(mb - np.median(mb)))
            out["vol"]["robust_sd_pct_ci95"] = [float(np.percentile(b_vol, 2.5)), float(np.percentile(b_vol, 97.5))]
            out["mass"]["robust_sd_pct_ci95"] = [float(np.percentile(b_mass, 2.5)), float(np.percentile(b_mass, 97.5))]
            out["bootstrap_n"] = int(nb)
    return out


def load_scans() -> pd.DataFrame:
    print("Loading 5 lung lobes + Trachea PyRadiomics parquet tables...")
    lobe_dfs = []
    for key, fname in LOBE_FILES.items():
        path = LOBE_DIR / fname
        df = pd.read_parquet(
            path,
            columns=[
                "PatientID",
                "StudyInstanceUID",
                "StudyDate",
                "CT_SeriesInstanceUID",
                "Volume_from_Voxel_Summation",
                "Volume_of_Mesh",
                "Mean",
                "Median",
            ],
        )
        df[f"vol_mm3_{key}"] = pd.to_numeric(df["Volume_from_Voxel_Summation"], errors="coerce").astype(float)
        df[f"mesh_mm3_{key}"] = pd.to_numeric(df["Volume_of_Mesh"], errors="coerce").astype(float)
        df[f"hu_{key}"] = pd.to_numeric(df["Mean"], errors="coerce").astype(float)
        df = df[["PatientID", "StudyInstanceUID", "StudyDate", "CT_SeriesInstanceUID", f"vol_mm3_{key}", f"mesh_mm3_{key}", f"hu_{key}"]]
        lobe_dfs.append(df)

    # Inner join across all 5 lobes -> requires all 5 lobes present
    merged = lobe_dfs[0]
    for nxt in lobe_dfs[1:]:
        merged = merged.merge(
            nxt.drop(columns=["PatientID", "StudyInstanceUID", "StudyDate"]),
            on="CT_SeriesInstanceUID",
            how="inner",
        )
    print(f"Series with all 5 lobes present: {len(merged):,} (from {len(lobe_dfs[0]):,} LUL rows)")

    # Require finite positive volumes and finite HU for all 5 lobes
    vol_cols = [f"vol_mm3_{k}" for k in LOBE_FILES]
    hu_cols = [f"hu_{k}" for k in LOBE_FILES]
    valid = np.ones(len(merged), dtype=bool)
    for vc, hc in zip(vol_cols, hu_cols):
        valid &= np.isfinite(merged[vc].to_numpy()) & (merged[vc].to_numpy() > 0)
        valid &= np.isfinite(merged[hc].to_numpy())
    n_drop_nonfinite = int((~valid).sum())
    merged = merged.loc[valid].copy()
    print(f"Dropped {n_drop_nonfinite:,} series with non-finite/non-positive lobe values -> {len(merged):,} valid")

    # Compute total lung volume (mL), total lung tissue mass (g), and volume-weighted mean HU
    total_vol_ml = np.zeros(len(merged), dtype=float)
    total_mesh_ml = np.zeros(len(merged), dtype=float)
    total_mass_g = np.zeros(len(merged), dtype=float)
    weighted_hu_num = np.zeros(len(merged), dtype=float)
    for k in LOBE_FILES:
        v_ml = merged[f"vol_mm3_{k}"].to_numpy() / 1000.0
        m_ml = merged[f"mesh_mm3_{k}"].to_numpy() / 1000.0
        hu = merged[f"hu_{k}"].to_numpy()
        total_vol_ml += v_ml
        total_mesh_ml += m_ml
        total_mass_g += v_ml * ((hu + 1000.0) / 1000.0)
        weighted_hu_num += v_ml * hu

    merged["vol_ml"] = total_vol_ml
    merged["mesh_vol_ml"] = total_mesh_ml
    merged["mass_g"] = total_mass_g
    merged["mean_hu"] = weighted_hu_num / total_vol_ml
    merged["mean_density_g_ml"] = total_mass_g / total_vol_ml
    merged["PatientID"] = merged["PatientID"].astype(str)
    merged["StudyDate"] = merged["StudyDate"].astype(str)

    # Also attach Trachea Mean HU as an air-calibration QC check
    trach = pd.read_parquet(
        LOBE_DIR / "Trachea.parquet",
        columns=["CT_SeriesInstanceUID", "Mean", "Volume_from_Voxel_Summation"],
    )
    trach["trachea_mean_hu"] = pd.to_numeric(trach["Mean"], errors="coerce").astype(float)
    trach["trachea_vol_ml"] = pd.to_numeric(trach["Volume_from_Voxel_Summation"], errors="coerce").astype(float) / 1000.0
    merged = merged.merge(trach[["CT_SeriesInstanceUID", "trachea_mean_hu", "trachea_vol_ml"]], on="CT_SeriesInstanceUID", how="left")

    # Join idc-index metadata + ct_index acquisition tags
    c = idc_index.IDCClient()
    idx = c.index.loc[
        (c.index["collection_id"] == "nlst")
        & (c.index["Modality"] == "CT")
        & (c.index["analysis_result_id"].isna()),
        [
            "SeriesInstanceUID",
            "Manufacturer",
            "ManufacturerModelName",
            "SeriesDescription",
            "BodyPartExamined",
            "instanceCount",
            "series_size_MB",
            "license_short_name",
        ],
    ].copy()
    ct = pd.read_parquet(
        DATA / "ct_index.parquet",
        columns=[
            "SeriesInstanceUID",
            "ConvolutionKernel",
            "SliceThickness",
            "PixelSpacing_row_mm",
            "PixelSpacing_col_mm",
            "KVP",
            "Exposure_min",
            "Exposure_max",
            "ReconstructionDiameter",
            "SpiralPitchFactor",
        ],
    )
    merged = merged.merge(idx, left_on="CT_SeriesInstanceUID", right_on="SeriesInstanceUID", how="left")
    merged = merged.merge(ct, on="SeriesInstanceUID", how="left")

    merged["mfr_norm"] = merged["Manufacturer"].map(norm_mfr)
    merged["model_norm"] = merged["ManufacturerModelName"].map(norm_str)
    merged["scanner_id"] = merged["mfr_norm"] + " | " + merged["model_norm"]
    merged["kernel_norm"] = merged["ConvolutionKernel"].map(norm_str)
    merged["is_soft_kernel"] = merged["kernel_norm"].isin(SOFT_KERNELS)
    merged["slice_mm"] = pd.to_numeric(merged["SliceThickness"], errors="coerce")
    merged["study_yr"] = merged["StudyDate"].map(STUDY_DATE_TO_YR)
    sd_yr = pd.to_numeric(merged["SeriesDescription"].astype(str).str.split(",").str[0], errors="coerce")
    assert (merged["study_yr"] == sd_yr).all(), "Mismatch between StudyDate and SeriesDescription year prefix"

    # Keep only core scan-level columns plus per-lobe sums check
    keep_cols = [
        "PatientID", "StudyInstanceUID", "StudyDate", "study_yr", "CT_SeriesInstanceUID",
        "vol_ml", "mesh_vol_ml", "mass_g", "mean_hu", "mean_density_g_ml",
        "trachea_mean_hu", "trachea_vol_ml",
        "mfr_norm", "model_norm", "scanner_id", "kernel_norm", "is_soft_kernel",
        "slice_mm", "PixelSpacing_row_mm", "KVP", "Exposure_max",
        "SeriesDescription", "BodyPartExamined", "instanceCount", "series_size_MB", "license_short_name",
    ]
    # Also attach per-lobe volumes and HU for quick sanity check
    for k in LOBE_FILES:
        keep_cols.extend([f"vol_mm3_{k}", f"hu_{k}"])
    return merged[keep_cols]


def check_sanity(scans: pd.DataFrame) -> dict[str, Any]:
    med_vol = float(scans["vol_ml"].median())
    med_mass = float(scans["mass_g"].median())
    med_hu = float(scans["mean_hu"].median())
    med_dens = float(scans["mean_density_g_ml"].median())
    print(
        f"SANITY CHECKS across {len(scans):,} scans: "
        f"median Vol={med_vol:.1f} mL, median Mass={med_mass:.1f} g, "
        f"median MeanHU={med_hu:.1f} HU, median Density={med_dens:.4f} g/mL"
    )
    assert 3500.0 <= med_vol <= 7500.0, f"Median total lung volume {med_vol} mL outside [3500, 7500]"
    assert 500.0 <= med_mass <= 1400.0, f"Median total lung mass {med_mass} g outside [500, 1400]"
    assert -920.0 <= med_hu <= -650.0, f"Median mean HU {med_hu} outside [-920, -650]"

    # Also check positive mass (> 0) and reasonable scan counts
    pct_mass_nonpos = float(100.0 * (scans["mass_g"] <= 0).mean())
    n_mass_nonpos = int((scans["mass_g"] <= 0).sum())
    print(f"  Scans with mass_g <= 0 (mean HU <= -1000): {n_mass_nonpos} ({pct_mass_nonpos:.4f}%)")
    pct_mesh_diff_gt1 = float(100.0 * (np.abs(scans["mesh_vol_ml"] - scans["vol_ml"]) / scans["vol_ml"] > 0.01).mean())
    return {
        "n_scans": int(len(scans)),
        "n_patients": int(scans["PatientID"].nunique()),
        "median_vol_ml": med_vol,
        "q05_vol_ml": float(scans["vol_ml"].quantile(0.05)),
        "q95_vol_ml": float(scans["vol_ml"].quantile(0.95)),
        "median_mass_g": med_mass,
        "q05_mass_g": float(scans["mass_g"].quantile(0.05)),
        "q95_mass_g": float(scans["mass_g"].quantile(0.95)),
        "median_mean_hu": med_hu,
        "q05_mean_hu": float(scans["mean_hu"].quantile(0.05)),
        "q95_mean_hu": float(scans["mean_hu"].quantile(0.95)),
        "median_density_g_ml": med_dens,
        "median_trachea_hu": float(scans["trachea_mean_hu"].median()),
        "n_mass_nonpositive": n_mass_nonpos,
        "pct_mass_nonpositive": pct_mass_nonpos,
        "pct_mesh_vs_voxel_gt1pct": pct_mesh_diff_gt1,
        "assertions_passed": True,
    }


def load_clinical() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scr = pd.read_parquet(DATA / "nlst_screen.parquet")
    ctab = pd.read_parquet(DATA / "nlst_ctab.parquet")
    prsn = pd.read_parquet(DATA / "nlst_prsn.parquet")

    scr["PatientID"] = scr["dicom_patient_id"].astype(str)
    scr["study_yr"] = pd.to_numeric(scr["study_yr"], errors="coerce").astype("Int64")
    # Convert empty strings to NA
    for col in ["ctdxqual", "ctdxqual_breath", "ctdxqual_inadeqimg", "ctdxqual_motion", "ctdxqual_resp", "ctdxqual_graininess"]:
        scr[col] = scr[col].astype(str).replace({"": pd.NA, "None": pd.NA, "nan": pd.NA})

    ctab["PatientID"] = ctab["dicom_patient_id"].astype(str)
    ctab["study_yr"] = pd.to_numeric(ctab["study_yr"], errors="coerce").astype("Int64")
    ctab["ab_code"] = pd.to_numeric(ctab["sct_ab_desc"], errors="coerce").astype("Int64")

    # Patient-year abnormality flags
    yr_flags = (
        ctab.groupby(["PatientID", "study_yr"])["ab_code"]
        .agg(
            has_fibrosis61=lambda s: bool((s == 61).any()),
            has_emphysema59=lambda s: bool((s == 59).any()),
            has_pleural55=lambda s: bool((s == 55).any()),
            has_atelectasis54=lambda s: bool((s == 54).any()),
            has_consolidation58=lambda s: bool((s == 58).any()),
        )
        .reset_index()
    )

    prsn["PatientID"] = prsn["dicom_patient_id"].astype(str)
    for col in ["scr_days0", "scr_days1", "scr_days2"]:
        prsn[col] = pd.to_numeric(prsn[col], errors="coerce")
    prsn_small = prsn[["PatientID", "scr_days0", "scr_days1", "scr_days2", "gender", "age", "cigsmok"]].copy()
    return scr, yr_flags, prsn_small


def build_dedup_series_matched_kernel(scans: pd.DataFrame) -> pd.DataFrame:
    """Select exactly one scan per (PatientID, study_yr), maximizing matched kernel across years.

    Preference rule:
      1. Prefer a kernel appearing in the most study years for that patient (max=3, then 2, then 1).
      2. Prefer soft/standard reconstruction kernel (less edge-enhancement HU noise).
      3. Prefer thinnest SliceThickness (e.g., 1.0 to 2.5 mm over 5.0 mm).
      4. Prefer largest instanceCount, then tie-break deterministically by CT_SeriesInstanceUID.
    """
    df = scans.copy()
    # Count distinct study years per (PatientID, kernel_norm) and per (PatientID, scanner_id, kernel_norm)
    df["n_yrs_same_sk"] = df.groupby(["PatientID", "scanner_id", "kernel_norm"])["study_yr"].transform("nunique")
    df["n_yrs_same_k"] = df.groupby(["PatientID", "kernel_norm"])["study_yr"].transform("nunique")
    df["slice_sort"] = df["slice_mm"].fillna(99.0)
    df["inst_sort"] = -df["instanceCount"].fillna(0)
    df["soft_sort"] = (~df["is_soft_kernel"]).astype(int)

    df = df.sort_values(
        by=[
            "PatientID", "study_yr",
            "n_yrs_same_sk", "n_yrs_same_k",
            "soft_sort", "slice_sort", "inst_sort",
            "CT_SeriesInstanceUID",
        ],
        ascending=[True, True, False, False, True, True, True, True],
    )
    dedup = df.drop_duplicates(subset=["PatientID", "study_yr"], keep="first").copy()
    return dedup


def build_dedup_series_naive(scans: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity check: choose one scan per (PatientID, study_yr) independently of other years."""
    df = scans.copy()
    df["slice_sort"] = df["slice_mm"].fillna(99.0)
    df["inst_sort"] = -df["instanceCount"].fillna(0)
    df["soft_sort"] = (~df["is_soft_kernel"]).astype(int)
    df = df.sort_values(
        by=["PatientID", "study_yr", "soft_sort", "slice_sort", "inst_sort", "CT_SeriesInstanceUID"],
        ascending=[True, True, True, True, True, True],
    )
    return df.drop_duplicates(subset=["PatientID", "study_yr"], keep="first").copy()


def build_consecutive_pairs(dedup: pd.DataFrame, scr: pd.DataFrame, yr_flags: pd.DataFrame, prsn: pd.DataFrame) -> pd.DataFrame:
    """Build consecutive year-apart pairs (T0->T1, T1->T2) with clinical QC and true inter-scan days."""
    d = dedup.merge(
        scr[["PatientID", "study_yr", "ctdxqual", "ctdxqual_breath", "ctdxqual_inadeqimg", "ctdxqual_motion", "ctdxqual_resp"]],
        on=["PatientID", "study_yr"],
        how="left",
    )
    d = d.merge(yr_flags, on=["PatientID", "study_yr"], how="left")
    for col in ["has_fibrosis61", "has_emphysema59", "has_pleural55", "has_atelectasis54", "has_consolidation58"]:
        d[col] = d[col].astype("boolean").fillna(False).astype(bool)

    d = d.merge(prsn, on="PatientID", how="left")
    d["scr_days"] = np.where(
        d["study_yr"] == 0, d["scr_days0"],
        np.where(d["study_yr"] == 1, d["scr_days1"], d["scr_days2"]),
    )

    p1 = d.copy()
    p2 = d.copy()
    p2["study_yr_prev"] = p2["study_yr"] - 1

    pairs = p1.merge(
        p2,
        left_on=["PatientID", "study_yr"],
        right_on=["PatientID", "study_yr_prev"],
        suffixes=("_1", "_2"),
        how="inner",
    )
    pairs["pair_label"] = pairs["study_yr_1"].astype(str) + "->" + pairs["study_yr_2"].astype(str)
    pairs["dt_days"] = pairs["scr_days_2"] - pairs["scr_days_1"]
    pairs["same_kernel"] = pairs["kernel_norm_1"] == pairs["kernel_norm_2"]
    pairs["same_mfr"] = pairs["mfr_norm_1"] == pairs["mfr_norm_2"]
    pairs["same_scanner"] = pairs["scanner_id_1"] == pairs["scanner_id_2"]
    pairs["same_slice"] = np.isclose(pairs["slice_mm_1"], pairs["slice_mm_2"], atol=0.11, equal_nan=False)

    pairs["dvol_pct"] = 100.0 * (pairs["vol_ml_2"] - pairs["vol_ml_1"]) / pairs["vol_ml_1"]
    pairs["dmass_pct"] = 100.0 * (pairs["mass_g_2"] - pairs["mass_g_1"]) / pairs["mass_g_1"]
    pairs["dlog_vol"] = np.log(pairs["vol_ml_2"] / pairs["vol_ml_1"])
    pairs["dlog_mass"] = np.log(pairs["mass_g_2"] / pairs["mass_g_1"])
    pairs["dlog_dens"] = np.log(pairs["mean_density_g_ml_2"] / pairs["mean_density_g_ml_1"])
    pairs["dlog_vol_pct"] = 100.0 * pairs["dlog_vol"]
    pairs["dlog_mass_pct"] = 100.0 * pairs["dlog_mass"]
    pairs["dhu"] = pairs["mean_hu_2"] - pairs["mean_hu_1"]
    pairs["dtrachea_hu"] = pairs["trachea_mean_hu_2"] - pairs["trachea_mean_hu_1"]

    # Breath-hold flags
    b1 = pairs["ctdxqual_breath_1"] == "1"
    b2 = pairs["ctdxqual_breath_2"] == "1"
    pairs["breath_any"] = b1.fillna(False) | b2.fillna(False)
    pairs["breath_both"] = b1.fillna(False) & b2.fillna(False)
    pairs["breath_one_only"] = pairs["breath_any"] & (~pairs["breath_both"])
    pairs["inadeqimg_any"] = (pairs["ctdxqual_inadeqimg_1"] == "1").fillna(False) | (pairs["ctdxqual_inadeqimg_2"] == "1").fillna(False)
    pairs["nondiag_any"] = (pairs["ctdxqual_1"] == "3").fillna(False) | (pairs["ctdxqual_2"] == "3").fillna(False)
    pairs["fibrosis61_any"] = pairs["has_fibrosis61_1"] | pairs["has_fibrosis61_2"]
    pairs["fibrosis61_both"] = pairs["has_fibrosis61_1"] & pairs["has_fibrosis61_2"]
    pairs["fibrosis61_baseline"] = pairs["has_fibrosis61_1"]
    pairs["emphysema59_any"] = pairs["has_emphysema59_1"] | pairs["has_emphysema59_2"]
    pairs["emphysema59_both"] = pairs["has_emphysema59_1"] & pairs["has_emphysema59_2"]
    pairs["pleural_atel_consol_any"] = (
        pairs["has_pleural55_1"] | pairs["has_pleural55_2"]
        | pairs["has_atelectasis54_1"] | pairs["has_atelectasis54_2"]
        | pairs["has_consolidation58_1"] | pairs["has_consolidation58_2"]
    )
    pairs["annual_window_270_460"] = (pairs["dt_days"] >= 270) & (pairs["dt_days"] <= 460)
    return pairs


def count_breath_only_training_pairs(scans: pd.DataFrame, scr: pd.DataFrame, yr_flags: pd.DataFrame, prsn: pd.DataFrame) -> dict[str, Any]:
    """Count breath-only training pairs across ALL matched (scanner, kernel) series pairs (incl. T0->T2 and multiple recons)."""
    # First from deduplicated consecutive annual pairs (strictest, no duplicates across recons)
    dedup = build_dedup_series_matched_kernel(scans)
    consec = build_consecutive_pairs(dedup, scr, yr_flags, prsn)
    sk_ann = consec[consec["same_scanner"] & consec["same_kernel"] & consec["annual_window_270_460"] & (~consec["inadeqimg_any"]) & (~consec["nondiag_any"])]

    def breakdown(df_sub: pd.DataFrame) -> dict[str, Any]:
        big_vol = df_sub["dvol_pct"].abs() > 10.0
        res = {
            "total_same_scanner_kernel_pairs": int(len(df_sub)),
            "unique_patients": int(df_sub["PatientID"].nunique()),
            "dvol_gt10": int(big_vol.sum()),
            "dvol_gt10_dmass_lt2": int((big_vol & (df_sub["dmass_pct"].abs() < 2.0)).sum()),
            "dvol_gt10_dmass_lt3": int((big_vol & (df_sub["dmass_pct"].abs() < 3.0)).sum()),
            "dvol_gt10_dmass_lt5": int((big_vol & (df_sub["dmass_pct"].abs() < 5.0)).sum()),
            "dvol_gt15_dmass_lt3": int(((df_sub["dvol_pct"].abs() > 15.0) & (df_sub["dmass_pct"].abs() < 3.0)).sum()),
            "dvol_gt20_dmass_lt3": int(((df_sub["dvol_pct"].abs() > 20.0) & (df_sub["dmass_pct"].abs() < 3.0)).sum()),
        }
        # Unique patients for the headline |ΔVol|>10%, |ΔMass|<3%
        sub_h = df_sub[big_vol & (df_sub["dmass_pct"].abs() < 3.0)]
        res["dvol_gt10_dmass_lt3_unique_patients"] = int(sub_h["PatientID"].nunique())
        res["dvol_gt10_dmass_lt3_fibrosis61_any"] = int(sub_h["fibrosis61_any"].sum())
        res["dvol_gt10_dmass_lt3_fibrosis61_both"] = int(sub_h["fibrosis61_both"].sum())
        res["dvol_gt10_dmass_lt3_emphysema59_any"] = int(sub_h["emphysema59_any"].sum())
        res["dvol_gt10_dmass_lt3_clean_no_pac"] = int((~sub_h["pleural_atel_consol_any"]).sum())
        res["dvol_gt10_dmass_lt3_same_slice"] = int(sub_h["same_slice"].sum())
        return res

    # Also check ALL deduplicated pairs including T0->T2 (if same scanner+kernel) for upper-bound patient-pair yield
    d = dedup.merge(
        scr[["PatientID", "study_yr", "ctdxqual", "ctdxqual_inadeqimg"]],
        on=["PatientID", "study_yr"], how="left"
    ).merge(yr_flags, on=["PatientID", "study_yr"], how="left")
    for col in ["has_fibrosis61", "has_emphysema59", "has_pleural55", "has_atelectasis54", "has_consolidation58"]:
        d[col] = d[col].astype("boolean").fillna(False).astype(bool)
    p1 = d.copy()
    p2 = d.copy()
    all_yr = p1.merge(p2, on="PatientID", suffixes=("_1", "_2"))
    all_yr = all_yr[all_yr["study_yr_2"] > all_yr["study_yr_1"]].copy()
    all_yr["same_scanner"] = all_yr["scanner_id_1"] == all_yr["scanner_id_2"]
    all_yr["same_kernel"] = all_yr["kernel_norm_1"] == all_yr["kernel_norm_2"]
    all_yr["same_slice"] = np.isclose(all_yr["slice_mm_1"], all_yr["slice_mm_2"], atol=0.11, equal_nan=False)
    all_yr["dvol_pct"] = 100.0 * (all_yr["vol_ml_2"] - all_yr["vol_ml_1"]) / all_yr["vol_ml_1"]
    all_yr["dmass_pct"] = 100.0 * (all_yr["mass_g_2"] - all_yr["mass_g_1"]) / all_yr["mass_g_1"]
    all_yr["fibrosis61_any"] = all_yr["has_fibrosis61_1"] | all_yr["has_fibrosis61_2"]
    all_yr["fibrosis61_both"] = all_yr["has_fibrosis61_1"] & all_yr["has_fibrosis61_2"]
    all_yr["emphysema59_any"] = all_yr["has_emphysema59_1"] | all_yr["has_emphysema59_2"]
    all_yr["pleural_atel_consol_any"] = (
        all_yr["has_pleural55_1"] | all_yr["has_pleural55_2"]
        | all_yr["has_atelectasis54_1"] | all_yr["has_atelectasis54_2"]
        | all_yr["has_consolidation58_1"] | all_yr["has_consolidation58_2"]
    )
    all_yr["inadeqimg_any"] = (all_yr["ctdxqual_inadeqimg_1"] == "1").fillna(False) | (all_yr["ctdxqual_inadeqimg_2"] == "1").fillna(False)
    all_yr["nondiag_any"] = (all_yr["ctdxqual_1"] == "3").fillna(False) | (all_yr["ctdxqual_2"] == "3").fillna(False)
    sk_all = all_yr[all_yr["same_scanner"] & all_yr["same_kernel"] & (~all_yr["inadeqimg_any"]) & (~all_yr["nondiag_any"])]

    return {
        "consecutive_annual_270_460_clean": breakdown(sk_ann),
        "all_year_pairs_incl_T0_T2_clean": breakdown(sk_all),
        "consecutive_all_incl_outside_window": breakdown(consec[consec["same_scanner"] & consec["same_kernel"]]),
    }


def rider_lung_ct_stats() -> dict[str, Any]:
    c = idc_index.IDCClient()
    r = c.index[(c.index["collection_id"] == "rider_lung_ct") & (c.index["Modality"] == "CT") & (c.index["analysis_result_id"].isna())].copy()
    r_ar = c.index[(c.index["collection_id"] == "rider_lung_ct") & (c.index["analysis_result_id"].notna())].copy()
    # Identify repeat-pair structure: studies per patient, dates
    per_pt_studies = r.groupby("PatientID")["StudyInstanceUID"].nunique()
    per_pt_dates = r.groupby("PatientID")["StudyDate"].nunique()
    same_day_pts = int((per_pt_dates == 1).sum())
    # Size of smallest/typical 2-series-per-patient (1 thin recon per study) subset
    r_sorted = r.sort_values(["PatientID", "StudyInstanceUID", "instanceCount"], ascending=[True, True, False])
    top1 = r_sorted.drop_duplicates(["PatientID", "StudyInstanceUID"])
    # Specifically examine first 2 studies per patient (classic coffee-break repeat)
    return {
        "collection_id": "rider_lung_ct",
        "source_DOI": str(r["source_DOI"].iloc[0]),
        "license": r["license_short_name"].value_counts().to_dict(),
        "ct_patients": int(r["PatientID"].nunique()),
        "ct_studies": int(r["StudyInstanceUID"].nunique()),
        "ct_series": int(r["SeriesInstanceUID"].nunique()),
        "ct_total_size_MB": round(float(r["series_size_MB"].sum()), 2),
        "ct_total_size_GB": round(float(r["series_size_MB"].sum() / 1000.0), 2),
        "studies_per_patient_dist": {int(k): int(v) for k, v in per_pt_studies.value_counts().sort_index().items()},
        "patients_all_studies_same_date": same_day_pts,
        "one_series_per_study_size_GB": round(float(top1["series_size_MB"].sum() / 1000.0), 2),
        "analysis_results": {
            f"{k[0]}|{k[1]}": int(v)
            for k, v in r_ar.groupby(["analysis_result_id", "Modality"])["SeriesInstanceUID"].count().items()
        },
        "manufacturers": r["Manufacturer"].value_counts().to_dict(),
        "models": r["ManufacturerModelName"].value_counts().to_dict(),
    }


def main() -> None:
    scans = load_scans()
    sanity = check_sanity(scans)
    scr, yr_flags, prsn = load_clinical()

    # Check clinical linkage coverage
    scan_keys = scans[["PatientID", "study_yr"]].drop_duplicates()
    scr_join = scan_keys.merge(scr[["PatientID", "study_yr", "ctdxqual", "ctdxqual_breath", "ctdxqual_inadeqimg"]], on=["PatientID", "study_yr"], how="left")
    clinical_status = {
        "open_no_login_url": "s3://idc-open-metadata/bigquery_export/idc_v26_clinical/",
        "tables_downloaded": ["nlst_screen", "nlst_ctab", "nlst_ctabc", "nlst_prsn"],
        "scan_patient_years_in_ts": int(len(scan_keys)),
        "matched_nlst_screen_pct": round(float(100.0 * scr_join["ctdxqual"].notna().mean()), 2),
        "ctdxqual_breath_eq1_patient_years_in_ts": int((scr_join["ctdxqual_breath"] == "1").sum()),
        "ctdxqual_inadeqimg_eq1_patient_years_in_ts": int((scr_join["ctdxqual_inadeqimg"] == "1").sum()),
        "ctdxqual_eq2_limited_patient_years_in_ts": int((scr_join["ctdxqual"] == "2").sum()),
        "ctdxqual_eq3_nondiag_patient_years_in_ts": int((scr_join["ctdxqual"] == "3").sum()),
        "fibrosis_code61_unique_patients_in_ctab": int(yr_flags.loc[yr_flags["has_fibrosis61"], "PatientID"].nunique()),
        "fibrosis_code61_patient_years_in_ts": int(scan_keys.merge(yr_flags[yr_flags["has_fibrosis61"]], on=["PatientID", "study_yr"]).shape[0]),
        "emphysema_code59_unique_patients_in_ctab": int(yr_flags.loc[yr_flags["has_emphysema59"], "PatientID"].nunique()),
        "cdas_required_for_abnormality_or_breath": False,
        "note": (
            "IDC v26 publicly mirrors CDAS NLST clinical tables (nlst_screen, nlst_ctab, nlst_ctabc, nlst_prsn, nlst_canc) "
            "without login. However, pixel-level fibrosis extent scores (e.g., % reticulation/honeycombing) and exact "
            "lobe/slice annotations for code 61 are NOT in these tables; code 61 combines reticular/reticulonodular opacities, "
            "honeycombing, fibrosis, and scar."
        ),
    }

    # Deduplicate (primary: match kernel across years) and build consecutive pairs
    dedup = build_dedup_series_matched_kernel(scans)
    pairs = build_consecutive_pairs(dedup, scr, yr_flags, prsn)
    # Also cross-check naive independent deduplication
    dedup_naive = build_dedup_series_naive(scans)
    pairs_naive = build_consecutive_pairs(dedup_naive, scr, yr_flags, prsn)

    # Filter masks
    ann = pairs["annual_window_270_460"]
    sk = pairs["same_kernel"]
    clean = (~pairs["inadeqimg_any"]) & (~pairs["nondiag_any"])

    print(f"\nDeduplicated scans: {len(dedup):,} across {dedup['PatientID'].nunique():,} patients")
    print(f"All consecutive year-apart pairs: {len(pairs):,}")
    print(f"  Within 270-460 day window: {int(ann.sum()):,} ({100*ann.mean():.1f}%)")
    print(f"  Same kernel: {int(sk.sum()):,} ({100*sk.mean():.1f}%)")
    print(f"  Same kernel + 270-460d: {int((sk & ann).sum()):,}")
    print(f"  Same kernel + 270-460d + clean (excl inadeqimg/nondiag): {int((sk & ann & clean).sum()):,}")
    print(f"  Same scanner + same kernel + 270-460d + clean: {int((sk & ann & clean & pairs['same_scanner']).sum()):,}")
    print(f"  Changed scanner + same kernel + 270-460d + clean: {int((sk & ann & clean & (~pairs['same_scanner'])).sum()):,}")

    # Cross-sectional log(density) vs log(volume) slope on deduplicated scans (one per patient-year)
    dedup_clean = dedup.merge(scr[["PatientID", "study_yr", "ctdxqual", "ctdxqual_inadeqimg"]], on=["PatientID", "study_yr"], how="left")
    dedup_clean = dedup_clean[(dedup_clean["ctdxqual_inadeqimg"] != "1") & (dedup_clean["ctdxqual"] != "3") & (dedup_clean["mass_g"] > 0)].copy()
    xs_slope = cluster_bootstrap_slope(
        dedup_clean["PatientID"].to_numpy(),
        np.log(dedup_clean["vol_ml"].to_numpy()),
        np.log(dedup_clean["mean_density_g_ml"].to_numpy()),
        n_boot=1000,
        seed=42,
    )
    print(f"\nCross-sectional log(density) vs log(vol) slope: {xs_slope['slope']:.4f} (95% CI [{xs_slope['ci95_low']:.4f}, {xs_slope['ci95_high']:.4f}]), R²={xs_slope['r2']:.4f}")

    # Core pair cohorts (same-kernel, 270-460d, excluding non-diagnostic / incomplete lung imaging)
    base = pairs[sk & ann & clean].copy()
    groups = {
        "all_same_kernel_270_460_clean": base,
        "all_same_kernel_all_days": pairs[sk],
        "same_scanner_same_kernel": base[base["same_scanner"]],
        "changed_scanner_same_kernel": base[~base["same_scanner"]],
        "same_mfr_changed_model_same_kernel": base[base["same_mfr"] & (~base["same_scanner"])],
        "changed_mfr_same_kernel": base[~base["same_mfr"]],
        "same_scanner_same_kernel_same_slice": base[base["same_scanner"] & base["same_slice"]],
        "near_const_vol_lt2pct_all_sk": base[base["dvol_pct"].abs() < 2.0],
        "near_const_vol_lt2pct_same_scanner": base[base["same_scanner"] & (base["dvol_pct"].abs() < 2.0)],
        "near_const_vol_lt2pct_changed_scanner": base[(~base["same_scanner"]) & (base["dvol_pct"].abs() < 2.0)],
        "breath_submax_one_only_sk": base[base["breath_one_only"]],
        "breath_submax_any_sk": base[base["breath_any"]],
        "breath_diagnostic_both_sk": base[~base["breath_any"]],
        "fibrosis61_both_sk": base[base["fibrosis61_both"]],
        "fibrosis61_any_sk": base[base["fibrosis61_any"]],
        "fibrosis61_baseline_sk": base[base["fibrosis61_baseline"]],
        "fibrosis61_both_same_scanner": base[base["fibrosis61_both"] & base["same_scanner"]],
        "no_fibrosis61_sk": base[~base["fibrosis61_any"]],
        "emphysema59_both_sk": base[base["emphysema59_both"]],
        "no_emphysema59_sk": base[~base["emphysema59_any"]],
        "no_fibrosis_no_emphysema_sk": base[(~base["fibrosis61_any"]) & (~base["emphysema59_any"])],
        "large_vol_swing_gt10pct_same_scanner": base[base["same_scanner"] & (base["dvol_pct"].abs() > 10.0)],
        "pair_T0_to_T1_sk": base[base["pair_label"] == "0->1"],
        "pair_T1_to_T2_sk": base[base["pair_label"] == "1->2"],
        "inadeqimg_excluded_sk": pairs[sk & ann & pairs["inadeqimg_any"]],
    }

    # Naive deduplication sensitivity
    naive_base = pairs_naive[
        pairs_naive["same_kernel"] & pairs_naive["annual_window_270_460"] & (~pairs_naive["inadeqimg_any"]) & (~pairs_naive["nondiag_any"])
    ]
    groups["sensitivity_naive_dedup_same_kernel"] = naive_base
    groups["sensitivity_naive_dedup_same_scanner"] = naive_base[naive_base["same_scanner"]]

    # Also check soft vs sharp kernel stratification (same scanner)
    groups["soft_kernel_same_scanner"] = base[base["same_scanner"] & base["is_soft_kernel_1"]]
    groups["sharp_kernel_same_scanner"] = base[base["same_scanner"] & (~base["is_soft_kernel_1"])]

    results = {}
    print("\n=== SUMMARY TABLE (same-kernel consecutive pairs) ===")
    print(f"{'Group':42s} {'Pairs':>7s} {'Vol rSD%':>9s} {'Mass rSD%':>10s} {'Vol>10%':>8s} {'Mass>10%':>9s} {'Slope':>7s} {'F2@20 V/M':>12s}")
    for name, df_g in groups.items():
        # Run full bootstrap CI for key headline groups only to stay snappy
        do_boot = 1000 if name in {
            "all_same_kernel_270_460_clean",
            "same_scanner_same_kernel",
            "changed_scanner_same_kernel",
            "breath_submax_one_only_sk",
            "fibrosis61_both_sk",
            "near_const_vol_lt2pct_same_scanner",
        } else 0
        res = cluster_bootstrap_pair_metrics(df_g, n_boot=do_boot, seed=42)
        results[name] = res
        if res["n_pairs"] > 0:
            v = res["vol"]
            m = res["mass"]
            sl = res["delta_log_slope"]["slope"]
            print(
                f"{name:42s} {res['n_pairs']:7d} {v['robust_sd_pct']:8.2f}% {m['robust_sd_pct']:9.2f}% "
                f"{v['pct_gt_10']:7.2f}% {m['pct_gt_10']:8.2f}% {sl:7.3f} {v['false_2pp_at_20']:5.1f}/{m['false_2pp_at_20']:5.1f}%"
            )

    # Top manufacturer/kernel breakdown (same scanner)
    by_mfr = {}
    for mfr, df_m in base[base["same_scanner"]].groupby("mfr_norm_1"):
        if len(df_m) >= 200:
            by_mfr[str(mfr)] = cluster_bootstrap_pair_metrics(df_m, n_boot=0)

    by_kernel = {}
    for kern, df_k in base[base["same_scanner"]].groupby("kernel_norm_1"):
        if len(df_k) >= 300:
            by_kernel[str(kern)] = cluster_bootstrap_pair_metrics(df_k, n_boot=0)

    # Breath-only ML training pairs
    breath_only = count_breath_only_training_pairs(scans, scr, yr_flags, prsn)
    print("\n=== BREATH-ONLY TRAINING PAIRS (same scanner & kernel) ===")
    print(json.dumps(breath_only, indent=2))

    # RIDER Lung CT stats
    rider = rider_lung_ct_stats()
    print("\n=== RIDER Lung CT ===")
    print(json.dumps(rider, indent=2))

    # CT-FM verified via HF API earlier (record exact JSON facts)
    ctfm = {
        "feature_extractor_repo": "project-lighter/ct_fm_feature_extractor",
        "feature_extractor_sha": "527b0d1c262b433396c85ff2de84c427b26945a1",
        "feature_extractor_license": "apache-2.0",
        "feature_extractor_gated": False,
        "feature_extractor_params_f32": 77774944,
        "feature_extractor_file_bytes": 311116176,
        "feature_extractor_file_MB": 311.12,
        "segresnet_repo": "project-lighter/ct_fm_segresnet",
        "segresnet_sha": "6963196211f4961635aef9401703612186ccb5d6",
        "segresnet_license": "apache-2.0",
        "segresnet_gated": False,
        "segresnet_params_f32": 87179170,
        "segresnet_file_bytes": 348740128,
        "segresnet_file_MB": 348.74,
        "arxiv": "2501.09001",
    }

    # Check dt_days distribution for consecutive pairs
    dt_summary = {
        "n_with_dt": int(pairs["dt_days"].notna().sum()),
        "n_missing_dt": int(pairs["dt_days"].isna().sum()),
        "q01": float(pairs["dt_days"].quantile(0.01)),
        "q05": float(pairs["dt_days"].quantile(0.05)),
        "q50": float(pairs["dt_days"].quantile(0.50)),
        "q95": float(pairs["dt_days"].quantile(0.95)),
        "q99": float(pairs["dt_days"].quantile(0.99)),
        "pct_in_270_460": float(100.0 * pairs["annual_window_270_460"].mean()),
    }

    # Check how many same-scanner breath-only pairs also exist with |ΔVol|>10% & |ΔMass|<3% & both have fibrosis code 61
    summary = {
        "provenance": {
            "zenodo_concept_doi": "10.5281/zenodo.8347011",
            "zenodo_latest_record_id": 13900142,
            "zenodo_latest_doi": "10.5281/zenodo.13900142",
            "zenodo_file": "pyradiomics_features_parquet.zip",
            "zenodo_file_bytes": 1436750506,
            "zenodo_md5": "fce128321e6d6fbd6771e1a90d6891b6",
            "license": "CC BY 4.0",
            "totalsegmentator_version": "v1.5.6",
            "idc_index_version": "0.14.0",
            "idc_data_version": "26.0.0",
            "nlst_raw_ct_series_in_idc": 203087,
            "nlst_totalseg_series_in_idc": 126051,
            "series_with_all_5_lobes_valid": int(len(scans)),
        },
        "sanity_checks": sanity,
        "clinical_tables": clinical_status,
        "inter_scan_interval_days": dt_summary,
        "cross_sectional_log_density_vs_log_vol": xs_slope,
        "dedup_summary": {
            "matched_kernel_scans": int(len(dedup)),
            "matched_kernel_patients": int(dedup["PatientID"].nunique()),
            "all_consecutive_pairs": int(len(pairs)),
            "same_kernel_270_460_clean_pairs": int(len(base)),
            "same_scanner_same_kernel_pairs": int(base["same_scanner"].sum()),
            "changed_scanner_same_kernel_pairs": int((~base["same_scanner"]).sum()),
        },
        "groups": results,
        "by_manufacturer_same_scanner": by_mfr,
        "by_kernel_same_scanner": by_kernel,
        "breath_only_training_pairs": breath_only,
        "rider_lung_ct": rider,
        "ct_fm": ctfm,
    }

    with open(ROOT / "analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save lean pair table for figure generation & downstream Week-1/2 sampling
    plot_cols = [
        "PatientID", "pair_label", "dt_days",
        "CT_SeriesInstanceUID_1", "CT_SeriesInstanceUID_2",
        "mfr_norm_1", "mfr_norm_2", "scanner_id_1", "scanner_id_2",
        "kernel_norm_1", "kernel_norm_2", "is_soft_kernel_1",
        "slice_mm_1", "slice_mm_2", "same_scanner", "same_mfr", "same_slice",
        "vol_ml_1", "vol_ml_2", "mass_g_1", "mass_g_2",
        "mean_hu_1", "mean_hu_2", "mean_density_g_ml_1", "mean_density_g_ml_2",
        "trachea_mean_hu_1", "trachea_mean_hu_2",
        "dvol_pct", "dmass_pct", "dlog_vol", "dlog_dens", "dlog_mass", "dhu", "dtrachea_hu",
        "breath_any", "breath_one_only", "breath_both",
        "fibrosis61_any", "fibrosis61_both", "fibrosis61_baseline",
        "emphysema59_any", "emphysema59_both",
        "pleural_atel_consol_any",
    ]
    base[plot_cols].to_parquet(DATA / "nlst_same_kernel_pairs.parquet", index=False)
    print(f"\nSaved {ROOT / 'analysis_summary.json'}")
    print(f"Saved {DATA / 'nlst_same_kernel_pairs.parquet'} ({len(base):,} rows)")


if __name__ == "__main__":
    main()
