"""Task 1: Full-scale 1-point & 2-point internal HU calibration across all 39,330 NLST pairs.

Joins TotalSegmentator PyRadiomics Aorta.parquet + Trachea.parquet + 5 lung lobe parquets
onto nlst_same_kernel_pairs.parquet and evaluates:
  (a) Raw mass
  (b) 1-point air-anchored mass (Trachea.Median, Trachea.Percentile_10th), universal & conditional
  (c) 2-point Air+Blood linear HU calibration (Trachea -> -1000, Aorta.Median -> +40), universal & conditional
Also verifies exact linearity against per-lobe summation and prepares cohort metadata with SEG UIDs.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
LOBES_DIR = DATA_DIR / "lobes" / "pyradiomics_features_parquet"
ZIP_PATH = DATA_DIR / "pyradiomics_features_parquet.zip"
OUT_DIR = BASE / "voxel_study" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOBE_FILES = [
    "Upper lobe of lung_Left.parquet",
    "Lower lobe of lung_Left.parquet",
    "Upper lobe of lung_Right.parquet",
    "Middle lobe of right lung.parquet",
    "Lower lobe of lung_Right.parquet",
]


def robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def pct_over(x: np.ndarray, thresh: float = 10.0) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(100.0 * np.mean(np.abs(x) > thresh)) if len(x) else float("nan")


def false_move_rate(ratio_d1_over_d2: np.ndarray, baseline_pct: float = 20.0, thresh_pp: float = 2.0) -> float:
    r = np.asarray(ratio_d1_over_d2, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan")
    return float(100.0 * np.mean(np.abs(baseline_pct * (r - 1.0)) >= thresh_pp))


def ols_slope(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10:
        return {"slope": float("nan"), "trimmed_slope": float("nan"), "pearson_r": float("nan"), "intercept": float("nan")}
    xm, ym = x - x.mean(), y - y.mean()
    denom = float(np.dot(xm, xm))
    slope = float(np.dot(xm, ym) / denom) if denom > 0 else float("nan")
    intercept = float(y.mean() - slope * x.mean()) if np.isfinite(slope) else float("nan")
    r = float(np.corrcoef(x, y)[0, 1]) if denom > 0 else float("nan")
    if len(x) >= 100:
        xlo, xhi = np.percentile(x, [0.5, 99.5])
        ylo, yhi = np.percentile(y, [0.5, 99.5])
        tm = (x >= xlo) & (x <= xhi) & (y >= ylo) & (y <= yhi)
        xt, yt = x[tm], y[tm]
        xtm, ytm = xt - xt.mean(), yt - yt.mean()
        d2 = float(np.dot(xtm, xtm))
        tslope = float(np.dot(xtm, ytm) / d2) if d2 > 0 else float("nan")
    else:
        tslope = float("nan")
    return {"slope": slope, "trimmed_slope": tslope, "pearson_r": r, "intercept": intercept}


def load_roi_from_parquet(source: Path | bytes, prefix: str, cols: list[str]) -> pd.DataFrame:
    if isinstance(source, Path):
        df = pd.read_parquet(source, columns=["CT_SeriesInstanceUID", "SEG_SeriesInstanceUID"] + cols)
    else:
        df = pq.read_table(io.BytesIO(source), columns=["CT_SeriesInstanceUID", "SEG_SeriesInstanceUID"] + cols).to_pandas()
    # Check uniqueness on CT_SeriesInstanceUID
    dup = int(df["CT_SeriesInstanceUID"].duplicated().sum())
    if dup > 0:
        df = df.drop_duplicates(subset=["CT_SeriesInstanceUID"], keep="first")
    rename = {"SEG_SeriesInstanceUID": f"{prefix}_seg_uid"}
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        rename[c] = f"{prefix}_{c.lower()}"
    return df.rename(columns=rename), dup


def main() -> None:
    print("Loading nlst_same_kernel_pairs.parquet...")
    pairs = pd.read_parquet(DATA_DIR / "nlst_same_kernel_pairs.parquet")
    print(f"Pairs loaded: {len(pairs):,}")

    roi_cols = [
        "Mean",
        "Median",
        "Percentile_10th",
        "Percentile_90th",
        "Minimum_grey_level",
        "Maximum_grey_level",
        "Interquartile_range",
        "Volume_from_Voxel_Summation",
    ]

    print("Loading Trachea.parquet...")
    trach, dup_t = load_roi_from_parquet(LOBES_DIR / "Trachea.parquet", "trach", roi_cols)
    print(f"  Trachea rows: {len(trach):,}, dup CT UIDs: {dup_t}")

    aorta_path = LOBES_DIR / "Aorta.parquet"
    if aorta_path.exists():
        print("Loading Aorta.parquet...")
        aorta, dup_a = load_roi_from_parquet(aorta_path, "aorta", roi_cols)
    else:
        print("Loading Aorta.parquet from zip...")
        with zipfile.ZipFile(ZIP_PATH) as zf:
            aorta_bytes = zf.read("pyradiomics_features_parquet/Aorta.parquet")
        aorta, dup_a = load_roi_from_parquet(aorta_bytes, "aorta", roi_cols)
    print(f"  Aorta rows: {len(aorta):,}, dup CT UIDs: {dup_a}")

    # Load 5 lobes just to verify exact linearity with mean_hu and grab lobe SEG UIDs + lobe vols/means for verification
    print("Loading 5 lung lobe parquets to verify linearity & extract lobe SEG UIDs...")
    lobe_df = None
    for i, fname in enumerate(LOBE_FILES):
        ldf = pd.read_parquet(
            LOBES_DIR / fname,
            columns=["CT_SeriesInstanceUID", "SEG_SeriesInstanceUID", "Volume_from_Voxel_Summation", "Mean"],
        ).drop_duplicates(subset=["CT_SeriesInstanceUID"], keep="first")
        ldf["Volume_from_Voxel_Summation"] = pd.to_numeric(ldf["Volume_from_Voxel_Summation"], errors="coerce").astype(float)
        ldf["Mean"] = pd.to_numeric(ldf["Mean"], errors="coerce").astype(float)
        ldf = ldf.rename(
            columns={
                "SEG_SeriesInstanceUID": f"lobe{i}_seg_uid",
                "Volume_from_Voxel_Summation": f"lobe{i}_vol_mm3",
                "Mean": f"lobe{i}_mean_hu",
            }
        )
        lobe_df = ldf if lobe_df is None else lobe_df.merge(ldf, on="CT_SeriesInstanceUID", how="inner")
    lobe_vol_sum = sum(lobe_df[f"lobe{i}_vol_mm3"] for i in range(5)) / 1000.0
    lobe_hu_wmean = sum(lobe_df[f"lobe{i}_vol_mm3"] * lobe_df[f"lobe{i}_mean_hu"] for i in range(5)) / (lobe_vol_sum * 1000.0)
    lobe_meta = pd.DataFrame(
        {
            "CT_SeriesInstanceUID": lobe_df["CT_SeriesInstanceUID"],
            "seg_uid": lobe_df["lobe0_seg_uid"],
            "lobe_vol_ml": lobe_vol_sum,
            "lobe_mean_hu": lobe_hu_wmean,
            "seg_all_match": (
                (lobe_df["lobe0_seg_uid"] == lobe_df["lobe1_seg_uid"])
                & (lobe_df["lobe0_seg_uid"] == lobe_df["lobe2_seg_uid"])
                & (lobe_df["lobe0_seg_uid"] == lobe_df["lobe3_seg_uid"])
                & (lobe_df["lobe0_seg_uid"] == lobe_df["lobe4_seg_uid"])
            ),
        }
    )
    print(f"  Lobe meta rows: {len(lobe_meta):,}, all 5 lobe SEG UIDs identical: {lobe_meta['seg_all_match'].all()}")

    # Join scan 1 and scan 2
    df = pairs.copy()
    for suf in ["1", "2"]:
        uid_col = f"CT_SeriesInstanceUID_{suf}"
        t_sub = trach.rename(columns={c: f"{c}_{suf}" for c in trach.columns if c != "CT_SeriesInstanceUID"})
        a_sub = aorta.rename(columns={c: f"{c}_{suf}" for c in aorta.columns if c != "CT_SeriesInstanceUID"})
        l_sub = lobe_meta.rename(columns={c: f"{c}_{suf}" for c in lobe_meta.columns if c != "CT_SeriesInstanceUID"})
        df = df.merge(t_sub, left_on=uid_col, right_on="CT_SeriesInstanceUID", how="left").drop(columns=["CT_SeriesInstanceUID"])
        df = df.merge(a_sub, left_on=uid_col, right_on="CT_SeriesInstanceUID", how="left").drop(columns=["CT_SeriesInstanceUID"])
        df = df.merge(l_sub, left_on=uid_col, right_on="CT_SeriesInstanceUID", how="left").drop(columns=["CT_SeriesInstanceUID"])

    # Verify linearity match against pairs vol_ml and mean_hu
    vol_diff_max = float(np.nanmax(np.abs(df["vol_ml_1"] - df["lobe_vol_ml_1"])))
    hu_diff_max = float(np.nanmax(np.abs(df["mean_hu_1"] - df["lobe_mean_hu_1"])))
    seg_match_t1 = float(np.mean(df["trach_seg_uid_1"].dropna() == df.loc[df["trach_seg_uid_1"].notna(), "seg_uid_1"]))
    seg_match_a1 = float(np.mean(df["aorta_seg_uid_1"].dropna() == df.loc[df["aorta_seg_uid_1"].notna(), "seg_uid_1"]))
    print(f"Linearity check: max |vol_ml_1 - lobe_sum| = {vol_diff_max:.6f} mL, max |mean_hu_1 - lobe_wmean| = {hu_diff_max:.6f} HU")
    print(f"SEG UID match rate: trach={seg_match_t1*100:.2f}%, aorta={seg_match_a1*100:.2f}%")

    # Save the enriched pairs parquet for Task 2 cohort selection, including SEG UIDs
    keep_cols = list(pairs.columns) + [
        "seg_uid_1", "seg_uid_2",
        "trach_seg_uid_1", "trach_seg_uid_2",
        "aorta_seg_uid_1", "aorta_seg_uid_2",
        "trach_mean_1", "trach_mean_2",
        "trach_median_1", "trach_median_2",
        "trach_percentile_10th_1", "trach_percentile_10th_2",
        "trach_minimum_grey_level_1", "trach_minimum_grey_level_2",
        "trach_interquartile_range_1", "trach_interquartile_range_2",
        "trach_volume_from_voxel_summation_1", "trach_volume_from_voxel_summation_2",
        "aorta_mean_1", "aorta_mean_2",
        "aorta_median_1", "aorta_median_2",
        "aorta_percentile_10th_1", "aorta_percentile_10th_2",
        "aorta_percentile_90th_1", "aorta_percentile_90th_2",
        "aorta_interquartile_range_1", "aorta_interquartile_range_2",
        "aorta_volume_from_voxel_summation_1", "aorta_volume_from_voxel_summation_2",
    ]
    df[keep_cols].to_parquet(OUT_DIR / "nlst_pairs_with_seg.parquet", index=False)

    # Manufacturer QC summary for Trachea and Aorta
    print("\n--- Manufacturer ROI Diagnostics (scan 1 of unique pairs) ---")
    roi_diag = {}
    for mfr in ["GE MEDICAL SYSTEMS", "SIEMENS", "PHILIPS", "TOSHIBA"]:
        sub = df[(df["same_scanner"]) & (df["mfr_norm_1"] == mfr)]
        unclip1 = sub["trach_minimum_grey_level_1"] < -1025.0
        unclip2 = sub["trach_minimum_grey_level_2"] < -1025.0
        d = {
            "n_pairs": int(len(sub)),
            "pct_trach_missing_any": float(100.0 * (sub["trach_median_1"].isna() | sub["trach_median_2"].isna()).mean()),
            "pct_aorta_missing_any": float(100.0 * (sub["aorta_median_1"].isna() | sub["aorta_median_2"].isna()).mean()),
            "pct_unclipped_scan1": float(100.0 * unclip1.mean()),
            "pct_unclipped_both": float(100.0 * (unclip1 & unclip2).mean()),
            "pct_unclipped_mixed": float(100.0 * (unclip1 ^ unclip2).mean()),
            "trach_min_p10_p50_p90": [float(x) for x in np.nanpercentile(sub["trach_minimum_grey_level_1"], [10, 50, 90])],
            "trach_med_p10_p50_p90": [float(x) for x in np.nanpercentile(sub["trach_median_1"], [10, 50, 90])],
            "trach_p10_p10_p50_p90": [float(x) for x in np.nanpercentile(sub["trach_percentile_10th_1"], [10, 50, 90])],
            "trach_iqr_median": float(np.nanmedian(sub["trach_interquartile_range_1"])),
            "dtrach_med_rsd_hu": robust_sd((sub["trach_median_2"] - sub["trach_median_1"]).to_numpy()),
            "dtrach_p10_rsd_hu": robust_sd((sub["trach_percentile_10th_2"] - sub["trach_percentile_10th_1"]).to_numpy()),
            "aorta_med_p10_p50_p90": [float(x) for x in np.nanpercentile(sub["aorta_median_1"], [10, 50, 90])],
            "aorta_iqr_median": float(np.nanmedian(sub["aorta_interquartile_range_1"])),
            "daorta_med_rsd_hu": robust_sd((sub["aorta_median_2"] - sub["aorta_median_1"]).to_numpy()),
            "span_med_p10_p50_p90": [float(x) for x in np.nanpercentile(sub["aorta_median_1"] - sub["trach_median_1"], [10, 50, 90])],
            "corr_dtrach_med_dmass_raw": float(sub[["trach_median_1", "trach_median_2", "dmass_pct"]].dropna().assign(dt=lambda x: x["trach_median_2"] - x["trach_median_1"])[["dt", "dmass_pct"]].corr().iloc[0, 1]),
            "corr_daorta_med_dmass_raw": float(sub[["aorta_median_1", "aorta_median_2", "dmass_pct"]].dropna().assign(da=lambda x: x["aorta_median_2"] - x["aorta_median_1"])[["da", "dmass_pct"]].corr().iloc[0, 1]),
        }
        roi_diag[mfr] = d
        print(
            f"  {mfr:20s} n={d['n_pairs']:6,d} unclip(1/both/mix)={d['pct_unclipped_scan1']:5.1f}/{d['pct_unclipped_both']:5.1f}/{d['pct_unclipped_mixed']:4.1f}% "
            f"| TrachMed p50={d['trach_med_p10_p50_p90'][1]:7.1f} (d rSD={d['dtrach_med_rsd_hu']:5.1f}) "
            f"| TrachP10 p50={d['trach_p10_p10_p50_p90'][1]:7.1f} (d rSD={d['dtrach_p10_rsd_hu']:5.1f}) "
            f"| AortaMed p50={d['aorta_med_p10_p50_p90'][1]:5.1f} (d rSD={d['daorta_med_rsd_hu']:4.1f}, IQR={d['aorta_iqr_median']:4.1f}) "
            f"| r(dT,dM)={d['corr_dtrach_med_dmass_raw']:+.3f} r(dA,dM)={d['corr_daorta_med_dmass_raw']:+.3f}"
        )

    # Compute calibrated mean_hu and mass for all methods
    hu1 = df["mean_hu_1"].to_numpy(dtype=float)
    hu2 = df["mean_hu_2"].to_numpy(dtype=float)
    v1 = df["vol_ml_1"].to_numpy(dtype=float)
    v2 = df["vol_ml_2"].to_numpy(dtype=float)

    tmed1 = df["trach_median_1"].to_numpy(dtype=float)
    tmed2 = df["trach_median_2"].to_numpy(dtype=float)
    tp10_1 = df["trach_percentile_10th_1"].to_numpy(dtype=float)
    tp10_2 = df["trach_percentile_10th_2"].to_numpy(dtype=float)
    tmin1 = df["trach_minimum_grey_level_1"].to_numpy(dtype=float)
    tmin2 = df["trach_minimum_grey_level_2"].to_numpy(dtype=float)
    amed1 = df["aorta_median_1"].to_numpy(dtype=float)
    amed2 = df["aorta_median_2"].to_numpy(dtype=float)

    unclip1 = np.isfinite(tmin1) & (tmin1 < -1025.0)
    unclip2 = np.isfinite(tmin2) & (tmin2 < -1025.0)
    tosh1 = (df["mfr_norm_1"] == "TOSHIBA").to_numpy()
    tosh2 = (df["mfr_norm_2"] == "TOSHIBA").to_numpy()

    def air_1pt(hu: np.ndarray, hair: np.ndarray, apply_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        # HU_cal = HU - HU_air - 1000  => density = (HU_cal + 1000)/1000 = (HU - HU_air)/1000
        hu_cal = hu.copy()
        if apply_mask is None:
            m = np.ones_like(hu, dtype=bool)
        else:
            m = apply_mask
        miss = m & ~np.isfinite(hair)
        hu_cal[miss] = np.nan
        ok = m & np.isfinite(hair)
        hu_cal[ok] = hu[ok] - hair[ok] - 1000.0
        return hu_cal, {"missing_air": int(miss.sum())}

    def air_blood_2pt(
        hu: np.ndarray, hair: np.ndarray, hblood: np.ndarray, apply_mask: np.ndarray | None = None, min_span: float = 500.0
    ) -> tuple[np.ndarray, dict]:
        hu_cal = hu.copy()
        m = np.ones_like(hu, dtype=bool) if apply_mask is None else apply_mask
        miss_air = m & ~np.isfinite(hair)
        miss_blood = m & ~np.isfinite(hblood)
        span = hblood - hair
        bad_span = m & np.isfinite(hair) & np.isfinite(hblood) & (span < min_span)
        bad_order = m & np.isfinite(hair) & np.isfinite(hblood) & (span <= 0)
        ok = m & np.isfinite(hair) & np.isfinite(hblood) & (span >= min_span)
        hu_cal[miss_air | miss_blood | bad_span] = np.nan
        hu_cal[ok] = -1000.0 + (hu[ok] - hair[ok]) * 1040.0 / span[ok]
        return hu_cal, {
            "missing_air": int(miss_air.sum()),
            "missing_blood": int(miss_blood.sum()),
            "bad_span_lt_500": int(bad_span.sum()),
            "nonpos_span": int(bad_order.sum()),
        }

    # Build method dictionary: name -> (hu1_cal, hu2_cal, drop_info_scan1, drop_info_scan2)
    methods_raw = {
        "raw": (hu1, hu2, {}, {}),
        "air1_tmed_univ": (*air_1pt(hu1, tmed1)[0:1], *air_1pt(hu2, tmed2)[0:1], air_1pt(hu1, tmed1)[1], air_1pt(hu2, tmed2)[1]),
        "air1_tp10_univ": (*air_1pt(hu1, tp10_1)[0:1], *air_1pt(hu2, tp10_2)[0:1], air_1pt(hu1, tp10_1)[1], air_1pt(hu2, tp10_2)[1]),
        "air1_tmed_cond_unclip": (*air_1pt(hu1, tmed1, unclip1)[0:1], *air_1pt(hu2, tmed2, unclip2)[0:1], air_1pt(hu1, tmed1, unclip1)[1], air_1pt(hu2, tmed2, unclip2)[1]),
        "air1_tp10_cond_unclip": (*air_1pt(hu1, tp10_1, unclip1)[0:1], *air_1pt(hu2, tp10_2, unclip2)[0:1], air_1pt(hu1, tp10_1, unclip1)[1], air_1pt(hu2, tp10_2, unclip2)[1]),
        "air1_tmed_cond_tosh": (*air_1pt(hu1, tmed1, tosh1)[0:1], *air_1pt(hu2, tmed2, tosh2)[0:1], air_1pt(hu1, tmed1, tosh1)[1], air_1pt(hu2, tmed2, tosh2)[1]),
        "air1_tp10_cond_tosh": (*air_1pt(hu1, tp10_1, tosh1)[0:1], *air_1pt(hu2, tp10_2, tosh2)[0:1], air_1pt(hu1, tp10_1, tosh1)[1], air_1pt(hu2, tp10_2, tosh2)[1]),
        "airblood2_tmed_univ": (*air_blood_2pt(hu1, tmed1, amed1)[0:1], *air_blood_2pt(hu2, tmed2, amed2)[0:1], air_blood_2pt(hu1, tmed1, amed1)[1], air_blood_2pt(hu2, tmed2, amed2)[1]),
        "airblood2_tp10_univ": (*air_blood_2pt(hu1, tp10_1, amed1)[0:1], *air_blood_2pt(hu2, tp10_2, amed2)[0:1], air_blood_2pt(hu1, tp10_1, amed1)[1], air_blood_2pt(hu2, tp10_2, amed2)[1]),
        "airblood2_tmed_cond_unclip": (*air_blood_2pt(hu1, tmed1, amed1, unclip1)[0:1], *air_blood_2pt(hu2, tmed2, amed2, unclip2)[0:1], air_blood_2pt(hu1, tmed1, amed1, unclip1)[1], air_blood_2pt(hu2, tmed2, amed2, unclip2)[1]),
        "airblood2_tp10_cond_unclip": (*air_blood_2pt(hu1, tp10_1, amed1, unclip1)[0:1], *air_blood_2pt(hu2, tp10_2, amed2, unclip2)[0:1], air_blood_2pt(hu1, tp10_1, amed1, unclip1)[1], air_blood_2pt(hu2, tp10_2, amed2, unclip2)[1]),
        "airblood2_tmed_cond_tosh": (*air_blood_2pt(hu1, tmed1, amed1, tosh1)[0:1], *air_blood_2pt(hu2, tmed2, amed2, tosh2)[0:1], air_blood_2pt(hu1, tmed1, amed1, tosh1)[1], air_blood_2pt(hu2, tmed2, amed2, tosh2)[1]),
        "airblood2_tp10_cond_tosh": (*air_blood_2pt(hu1, tp10_1, amed1, tosh1)[0:1], *air_blood_2pt(hu2, tp10_2, amed2, tosh2)[0:1], air_blood_2pt(hu1, tp10_1, amed1, tosh1)[1], air_blood_2pt(hu2, tp10_2, amed2, tosh2)[1]),
    }

    # Strata definitions
    gsp = df["mfr_norm_1"].isin(["GE MEDICAL SYSTEMS", "SIEMENS", "PHILIPS"]).to_numpy()
    same = df["same_scanner"].to_numpy(dtype=bool)
    tosh = (df["mfr_norm_1"] == "TOSHIBA").to_numpy()
    near_const = (np.abs(df["dvol_pct"].to_numpy()) < 2.0) & same & gsp
    breath = df["breath_one_only"].to_numpy(dtype=bool)
    fib61_gsp = df["fibrosis61_both"].to_numpy(dtype=bool) & same & gsp

    strata = {
        "all_same_kernel": np.ones(len(df), dtype=bool),
        "gsp_same_scanner": same & gsp,
        "toshiba_same_scanner": same & tosh,
        "changed_model_same_kernel": ~same,
        "near_const_vol_gsp": near_const,
        "breath_one_only": breath,
        "fibrosis61_both_gsp": fib61_gsp,
    }

    results: dict = {
        "n_total_pairs": int(len(df)),
        "linearity_check": {
            "max_abs_vol_diff_ml": vol_diff_max,
            "max_abs_hu_diff": hu_diff_max,
            "trach_seg_uid_match_pct": seg_match_t1 * 100.0,
            "aorta_seg_uid_match_pct": seg_match_a1 * 100.0,
        },
        "manufacturer_roi_diagnostics": roi_diag,
        "strata_counts": {k: int(v.sum()) for k, v in strata.items()},
        "methods": {},
        "volume_baseline": {},
    }

    # Volume baseline per stratum
    for sname, smask in strata.items():
        dv = 100.0 * (v2[smask] - v1[smask]) / v1[smask]
        results["volume_baseline"][sname] = {
            "n": int(smask.sum()),
            "vol_rsd_pct": robust_sd(dv),
            "vol_gt_10_pct": pct_over(dv, 10.0),
            "vol_false_ge_2pp_20": false_move_rate(v1[smask] / v2[smask], 20.0, 2.0),
        }

    # Evaluate each method on each stratum
    print("\n=== FULL-SCALE HU CALIBRATION RESULTS ===")
    for mname, (h1c, h2c, d1_info, d2_info) in methods_raw.items():
        rho1 = (h1c + 1000.0) / 1000.0
        rho2 = (h2c + 1000.0) / 1000.0
        m1 = v1 * rho1
        m2 = v2 * rho2

        results["methods"][mname] = {
            "global_drop_scan1": d1_info,
            "global_drop_scan2": d2_info,
            "strata": {},
        }

        print(f"\nMethod: {mname}")
        for sname, smask in strata.items():
            n_tot = int(smask.sum())
            finite_roi = smask & np.isfinite(rho1) & np.isfinite(rho2)
            pos_rho = finite_roi & (rho1 > 0) & (rho2 > 0)
            n_nonpos = int((finite_roi & ~pos_rho).sum())
            n_valid = int(pos_rho.sum())
            n_drop = n_tot - n_valid

            dm_pct = 100.0 * (m2[pos_rho] - m1[pos_rho]) / m1[pos_rho]
            dlog_m = np.log(m2[pos_rho] / m1[pos_rho])
            dlog_v = np.log(v2[pos_rho] / v1[pos_rho])
            dlog_rho = np.log(rho2[pos_rho] / rho1[pos_rho])
            sl = ols_slope(dlog_v, dlog_rho)

            rec = {
                "n_total": n_tot,
                "n_valid": n_valid,
                "n_dropped": n_drop,
                "n_dropped_nonpos_density": n_nonpos,
                "mass_rsd_pct": robust_sd(dm_pct),
                "mass_log_rsd_pct": 100.0 * robust_sd(dlog_m),
                "mass_median_abs_pct": float(np.median(np.abs(dm_pct))),
                "mass_gt_10_pct": pct_over(dm_pct, 10.0),
                "false_ge_2pp_20": false_move_rate(m1[pos_rho] / m2[pos_rho], 20.0, 2.0),
                "false_ge_2pp_10": false_move_rate(m1[pos_rho] / m2[pos_rho], 10.0, 2.0),
                "false_ge_2pp_30": false_move_rate(m1[pos_rho] / m2[pos_rho], 30.0, 2.0),
                "dlog_rho_dlog_v_slope": sl["slope"],
                "dlog_rho_dlog_v_trimmed_slope": sl["trimmed_slope"],
                "dlog_rho_dlog_v_r": sl["pearson_r"],
                "median_rho1_g_ml": float(np.median(rho1[pos_rho])),
            }
            results["methods"][mname]["strata"][sname] = rec
            print(
                f"  {sname:26s} n={n_valid:6,d} (drop={n_drop:4d}, <=0:{n_nonpos:3d}) "
                f"| rSD={rec['mass_rsd_pct']:5.2f}% | >10%={rec['mass_gt_10_pct']:5.2f}% "
                f"| false>=2pp@20%={rec['false_ge_2pp_20']:5.2f}% "
                f"| slope={rec['dlog_rho_dlog_v_slope']:+.3f} (trim={rec['dlog_rho_dlog_v_trimmed_slope']:+.3f})"
            )

    # Also check the Toshiba unclipped conditional at pair level vs scan level, and Aorta.Median outliers
    # Check what fraction of universal drop comes from missing Trachea/Aorta vs bad_span vs rho<=0
    t_missing_any = ~(np.isfinite(tmed1) & np.isfinite(tmed2))
    a_missing_any = ~(np.isfinite(amed1) & np.isfinite(amed2))
    bad_span_any = np.isfinite(tmed1) & np.isfinite(amed1) & ((amed1 - tmed1) < 500) | (np.isfinite(tmed2) & np.isfinite(amed2) & ((amed2 - tmed2) < 500))
    results["global_pair_drop_breakdown"] = {
        "trachea_missing_either_scan": int(t_missing_any.sum()),
        "aorta_missing_either_scan": int(a_missing_any.sum()),
        "span_lt_500_either_scan": int(bad_span_any.sum()),
        "unclip_scan1_count": int(unclip1.sum()),
        "unclip_scan2_count": int(unclip2.sum()),
        "unclip_either_count": int((unclip1 | unclip2).sum()),
        "unclip_gsp_count": int(((unclip1 | unclip2) & gsp).sum()),
        "unclip_toshiba_count": int(((unclip1 | unclip2) & tosh).sum()),
    }
    print("\nGlobal pair drop breakdown:", results["global_pair_drop_breakdown"])

    # Also report Toshiba-only raw vs air1_tmed vs air1_tp10 vs airblood2_tmed vs airblood2_tp10 with both missing_min_lt_1025 checks
    # Check the small subset of Toshiba pairs where Trachea.Min >= -1025 vs < -1025
    tosh_mask = same & tosh
    both_unclip = tosh_mask & unclip1 & unclip2
    mixed_clip = tosh_mask & (unclip1 ^ unclip2)
    both_clip = tosh_mask & ~unclip1 & ~unclip2
    print(f"\nToshiba same-scanner breakdown: total={tosh_mask.sum()}, both_unclip={both_unclip.sum()}, mixed={mixed_clip.sum()}, both_clip={both_clip.sum()}")
    for lbl, mm in [("tosh_both_unclip", both_unclip), ("tosh_mixed", mixed_clip), ("tosh_both_clip", both_clip)]:
        if mm.sum() == 0:
            continue
        dm_raw = 100.0 * (v2[mm] * (hu2[mm] + 1000) - v1[mm] * (hu1[mm] + 1000)) / (v1[mm] * (hu1[mm] + 1000))
        ok_t = mm & np.isfinite(tmed1) & np.isfinite(tmed2)
        dm_t = 100.0 * (v2[ok_t] * (hu2[ok_t] - tmed2[ok_t]) - v1[ok_t] * (hu1[ok_t] - tmed1[ok_t])) / (v1[ok_t] * (hu1[ok_t] - tmed1[ok_t]))
        print(f"  {lbl:18s} n={mm.sum():4d} raw rSD={robust_sd(dm_raw):5.2f}% | air1_tmed rSD={robust_sd(dm_t):5.2f}% | dTrachMed rSD={robust_sd((tmed2[ok_t]-tmed1[ok_t])):5.2f} HU")
        results["toshiba_clip_breakdown"] = results.get("toshiba_clip_breakdown", {})
        results["toshiba_clip_breakdown"][lbl] = {
            "n": int(mm.sum()),
            "raw_mass_rsd_pct": robust_sd(dm_raw),
            "air1_tmed_mass_rsd_pct": robust_sd(dm_t),
            "dtrach_med_rsd_hu": robust_sd(tmed2[ok_t] - tmed1[ok_t]),
        }

    # Manufacturer breakdown for the 4 key methods (same scanner)
    results["per_manufacturer_same_scanner"] = {}
    print("\n--- Per-manufacturer same-scanner comparison ---")
    for mfr in ["GE MEDICAL SYSTEMS", "SIEMENS", "PHILIPS", "TOSHIBA"]:
        mm = same & (df["mfr_norm_1"] == mfr).to_numpy()
        row = {}
        for mname in ["raw", "air1_tmed_univ", "air1_tp10_univ", "airblood2_tmed_univ", "airblood2_tp10_univ", "air1_tmed_cond_unclip", "airblood2_tmed_cond_unclip"]:
            h1c, h2c = methods_raw[mname][0], methods_raw[mname][1]
            r1, r2 = (h1c + 1000.0) / 1000.0, (h2c + 1000.0) / 1000.0
            ok = mm & np.isfinite(r1) & np.isfinite(r2) & (r1 > 0) & (r2 > 0)
            dm = 100.0 * (v2[ok] * r2[ok] - v1[ok] * r1[ok]) / (v1[ok] * r1[ok])
            row[mname] = {"n": int(ok.sum()), "rsd": robust_sd(dm), "gt10": pct_over(dm, 10.0)}
        results["per_manufacturer_same_scanner"][mfr] = row
        print(
            f"  {mfr:20s} raw={row['raw']['rsd']:5.2f}% | air1_med={row['air1_tmed_univ']['rsd']:5.2f}% "
            f"| air1_p10={row['air1_tp10_univ']['rsd']:5.2f}% | 2pt_med={row['airblood2_tmed_univ']['rsd']:5.2f}% "
            f"| 2pt_p10={row['airblood2_tp10_univ']['rsd']:5.2f}% | cond1={row['air1_tmed_cond_unclip']['rsd']:5.2f}% "
            f"| cond2={row['airblood2_tmed_cond_unclip']['rsd']:5.2f}%"
        )

    out_json = OUT_DIR / "hu_calibration_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_json} and nlst_pairs_with_seg.parquet")


if __name__ == "__main__":
    main()
