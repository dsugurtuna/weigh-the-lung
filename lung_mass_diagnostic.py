#!/usr/bin/env python3
"""Longitudinal Lung Volume- vs. Mass-Normalized Fibrosis Diagnostic.

Tests whether longitudinal shifts in `% of lung volume` fibrosis extent (`fibrosis_pct`) are
driven by inspiratory breath-hold volume swings (`lung_vol_ml`), checks for scanner air-HU drift
(e.g., Toshiba/Canon Aquilion unclipped air drift) with optional conditional 1-point / 2-point
internal HU calibration, recomputes reference-density mass-normalized fibrosis (`fibrosis_per_g_pct`),
evaluates optional FVC shared-effort confounding and arm-level sample-size implications, and
emits a clear diagnostic status: USE_MASS_NORMALIZATION, NO_VOLUME_ARTIFACT,
CALIBRATE_HU_FIRST, or INCONCLUSIVE.

Required CSV columns:
    patient_id, visit_date, fibrosis_pct, lung_vol_ml, mean_hu

Optional CSV columns:
    trachea_median_hu, trachea_p10_hu, aorta_median_hu, mfr, kernel, fvc_ml, arm
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

REQUIRED_COLS = ["patient_id", "visit_date", "fibrosis_pct", "lung_vol_ml", "mean_hu"]
OPTIONAL_COLS = [
    "trachea_median_hu",
    "trachea_p10_hu",
    "aorta_median_hu",
    "mfr",
    "kernel",
    "fvc_ml",
    "arm",
]


def robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def ols_with_stats(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 3 or np.std(x) == 0:
        return {
            "n": int(n),
            "slope": float("nan"),
            "intercept": float("nan"),
            "se": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "p_value": float("nan"),
            "r": float("nan"),
        }
    res = stats.linregress(x, y)
    t_crit = float(stats.t.ppf(0.975, df=max(n - 2, 1)))
    se = float(res.stderr)
    return {
        "n": int(n),
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "se": se,
        "ci95_lo": float(res.slope - t_crit * se),
        "ci95_hi": float(res.slope + t_crit * se),
        "p_value": float(res.pvalue),
        "r": float(res.rvalue),
    }


def safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return {"n": int(len(x)), "r": float("nan"), "p_value": float("nan")}
    r, p = stats.pearsonr(x, y)
    return {"n": int(len(x)), "r": float(r), "p_value": float(p)}


def _is_toshiba_or_canon(series: pd.Series) -> np.ndarray:
    s = series.fillna("").astype(str).str.upper()
    return (s.str.contains("TOSHIBA") | s.str.contains("CANON")).to_numpy(dtype=bool)


def _pair_visits(df: pd.DataFrame, all_pairs: bool = False) -> pd.DataFrame:
    d = df.copy()
    d["visit_date_dt"] = pd.to_datetime(d["visit_date"], errors="coerce")
    # Fallback to string sort if visit_date is non-date visit index (e.g. 'T0', 'T1')
    if d["visit_date_dt"].isna().all():
        d["_sort_key"] = d["visit_date"].astype(str)
        use_dt = False
    else:
        d["_sort_key"] = d["visit_date_dt"]
        use_dt = True

    d = d.sort_values(["patient_id", "_sort_key"]).reset_index(drop=True)
    rows = []
    for pid, g in d.groupby("patient_id", sort=False):
        if len(g) < 2:
            continue
        idxs = g.index.tolist()
        pairs_idx = (
            [(idxs[i], idxs[j]) for i in range(len(idxs)) for j in range(i + 1, len(idxs))]
            if all_pairs
            else [(idxs[i], idxs[i + 1]) for i in range(len(idxs) - 1)]
        )
        for i1, i2 in pairs_idx:
            r1, r2 = d.loc[i1], d.loc[i2]
            rec: dict[str, Any] = {
                "patient_id": str(pid),
                "visit_date_1": str(r1["visit_date"]),
                "visit_date_2": str(r2["visit_date"]),
                "dt_days": float((r2["visit_date_dt"] - r1["visit_date_dt"]).days) if use_dt and pd.notna(r1["visit_date_dt"]) and pd.notna(r2["visit_date_dt"]) else float("nan"),
            }
            for col in ["fibrosis_pct", "lung_vol_ml", "mean_hu", "trachea_median_hu", "trachea_p10_hu", "aorta_median_hu", "fvc_ml"]:
                if col in d.columns:
                    rec[f"{col}_1"] = float(pd.to_numeric(r1[col], errors="coerce"))
                    rec[f"{col}_2"] = float(pd.to_numeric(r2[col], errors="coerce"))
            for col in ["mfr", "kernel", "arm"]:
                if col in d.columns:
                    rec[f"{col}_1"] = "" if pd.isna(r1[col]) else str(r1[col])
                    rec[f"{col}_2"] = "" if pd.isna(r2[col]) else str(r2[col])
            rows.append(rec)
    return pd.DataFrame(rows)


def _summarize_deltas(delta_pp: np.ndarray, thresh_pp: float = 2.0) -> dict[str, float]:
    x = np.asarray(delta_pp, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {
            "n": 0,
            "mean_pp": float("nan"),
            "sd_pp": float("nan"),
            "robust_sd_pp": float("nan"),
            "median_abs_pp": float("nan"),
            "pct_improve_ge_thresh": float("nan"),
            "pct_progress_ge_thresh": float("nan"),
            "pct_move_ge_thresh": float("nan"),
        }
    return {
        "n": int(len(x)),
        "mean_pp": float(np.mean(x)),
        "sd_pp": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "robust_sd_pp": robust_sd(x),
        "median_abs_pp": float(np.median(np.abs(x))),
        "pct_improve_ge_thresh": float(100.0 * np.mean(x <= -thresh_pp)),
        "pct_progress_ge_thresh": float(100.0 * np.mean(x >= thresh_pp)),
        "pct_move_ge_thresh": float(100.0 * np.mean(np.abs(x) >= thresh_pp)),
    }


def _apply_hu_calibration(
    pairs: pd.DataFrame,
    mode: str,
    flagged_pair_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str, int]:
    """Compute effective mean_hu_1/2 under requested calibration strategy.

    Returns (hu1_eff, hu2_eff, strategy_used, n_pairs_calibrated).
    """
    hu1 = pairs["mean_hu_1"].to_numpy(dtype=float).copy()
    hu2 = pairs["mean_hu_2"].to_numpy(dtype=float).copy()
    has_tmed = "trachea_median_hu_1" in pairs.columns and "trachea_median_hu_2" in pairs.columns
    has_amed = "aorta_median_hu_1" in pairs.columns and "aorta_median_hu_2" in pairs.columns

    if mode == "none":
        return hu1, hu2, "none", 0

    def _air1(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        t1 = pairs["trachea_median_hu_1"].to_numpy(dtype=float)
        t2 = pairs["trachea_median_hu_2"].to_numpy(dtype=float)
        ok = mask & np.isfinite(t1) & np.isfinite(t2)
        h1, h2 = hu1.copy(), hu2.copy()
        h1[ok] = hu1[ok] - t1[ok] - 1000.0
        h2[ok] = hu2[ok] - t2[ok] - 1000.0
        return h1, h2, int(ok.sum())

    def _airblood2(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        t1 = pairs["trachea_median_hu_1"].to_numpy(dtype=float)
        t2 = pairs["trachea_median_hu_2"].to_numpy(dtype=float)
        a1 = pairs["aorta_median_hu_1"].to_numpy(dtype=float)
        a2 = pairs["aorta_median_hu_2"].to_numpy(dtype=float)
        span1, span2 = a1 - t1, a2 - t2
        ok = mask & np.isfinite(t1) & np.isfinite(t2) & np.isfinite(a1) & np.isfinite(a2) & (span1 >= 500.0) & (span2 >= 500.0)
        h1, h2 = hu1.copy(), hu2.copy()
        h1[ok] = -1000.0 + (hu1[ok] - t1[ok]) * 1040.0 / span1[ok]
        h2[ok] = -1000.0 + (hu2[ok] - t2[ok]) * 1040.0 / span2[ok]
        return h1, h2, int(ok.sum())

    all_mask = np.ones(len(pairs), dtype=bool)

    if mode == "auto":
        if not flagged_pair_mask.any():
            return hu1, hu2, "none (no drift flagged)", 0
        if has_tmed and has_amed:
            h1, h2, n = _airblood2(flagged_pair_mask)
            if n > 0:
                return h1, h2, "airblood2_conditional_auto", n
        if has_tmed:
            h1, h2, n = _air1(flagged_pair_mask)
            return h1, h2, "air1_conditional_auto", n
        return hu1, hu2, "none (missing trachea_median_hu)", 0

    if mode == "air1_conditional":
        if not has_tmed:
            raise ValueError("air1_conditional requires trachea_median_hu")
        h1, h2, n = _air1(flagged_pair_mask)
        return h1, h2, "air1_conditional", n

    if mode == "air1_universal":
        if not has_tmed:
            raise ValueError("air1_universal requires trachea_median_hu")
        h1, h2, n = _air1(all_mask)
        return h1, h2, "air1_universal", n

    if mode == "airblood2_conditional":
        if not (has_tmed and has_amed):
            raise ValueError("airblood2_conditional requires trachea_median_hu and aorta_median_hu")
        h1, h2, n = _airblood2(flagged_pair_mask)
        return h1, h2, "airblood2_conditional", n

    if mode == "airblood2_universal":
        if not (has_tmed and has_amed):
            raise ValueError("airblood2_universal requires trachea_median_hu and aorta_median_hu")
        h1, h2, n = _airblood2(all_mask)
        return h1, h2, "airblood2_universal", n

    raise ValueError(f"Unknown calibrate mode: {mode}")


def run_mass_diagnostic(
    df: pd.DataFrame,
    calibrate: str = "auto",
    delta_thresh_pp: float = 2.0,
    all_pairs: bool = False,
) -> dict[str, Any]:
    """Run the full longitudinal volume- vs. mass-normalized fibrosis diagnostic."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    warnings: list[str] = []
    present_opt = [c for c in OPTIONAL_COLS if c in df.columns]

    # Coerce numeric columns
    d = df.copy()
    for col in ["fibrosis_pct", "lung_vol_ml", "mean_hu", "trachea_median_hu", "trachea_p10_hu", "aorta_median_hu", "fvc_ml"]:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")

    # Unit sanity checks on input scans
    med_vol = float(np.nanmedian(d["lung_vol_ml"])) if len(d) else float("nan")
    med_hu = float(np.nanmedian(d["mean_hu"])) if len(d) else float("nan")
    med_fib = float(np.nanmedian(d["fibrosis_pct"])) if len(d) else float("nan")
    max_fib = float(np.nanmax(d["fibrosis_pct"])) if len(d) else float("nan")

    unit_checks = {
        "n_rows_input": int(len(d)),
        "n_patients_input": int(d["patient_id"].nunique()),
        "median_lung_vol_ml": med_vol,
        "median_mean_hu": med_hu,
        "median_fibrosis_pct": med_fib,
        "max_fibrosis_pct": max_fib,
    }
    if not (2500.0 <= med_vol <= 8500.0):
        warnings.append(f"UNIT_WARN: median lung_vol_ml={med_vol:.1f} outside physiological [2500, 8500] mL (check L vs mL vs mm^3).")
    if not (-930.0 <= med_hu <= -600.0):
        warnings.append(f"UNIT_WARN: median mean_hu={med_hu:.1f} outside expected lung [-930, -600] HU.")
    if 0.0 < max_fib <= 1.0:
        warnings.append(f"UNIT_WARN: max fibrosis_pct={max_fib:.3f} <= 1.0: verify units are percentage (0-100), not fraction (0-1).")
    if max_fib > 100.0 or float(np.nanmin(d["fibrosis_pct"])) < 0.0:
        warnings.append("UNIT_WARN: fibrosis_pct has values outside [0, 100].")

    # Build consecutive visit pairs
    pairs = _pair_visits(d, all_pairs=all_pairs)
    n_pairs_raw = len(pairs)
    if n_pairs_raw == 0:
        raise ValueError("No longitudinal patient pairs found (need >=2 visits per patient_id).")

    # Basic validity filter
    valid = (
        np.isfinite(pairs["fibrosis_pct_1"]) & np.isfinite(pairs["fibrosis_pct_2"])
        & np.isfinite(pairs["lung_vol_ml_1"]) & np.isfinite(pairs["lung_vol_ml_2"])
        & (pairs["lung_vol_ml_1"] > 0) & (pairs["lung_vol_ml_2"] > 0)
        & np.isfinite(pairs["mean_hu_1"]) & np.isfinite(pairs["mean_hu_2"])
    )
    pairs = pairs.loc[valid].reset_index(drop=True)
    n_dropped_invalid = n_pairs_raw - len(pairs)

    # Air-HU drift / Toshiba QC check
    has_mfr = "mfr_1" in pairs.columns and "mfr_2" in pairs.columns
    has_tmed = "trachea_median_hu_1" in pairs.columns and "trachea_median_hu_2" in pairs.columns
    has_tp10 = "trachea_p10_hu_1" in pairs.columns and "trachea_p10_hu_2" in pairs.columns

    raw_rho1 = (pairs["mean_hu_1"].to_numpy() + 1000.0) / 1000.0
    raw_rho2 = (pairs["mean_hu_2"].to_numpy() + 1000.0) / 1000.0
    raw_m1 = pairs["lung_vol_ml_1"].to_numpy() * raw_rho1
    raw_m2 = pairs["lung_vol_ml_2"].to_numpy() * raw_rho2
    raw_dmass_pct = np.where(raw_m1 > 0, 100.0 * (raw_m2 - raw_m1) / raw_m1, np.nan)

    tosh_mask = (_is_toshiba_or_canon(pairs["mfr_1"]) | _is_toshiba_or_canon(pairs["mfr_2"])) if has_mfr else np.zeros(len(pairs), dtype=bool)
    unclip_mask = np.zeros(len(pairs), dtype=bool)
    if has_tp10:
        tp1 = pairs["trachea_p10_hu_1"].to_numpy(dtype=float)
        tp2 = pairs["trachea_p10_hu_2"].to_numpy(dtype=float)
        unclip_mask = (np.isfinite(tp1) & (tp1 < -1025.0)) | (np.isfinite(tp2) & (tp2 < -1025.0))

    dtrach_rsd = float("nan")
    corr_dtrach_dmass = float("nan")
    drift_flag_mask = np.zeros(len(pairs), dtype=bool)
    if has_tmed:
        dt = pairs["trachea_median_hu_2"].to_numpy(dtype=float) - pairs["trachea_median_hu_1"].to_numpy(dtype=float)
        dtrach_rsd = robust_sd(dt)
        corr_dtrach_dmass = safe_corr(dt, raw_dmass_pct)["r"]
        # Flag pairs with large individual air shift (>12 HU) in addition to Toshiba/unclipped scanners
        drift_flag_mask = np.isfinite(dt) & (np.abs(dt) > 12.0)

    # Check if dataset-level severe air drift is present
    air_drift_detected = bool(
        (tosh_mask.any())
        or (unclip_mask.mean() > 0.05 if len(pairs) else False)
        or (np.isfinite(dtrach_rsd) and dtrach_rsd > 10.0)
        or (np.isfinite(corr_dtrach_dmass) and abs(corr_dtrach_dmass) > 0.4)
    )

    if tosh_mask.any():
        warnings.append(f"AIR_DRIFT_WARN: {int(tosh_mask.sum())}/{len(pairs)} pairs involve Toshiba/Canon scanners (known unclipped air-HU drift hazard).")
    if unclip_mask.any():
        warnings.append(f"AIR_DRIFT_WARN: {int(unclip_mask.sum())}/{len(pairs)} pairs have trachea_p10_hu < -1025 HU (unclipped HU scale).")
    if np.isfinite(dtrach_rsd) and dtrach_rsd > 10.0:
        warnings.append(f"AIR_DRIFT_WARN: Δtrachea_median_hu robust SD = {dtrach_rsd:.1f} HU (>10 HU threshold).")
    if np.isfinite(corr_dtrach_dmass) and abs(corr_dtrach_dmass) > 0.4:
        warnings.append(f"AIR_DRIFT_WARN: corr(Δtrachea_median_hu, Δmass%) = {corr_dtrach_dmass:+.3f} (|r|>0.4 indicates air-HU drift confounding mass).")

    # Which pairs get calibrated under conditional modes?
    # If dataset-level drift (high dTrach rSD / high corr) is global and no mfr column isolates it, calibrate all pairs;
    # otherwise calibrate only Toshiba/Canon and unclipped pairs. This keeps wall-bias noise out of clean G/S/P pairs.
    global_drift_no_mfr = (not tosh_mask.any()) and (not unclip_mask.any()) and (
        (np.isfinite(dtrach_rsd) and dtrach_rsd > 10.0)
        or (np.isfinite(corr_dtrach_dmass) and abs(corr_dtrach_dmass) > 0.4)
    )
    flagged_for_cal = np.ones(len(pairs), dtype=bool) if global_drift_no_mfr else (tosh_mask | unclip_mask)

    hu1_eff, hu2_eff, cal_used, n_cal_pairs = _apply_hu_calibration(pairs, calibrate, flagged_for_cal)

    # Check if air drift remains unresolved
    rho1 = (hu1_eff + 1000.0) / 1000.0
    rho2 = (hu2_eff + 1000.0) / 1000.0
    pos_mass = np.isfinite(rho1) & np.isfinite(rho2) & (rho1 > 0) & (rho2 > 0)
    n_dropped_nonpos_mass = int((~pos_mass).sum())
    pairs = pairs.loc[pos_mass].reset_index(drop=True)
    rho1, rho2 = rho1[pos_mass], rho2[pos_mass]
    hu1_eff, hu2_eff = hu1_eff[pos_mass], hu2_eff[pos_mass]
    tosh_mask = tosh_mask[pos_mass]

    v1 = pairs["lung_vol_ml_1"].to_numpy(dtype=float)
    v2 = pairs["lung_vol_ml_2"].to_numpy(dtype=float)
    f1 = pairs["fibrosis_pct_1"].to_numpy(dtype=float)
    f2 = pairs["fibrosis_pct_2"].to_numpy(dtype=float)

    mass1_g = v1 * rho1
    mass2_g = v2 * rho2
    mass1_raw_g = v1 * ((pairs["mean_hu_1"].to_numpy() + 1000.0) / 1000.0)
    mass2_raw_g = v2 * ((pairs["mean_hu_2"].to_numpy() + 1000.0) / 1000.0)

    # Post-cal residual air-drift check
    dmass_raw_pct = 100.0 * (mass2_raw_g - mass1_raw_g) / mass1_raw_g
    dmass_eff_pct = 100.0 * (mass2_g - mass1_g) / mass1_g
    unresolved_drift = False
    if air_drift_detected and n_cal_pairs == 0:
        unresolved_drift = True
    elif air_drift_detected and tosh_mask.any() and not has_tmed:
        unresolved_drift = True

    if n_cal_pairs > 0:
        warnings.append(
            f"NOTE: Applied {cal_used} to {n_cal_pairs}/{len(pairs)} pairs (fixes denominator mass_g; voxel-level re-thresholding requires raw CT if numerator uses HU cutoffs)."
        )

    # Per-gram / reference-volume recomputation
    rho_ref = float(np.median(rho1))
    vfib1 = (f1 / 100.0) * v1
    vfib2 = (f2 / 100.0) * v2
    f1_pg = (vfib1 / mass1_g) * rho_ref * 100.0
    f2_pg = (vfib2 / mass2_g) * rho_ref * 100.0

    # Also compute raw (uncalibrated) per-gram for before/after transparency when calibration ran
    rho_ref_raw = float(np.median(mass1_raw_g / v1))
    f1_pg_raw = (vfib1 / mass1_raw_g) * rho_ref_raw * 100.0
    f2_pg_raw = (vfib2 / mass2_raw_g) * rho_ref_raw * 100.0

    dlog_v = np.log(v2 / v1)
    dvol_pct = 100.0 * (v2 - v1) / v1
    dlog_rho = np.log(rho2 / rho1)
    df_vol = f2 - f1
    df_pg = f2_pg - f1_pg
    df_pg_raw = f2_pg_raw - f1_pg_raw

    # Diagnostic regressions: ΔFibrosis (pp) ~ Δlog(LungVol)
    mean_f0 = float(np.mean(f1))
    expected_pure_breath_slope = -mean_f0
    reg_before = ols_with_stats(dlog_v, df_vol)
    reg_after = ols_with_stats(dlog_v, df_pg)
    reg_density = ols_with_stats(dlog_v, dlog_rho)

    norm_slope = float(reg_before["slope"] / expected_pure_breath_slope) if abs(expected_pure_breath_slope) > 1e-6 and np.isfinite(reg_before["slope"]) else float("nan")
    # Also test normalized slope directly using individual baseline: ΔFibrosis ~ (-F1 * Δlog V)
    x_pred = -f1 * dlog_v
    reg_pred = ols_with_stats(x_pred, df_vol)

    # Repeatability summaries
    sum_before = _summarize_deltas(df_vol, delta_thresh_pp)
    sum_after = _summarize_deltas(df_pg, delta_thresh_pp)
    sum_after_raw_mass = _summarize_deltas(df_pg_raw, delta_thresh_pp)

    # Large volume swing subset (|ΔV| > 10%)
    big = np.abs(dvol_pct) > 10.0
    large_swing = {
        "n": int(big.sum()),
        "before_vol_pct": _summarize_deltas(df_vol[big], delta_thresh_pp) if big.sum() else None,
        "after_per_g_pct": _summarize_deltas(df_pg[big], delta_thresh_pp) if big.sum() else None,
    }

    # Optional FVC coupling check
    fvc_coupling: dict[str, Any] = {"available": False}
    if "fvc_ml_1" in pairs.columns and "fvc_ml_2" in pairs.columns:
        fvc1 = pairs["fvc_ml_1"].to_numpy(dtype=float)
        fvc2 = pairs["fvc_ml_2"].to_numpy(dtype=float)
        dfvc = fvc2 - fvc1
        dfvc_pct = np.where(fvc1 > 0, 100.0 * dfvc / fvc1, np.nan)
        c_bef = safe_corr(df_vol, dfvc)
        c_aft = safe_corr(df_pg, dfvc)
        c_bef_p = safe_corr(df_vol, dfvc_pct)
        c_aft_p = safe_corr(df_pg, dfvc_pct)
        if c_bef["n"] >= 4:
            fvc_coupling = {
                "available": True,
                "n": c_bef["n"],
                "corr_dfib_dfvc_before": c_bef["r"],
                "p_dfib_dfvc_before": c_bef["p_value"],
                "corr_dfib_dfvc_after": c_aft["r"],
                "p_dfib_dfvc_after": c_aft["p_value"],
                "delta_abs_r": float(abs(c_aft["r"]) - abs(c_bef["r"])) if np.isfinite(c_bef["r"]) and np.isfinite(c_aft["r"]) else float("nan"),
                "corr_dfib_dfvc_pct_before": c_bef_p["r"],
                "corr_dfib_dfvc_pct_after": c_aft_p["r"],
            }

    # Optional arm-level variance / sample-size implication
    arm_analysis: dict[str, Any] = {"available": False}
    if "arm_1" in pairs.columns:
        arms = pairs["arm_1"].fillna("").astype(str)
        arm_vals = [a for a in sorted(arms.unique()) if a != ""]
        if len(arm_vals) >= 2:
            per_arm = {}
            ss_bef, ss_aft, df_tot = 0.0, 0.0, 0
            for a in arm_vals:
                am = (arms == a).to_numpy()
                xb, xa = df_vol[am], df_pg[am]
                na = int(len(xb))
                per_arm[a] = {
                    "n": na,
                    "mean_before_pp": float(np.mean(xb)),
                    "sd_before_pp": float(np.std(xb, ddof=1)) if na > 1 else float("nan"),
                    "mean_after_pp": float(np.mean(xa)),
                    "sd_after_pp": float(np.std(xa, ddof=1)) if na > 1 else float("nan"),
                }
                if na > 1:
                    ss_bef += float(np.sum((xb - np.mean(xb)) ** 2))
                    ss_aft += float(np.sum((xa - np.mean(xa)) ** 2))
                    df_tot += na - 1
            if df_tot > 0 and ss_bef > 0:
                var_bef = ss_bef / df_tot
                var_aft = ss_aft / df_tot
                n_ratio = var_aft / var_bef
                arm_analysis = {
                    "available": True,
                    "per_arm": per_arm,
                    "pooled_sd_before_pp": float(math.sqrt(var_bef)),
                    "pooled_sd_after_pp": float(math.sqrt(var_aft)),
                    "variance_ratio_after_over_before": float(n_ratio),
                    "implied_sample_size_ratio": float(n_ratio),
                    "implied_sample_size_savings_pct": float(100.0 * (1.0 - n_ratio)),
                }

    # Diagnostic status classification
    rsd_bef = sum_before["robust_sd_pp"]
    rsd_aft = sum_after["robust_sd_pp"]
    sd_bef = sum_before["sd_pp"]
    sd_aft = sum_after["sd_pp"]
    rsd_reduction_pct = float(100.0 * (rsd_bef - rsd_aft) / rsd_bef) if rsd_bef > 0 else 0.0
    sd_reduction_pct = float(100.0 * (sd_bef - sd_aft) / sd_bef) if sd_bef > 0 else 0.0

    # Status logic
    if unresolved_drift:
        status = "CALIBRATE_HU_FIRST"
        status_reason = (
            "Severe air-HU drift / Toshiba-Canon scanner flag detected without applied HU calibration. "
            "Per-gram mass denominator is unreliable until HU is anchored (use trachea_median_hu + aorta_median_hu or exclude drifting series)."
        )
    elif len(pairs) < 10:
        status = "INCONCLUSIVE"
        status_reason = f"Only {len(pairs)} valid pairs available (<10 minimum for a reliable classification)."
    else:
        # Compare regression slope to -F0 via reg_pred (ΔFibrosis ~ -F0_i * Δlog V)
        ns = reg_pred["slope"]
        ns_lo = reg_pred["ci95_lo"]
        ns_hi = reg_pred["ci95_hi"]
        ns_p = reg_pred["p_value"]
        # Use best variance reduction indicator (robust SD or SD)
        improves_var = (rsd_reduction_pct >= 10.0) or (sd_reduction_pct >= 10.0)
        if np.isfinite(ns) and ns >= 0.50 and ns_p < 0.05 and improves_var:
            status = "USE_MASS_NORMALIZATION"
            status_reason = (
                f"Strong breath-volume artifact confirmed: ΔFibrosis vs (-F0·Δlog V) slope = {ns:.2f} (95% CI [{ns_lo:.2f}, {ns_hi:.2f}], p={ns_p:.2e}; 1.0 = pure denominator artifact), "
                f"and mass normalization cuts robust SD by {rsd_reduction_pct:.1f}% ({rsd_bef:.2f} → {rsd_aft:.2f} pp) and SD by {sd_reduction_pct:.1f}%."
            )
        elif np.isfinite(ns) and ns < 0.25 and (not improves_var):
            status = "NO_VOLUME_ARTIFACT"
            status_reason = (
                f"No meaningful volume-denominator artifact: ΔFibrosis vs (-F0·Δlog V) slope = {ns:.2f} (95% CI [{ns_lo:.2f}, {ns_hi:.2f}], p={ns_p:.2e}), "
                f"and mass normalization does not meaningfully reduce ΔFibrosis spread (rSD {rsd_bef:.2f} → {rsd_aft:.2f} pp, {rsd_reduction_pct:+.1f}%)."
            )
        elif np.isfinite(ns) and ns_hi < 0.50 and rsd_reduction_pct < 5.0:
            status = "NO_VOLUME_ARTIFACT"
            status_reason = (
                f"Upper CI of volume-artifact slope ({ns_hi:.2f}) falls below 0.50 and robust SD reduction is only {rsd_reduction_pct:+.1f}%."
            )
        else:
            status = "INCONCLUSIVE"
            status_reason = (
                f"Borderline/mixed evidence: slope = {ns:.2f} (95% CI [{ns_lo:.2f}, {ns_hi:.2f}]), robust SD change = {rsd_reduction_pct:+.1f}% ({rsd_bef:.2f} → {rsd_aft:.2f} pp). "
                "Inspect large-swing subset (|ΔV|>10%) and numerator behavior on raw CT voxels."
            )

    return {
        "status": status,
        "status_reason": status_reason,
        "warnings": warnings,
        "optional_cols_present": present_opt,
        "unit_checks": unit_checks,
        "qc": {
            "n_pairs_raw": int(n_pairs_raw),
            "n_dropped_invalid": int(n_dropped_invalid),
            "n_dropped_nonpos_mass": int(n_dropped_nonpos_mass),
            "n_pairs_analyzed": int(len(pairs)),
            "n_toshiba_or_canon_pairs": int(tosh_mask.sum()),
            "n_unclipped_p10_pairs": int(unclip_mask.sum()) if has_tp10 else 0,
            "dtrachea_median_rsd_hu": dtrach_rsd,
            "corr_dtrachea_dmass_raw_pct": corr_dtrach_dmass,
            "air_drift_detected": air_drift_detected,
            "calibration_requested": calibrate,
            "calibration_used": cal_used,
            "n_pairs_calibrated": int(n_cal_pairs),
            "rho_ref_g_ml": rho_ref,
        },
        "volume_mass_diagnostics": {
            "dvol_rsd_pct": robust_sd(dvol_pct),
            "dmass_raw_rsd_pct": robust_sd(dmass_raw_pct),
            "dmass_eff_rsd_pct": robust_sd(dmass_eff_pct),
            "dlog_rho_dlog_v": reg_density,
        },
        "regression": {
            "mean_baseline_fibrosis_pct": mean_f0,
            "expected_pure_breath_slope_pp": expected_pure_breath_slope,
            "dfib_vs_dlogv_before": reg_before,
            "dfib_vs_dlogv_after": reg_after,
            "normalized_slope_ratio_mean_f0": norm_slope,
            "normalized_slope_exact_individual_f0": reg_pred,
        },
        "deltas_before_vol_pct": sum_before,
        "deltas_after_per_g_pct": sum_after,
        "deltas_after_uncal_per_g_pct": sum_after_raw_mass,
        "rsd_reduction_pct": rsd_reduction_pct,
        "sd_reduction_pct": sd_reduction_pct,
        "large_volume_swing_gt10pct": large_swing,
        "fvc_coupling": fvc_coupling,
        "arm_analysis": arm_analysis,
    }


def format_report(res: dict[str, Any]) -> str:
    qc = res["qc"]
    vm = res["volume_mass_diagnostics"]
    rg = res["regression"]
    b = res["deltas_before_vol_pct"]
    a = res["deltas_after_per_g_pct"]
    lines = [
        "=" * 72,
        f"LUNG MASS DIAGNOSTIC STATUS: {res['status']}",
        "=" * 72,
        res["status_reason"],
        "",
        f"Pairs analyzed: {qc['n_pairs_analyzed']} (dropped invalid={qc['n_dropped_invalid']}, nonpos mass={qc['n_dropped_nonpos_mass']})",
        f"Calibration: requested={qc['calibration_requested']}, used={qc['calibration_used']} ({qc['n_pairs_calibrated']} pairs)",
        f"Volume rSD: {vm['dvol_rsd_pct']:.2f}% | Mass rSD raw: {vm['dmass_raw_rsd_pct']:.2f}% | eff: {vm['dmass_eff_rsd_pct']:.2f}% | dlog(rho)/dlog(V)={vm['dlog_rho_dlog_v']['slope']:+.3f}",
        "",
        "Diagnostic Regression ΔFibrosis (pp) ~ Δlog(LungVol):",
        f"  Expected slope (pure breath, -mean F0): {rg['expected_pure_breath_slope_pp']:+.2f} pp",
        f"  Observed before (vol %):  {rg['dfib_vs_dlogv_before']['slope']:+.2f} pp (95% CI [{rg['dfib_vs_dlogv_before']['ci95_lo']:+.2f}, {rg['dfib_vs_dlogv_before']['ci95_hi']:+.2f}], p={rg['dfib_vs_dlogv_before']['p_value']:.2e})",
        f"  Observed after (per-g %): {rg['dfib_vs_dlogv_after']['slope']:+.2f} pp (95% CI [{rg['dfib_vs_dlogv_after']['ci95_lo']:+.2f}, {rg['dfib_vs_dlogv_after']['ci95_hi']:+.2f}])",
        f"  Normalized slope ΔFibrosis ~ (-F0·Δlog V): {rg['normalized_slope_exact_individual_f0']['slope']:+.3f} (1.0 = pure denominator artifact, 0.0 = none)",
        "",
        "Repeatability / Response Rates (Before vs After):",
        f"  SD (pp):        {b['sd_pp']:.2f} -> {a['sd_pp']:.2f} ({res['sd_reduction_pct']:+.1f}%)",
        f"  Robust SD (pp): {b['robust_sd_pp']:.2f} -> {a['robust_sd_pp']:.2f} ({res['rsd_reduction_pct']:+.1f}%)",
        f"  Median |Δ| pp:  {b['median_abs_pp']:.2f} -> {a['median_abs_pp']:.2f}",
        f"  Improvers:      {b['pct_improve_ge_thresh']:.1f}% -> {a['pct_improve_ge_thresh']:.1f}%",
        f"  Progressors:    {b['pct_progress_ge_thresh']:.1f}% -> {a['pct_progress_ge_thresh']:.1f}%",
        f"  Any ≥ thresh:   {b['pct_move_ge_thresh']:.1f}% -> {a['pct_move_ge_thresh']:.1f}%",
    ]
    if res["fvc_coupling"]["available"]:
        fc = res["fvc_coupling"]
        lines += [
            "",
            f"FVC Coupling (n={fc['n']}): corr(ΔFibrosis, ΔFVC) = {fc['corr_dfib_dfvc_before']:+.3f} -> {fc['corr_dfib_dfvc_after']:+.3f} (Δ|r|={fc['delta_abs_r']:+.3f})",
        ]
    if res["arm_analysis"]["available"]:
        aa = res["arm_analysis"]
        lines += [
            "",
            f"Arm-level Pooled SD: {aa['pooled_sd_before_pp']:.2f} -> {aa['pooled_sd_after_pp']:.2f} pp | Implied N ratio: {aa['implied_sample_size_ratio']:.3f} ({aa['implied_sample_size_savings_pct']:+.1f}% sample-size savings)",
        ]
    if res["warnings"]:
        lines += ["", "Warnings / Notes:"] + [f"  - {w}" for w in res["warnings"]]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Longitudinal Lung Volume- vs. Mass-Normalized Fibrosis Diagnostic")
    ap.add_argument("--input", required=True, help="Path to CSV with patient_id, visit_date, fibrosis_pct, lung_vol_ml, mean_hu, ...")
    ap.add_argument("--output-json", default=None, help="Optional path to save JSON report")
    ap.add_argument(
        "--calibrate",
        default="auto",
        choices=["auto", "none", "air1_conditional", "air1_universal", "airblood2_conditional", "airblood2_universal"],
        help="Internal HU calibration mode (default: auto)",
    )
    ap.add_argument("--delta-thresh-pp", type=float, default=2.0, help="Threshold in percentage points for improver/progressor flags")
    ap.add_argument("--all-pairs", action="store_true", help="Include all intra-patient visit pairs (default: consecutive only)")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    res = run_mass_diagnostic(df, calibrate=args.calibrate, delta_thresh_pp=args.delta_thresh_pp, all_pairs=args.all_pairs)
    print(format_report(res))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(res, indent=2))
        print(f"\nSaved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
