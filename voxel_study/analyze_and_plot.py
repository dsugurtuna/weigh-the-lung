"""Combine Cohorts A-D real-voxel CSVs, compute all stability & decomposition metrics,
save zero-PHI `voxel_metrics_all.csv`, `voxel_summary.json`, and 4-panel `voxel_validation_figure.png`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / ".mplconfig"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
NLST_CSV = DATA_DIR / "voxel_metrics_nlst.csv"
RIDER_CSV = DATA_DIR / "voxel_metrics_rider.csv"
ALL_CSV = DATA_DIR / "voxel_metrics_all.csv"
HU_JSON = DATA_DIR / "hu_calibration_results.json"
OUT_JSON = BASE / "voxel_summary.json"
OUT_FIG = BASE / "voxel_validation_figure.png"

BANDS = ["haa", "dense", "broad"]
BAND_LABELS = {
    "haa": "HAA (−600 to −250 HU)",
    "dense": "Dense Reticular (−500 to −100 HU)",
    "broad": "Broad ILD (−700 to −250 HU)",
}


def robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def build_pair_table(df_scans: pd.DataFrame) -> pd.DataFrame:
    v1 = df_scans[df_scans["visit"] == 1].copy()
    v2 = df_scans[df_scans["visit"] == 2].copy()
    m = v1.merge(v2, on=["cohort", "cohort_subtag", "pair_id", "patient_id"], suffixes=("_1", "_2"), how="inner")
    return m.sort_values(["cohort", "pair_id"]).reset_index(drop=True)


def summarize_delta(d: np.ndarray, thresh_pp: float = 2.0) -> dict[str, float]:
    x = np.asarray(d, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0, "rsd": float("nan"), "sd": float("nan"), "median_abs": float("nan"), "mean_abs": float("nan"), "pct_ge_2pp": float("nan")}
    return {
        "n": int(len(x)),
        "rsd": robust_sd(x),
        "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "median_abs": float(np.median(np.abs(x))),
        "mean_abs": float(np.mean(np.abs(x))),
        "pct_ge_2pp": float(100.0 * np.mean(np.abs(x) >= thresh_pp)),
    }


def analyze_cohort_bands(mp: pd.DataFrame, hu_prefix: str, band: str) -> dict:
    """Compare 4 definitions for a band on paired real voxels, rescaled to cohort median ref density."""
    vl1 = mp[f"{hu_prefix}_vol_ml_1"].to_numpy(dtype=float)
    vl2 = mp[f"{hu_prefix}_vol_ml_2"].to_numpy(dtype=float)
    ml1 = mp[f"{hu_prefix}_mass_g_1"].to_numpy(dtype=float)
    ml2 = mp[f"{hu_prefix}_mass_g_2"].to_numpy(dtype=float)
    vb1 = mp[f"{hu_prefix}_{band}_vol_ml_1"].to_numpy(dtype=float)
    vb2 = mp[f"{hu_prefix}_{band}_vol_ml_2"].to_numpy(dtype=float)
    mb1 = mp[f"{hu_prefix}_{band}_mass_g_1"].to_numpy(dtype=float)
    mb2 = mp[f"{hu_prefix}_{band}_mass_g_2"].to_numpy(dtype=float)

    ok = np.isfinite(vl1) & np.isfinite(vl2) & np.isfinite(ml1) & np.isfinite(ml2) & (ml1 > 0) & (ml2 > 0) & (vl1 > 0) & (vl2 > 0)
    vl1, vl2, ml1, ml2, vb1, vb2, mb1, mb2 = [a[ok] for a in (vl1, vl2, ml1, ml2, vb1, vb2, mb1, mb2)]
    if len(vl1) == 0:
        return {"n": 0}

    rho_ref = float(np.median(ml1 / vl1))
    # 4 definitions (3 in comparable %-units + absolute mL)
    def_pct_vol_1 = 100.0 * vb1 / vl1
    def_pct_vol_2 = 100.0 * vb2 / vl2
    def_vol_ml_1 = vb1
    def_vol_ml_2 = vb2
    def_vol_pg_1 = 100.0 * (vb1 / ml1) * rho_ref
    def_vol_pg_2 = 100.0 * (vb2 / ml2) * rho_ref
    def_mass_pg_1 = 100.0 * mb1 / ml1
    def_mass_pg_2 = 100.0 * mb2 / ml2

    # Relative % changes too, for a scale-invariant comparison with mL
    def _rel_stats(a1: np.ndarray, a2: np.ndarray) -> dict:
        pos = (a1 > 0) & (a2 > 0)
        rel = 100.0 * (a2[pos] - a1[pos]) / a1[pos]
        dlog = 100.0 * np.log(a2[pos] / a1[pos])
        return {
            "n_pos": int(pos.sum()),
            "rel_rsd_pct": robust_sd(rel),
            "rel_median_abs_pct": float(np.median(np.abs(rel))) if pos.sum() else float("nan"),
            "log_rsd_pct": robust_sd(dlog),
            "median_baseline": float(np.median(a1)),
        }

    # Total lung vol & mass stability for context
    dvol_pct = 100.0 * (vl2 - vl1) / vl1
    dmass_pct = 100.0 * (ml2 - ml1) / ml1

    out = {
        "n": int(len(vl1)),
        "rho_ref_g_ml": rho_ref,
        "lung_vol_rsd_pct": robust_sd(dvol_pct),
        "lung_mass_rsd_pct": robust_sd(dmass_pct),
        "pct_of_vol": {**summarize_delta(def_pct_vol_2 - def_pct_vol_1, 2.0), **_rel_stats(def_pct_vol_1, def_pct_vol_2)},
        "abs_vol_ml": {**summarize_delta(def_vol_ml_2 - def_vol_ml_1, 2.0), **_rel_stats(def_vol_ml_1, def_vol_ml_2)},
        "vol_per_g_rescaled_pct": {**summarize_delta(def_vol_pg_2 - def_vol_pg_1, 2.0), **_rel_stats(def_vol_pg_1, def_vol_pg_2)},
        "mass_per_g_pct": {**summarize_delta(def_mass_pg_2 - def_mass_pg_1, 2.0), **_rel_stats(def_mass_pg_1, def_mass_pg_2)},
    }

    # Numerator vs Denominator Decomposition (log-space exact covariance + linear Shapley + elasticities)
    pos_b = (vb1 > 0) & (vb2 > 0) & (mb1 > 0) & (mb2 > 0)
    if pos_b.sum() >= 5:
        dlog_vl = np.log(vl2[pos_b] / vl1[pos_b])
        dlog_vb = np.log(vb2[pos_b] / vb1[pos_b])
        dlog_mb = np.log(mb2[pos_b] / mb1[pos_b])
        dlog_ml = np.log(ml2[pos_b] / ml1[pos_b])
        dlog_p = dlog_vb - dlog_vl  # exact identity

        var_p = float(np.var(dlog_p, ddof=1))
        cov_num = float(np.cov(dlog_vb, dlog_p, ddof=1)[0, 1])
        cov_den = float(np.cov(-dlog_vl, dlog_p, ddof=1)[0, 1])
        share_num = cov_num / var_p if var_p > 0 else float("nan")
        share_den = cov_den / var_p if var_p > 0 else float("nan")

        # Exact Shapley on linear Δp (percentage points)
        p1, p2 = 100.0 * vb1[pos_b] / vl1[pos_b], 100.0 * vb2[pos_b] / vl2[pos_b]
        p_21 = 100.0 * vb2[pos_b] / vl1[pos_b]
        p_12 = 100.0 * vb1[pos_b] / vl2[pos_b]
        sh_num = 0.5 * ((p_21 - p1) + (p2 - p_12))
        sh_den = 0.5 * ((p_12 - p1) + (p2 - p_21))
        dp = p2 - p1
        # Average |contribution| share
        mean_abs_num = float(np.mean(np.abs(sh_num)))
        mean_abs_den = float(np.mean(np.abs(sh_den)))

        # Oriented toward expiration (lung shrinking: s = -1 if dlog_vl > 0 else +1)
        sgn = np.where(dlog_vl < 0, 1.0, -1.0)
        med_exp_dvl_pct = float(np.median(100.0 * (np.exp(sgn * dlog_vl) - 1.0)))
        med_exp_dvb_pct = float(np.median(100.0 * (np.exp(sgn * dlog_vb) - 1.0)))
        med_exp_dmb_pct = float(np.median(100.0 * (np.exp(sgn * dlog_mb) - 1.0)))
        med_exp_dp_pct = float(np.median(100.0 * (np.exp(sgn * dlog_p) - 1.0)))

        # Elasticity regressions & correlations
        r_vb_vl, p_vb_vl = stats.pearsonr(dlog_vl, dlog_vb)
        r_mb_vl, p_mb_vl = stats.pearsonr(dlog_vl, dlog_mb)
        r_p_vl, p_p_vl = stats.pearsonr(dlog_vl, dlog_p)
        r_vpg_vl, p_vpg_vl = stats.pearsonr(dlog_vl, dlog_vb - dlog_ml)
        r_mpg_vl, p_mpg_vl = stats.pearsonr(dlog_vl, dlog_mb - dlog_ml)
        sl_vb = float(stats.linregress(dlog_vl, dlog_vb).slope)
        sl_mb = float(stats.linregress(dlog_vl, dlog_mb).slope)
        sl_p = float(stats.linregress(dlog_vl, dlog_p).slope)
        sl_vpg = float(stats.linregress(dlog_vl, dlog_vb - dlog_ml).slope)
        sl_mpg = float(stats.linregress(dlog_vl, dlog_mb - dlog_ml).slope)

        out["decomposition"] = {
            "n": int(pos_b.sum()),
            "var_dlog_p": var_p,
            "var_dlog_vb": float(np.var(dlog_vb, ddof=1)),
            "var_dlog_vl": float(np.var(dlog_vl, ddof=1)),
            "cov_share_numerator_pct": float(100.0 * share_num),
            "cov_share_denominator_pct": float(100.0 * share_den),
            "shapley_mean_abs_num_pp": mean_abs_num,
            "shapley_mean_abs_den_pp": mean_abs_den,
            "shapley_ratio_den_pct": float(100.0 * mean_abs_den / (mean_abs_num + mean_abs_den)) if (mean_abs_num + mean_abs_den) > 0 else float("nan"),
            "slope_dlog_vb_vs_dlog_vl": sl_vb,
            "slope_dlog_mb_vs_dlog_vl": sl_mb,
            "slope_dlog_p_vs_dlog_vl": sl_p,
            "slope_dlog_volpg_vs_dlog_vl": sl_vpg,
            "slope_dlog_masspg_vs_dlog_vl": sl_mpg,
            "corr_dlog_vl_dlog_vb": float(r_vb_vl),
            "p_dlog_vl_dlog_vb": float(p_vb_vl),
            "corr_dlog_vl_dlog_mb": float(r_mb_vl),
            "p_dlog_vl_dlog_mb": float(p_mb_vl),
            "corr_dlog_vl_dlog_p": float(r_p_vl),
            "corr_dlog_vl_dlog_volpg": float(r_vpg_vl),
            "corr_dlog_vl_dlog_masspg": float(r_mpg_vl),
            "expiration_oriented_median_pct": {
                "lung_vol_pct": med_exp_dvl_pct,
                "band_vol_pct": med_exp_dvb_pct,
                "band_mass_pct": med_exp_dmb_pct,
                "band_pct_of_vol_rel_pct": med_exp_dp_pct,
            },
            # Raw arrays are not stored in the JSON. The figure reads the CSV directly.
        }
    return out


def make_figure(hu_res: dict, pair_df: pd.DataFrame, summary: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8), dpi=180)
    fig.subplots_adjust(hspace=0.36, wspace=0.28, top=0.90, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle(
        "Weigh the Lung: Real-Voxel Validation, Two-Point HU Calibration & Numerator/Denominator Decomposition",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )

    c_raw = "#4C72B0"
    c_air1 = "#DD8452"
    c_2pt = "#55A868"
    c_cond2 = "#8172B3"
    c_vol = "#C44E52"
    c_teal = "#2A9D8F"
    c_slate = "#264653"

    # ---------------- Panel (a): Full 39,330-pair HU Calibration Comparison ----------------
    ax = axes[0, 0]
    strata_keys = ["gsp_same_scanner", "toshiba_same_scanner", "changed_model_same_kernel", "breath_one_only"]
    strata_lbls = ["G/S/P Same\n(n=26,962)", "Toshiba Same\n(n=2,431)", "Changed Model\n(n=9,937)", "Submax Breath\n(n=251)"]
    x = np.arange(len(strata_keys))
    w = 0.20

    raw_vals = [hu_res["methods"]["raw"]["strata"][k]["mass_rsd_pct"] for k in strata_keys]
    a1_vals = [hu_res["methods"]["air1_tmed_univ"]["strata"][k]["mass_rsd_pct"] for k in strata_keys]
    p2_vals = [hu_res["methods"]["airblood2_tmed_univ"]["strata"][k]["mass_rsd_pct"] for k in strata_keys]
    c2_vals = [hu_res["methods"]["airblood2_tmed_cond_tosh"]["strata"][k]["mass_rsd_pct"] for k in strata_keys]

    b1 = ax.bar(x - 1.5 * w, raw_vals, w, color=c_raw, label="Raw mass")
    b2 = ax.bar(x - 0.5 * w, a1_vals, w, color=c_air1, label="1-pt Air (Trach.Med, univ)")
    b3 = ax.bar(x + 0.5 * w, p2_vals, w, color=c_2pt, label="2-pt Air+Aorta (Med, univ)")
    b4 = ax.bar(x + 1.5 * w, c2_vals, w, color=c_cond2, label="2-pt Conditional (Toshiba)")

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels(strata_lbls, fontsize=8.5)
    ax.set_ylabel("Annual Mass Change Robust SD (%)")
    ax.set_ylim(0, 19.8)
    ax.set_title("(a) Full NLST Scale (39,330 pairs): HU Calibration")
    ax.legend(fontsize=7.3, frameon=True, loc="upper right", ncol=1)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # ---------------- Panel (b): Real 3D CT Voxel HAA Stability (4 defs) ----------------
    ax = axes[0, 1]
    coh_order = [
        ("A_fib61_both", "Cohort A\nfib61 (n={})"),
        ("B_breath_submax", "Cohort B\nSubmax (n={})"),
        ("D_rider_same_day", "Cohort D\nRIDER (n={})"),
    ]
    defs = [
        ("pct_of_vol", "% of lung vol", c_vol),
        ("abs_vol_ml", "Abs vol (mL)", c_air1),
        ("vol_per_g_rescaled_pct", "Vol / g lung", c_teal),
        ("mass_per_g_pct", "HAA mass / g", c_slate),
    ]
    xc = np.arange(len(coh_order))
    wb = 0.19
    x_lbls = []
    for ci, (ck, tmpl) in enumerate(coh_order):
        d = summary["cohorts_raw"].get(ck, {}).get("haa", {})
        x_lbls.append(tmpl.format(d.get("n", 0)))
    for di, (dk, dlbl, col) in enumerate(defs):
        vals = [summary["cohorts_raw"].get(ck, {}).get("haa", {}).get(dk, {}).get("rel_rsd_pct", np.nan) for ck, _ in coh_order]
        bars = ax.bar(xc + (di - 1.5) * wb, vals, wb, color=col, label=dlbl)
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(xc)
    ax.set_xticklabels(x_lbls, fontsize=8.5)
    ax.set_ylabel("Relative Repeat Change Robust SD (%)")
    ymax = max(25.0, ax.get_ylim()[1] * 1.18)
    ax.set_ylim(0, ymax)
    ax.set_title("(b) Real 3D CT Voxels: HAA (−600..−250 HU) Stability")
    ax.legend(fontsize=7.6, frameon=True, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # ---------------- Panel (c): Numerator vs Denominator Decomposition ----------------
    ax = axes[1, 0]
    # Use Cohort A |dV|>10% + Cohort B submax + RIDER (real breath/repeat swings)
    sub_a = pair_df[(pair_df["cohort"] == "A_fib61_both") & (pair_df["cohort_subtag"] == "abs_dV_gt_10")]
    sub_b = pair_df[pair_df["cohort"] == "B_breath_submax"]
    sub_d = pair_df[pair_df["cohort"] == "D_rider_same_day"]

    for sub, lbl, col, mk in [
        (sub_a, "Cohort A fib61 (|ΔV|>10%)", c_raw, "o"),
        (sub_b, "Cohort B submax breath", c_vol, "s"),
        (sub_d, "Cohort D RIDER same-day", c_teal, "^"),
    ]:
        ok = (sub["raw_haa_vol_ml_1"] > 0) & (sub["raw_haa_vol_ml_2"] > 0)
        dlv = 100.0 * np.log(sub.loc[ok, "raw_vol_ml_2"] / sub.loc[ok, "raw_vol_ml_1"])
        dvb = 100.0 * np.log(sub.loc[ok, "raw_haa_vol_ml_2"] / sub.loc[ok, "raw_haa_vol_ml_1"])
        ax.scatter(dlv, dvb, s=36, alpha=0.80, color=col, marker=mk, edgecolors="white", linewidths=0.4, label=lbl)

    # Pooled regression line on A(|dV|>10%) + B
    ab = pd.concat([sub_a, sub_b], ignore_index=True)
    ok_ab = (ab["raw_haa_vol_ml_1"] > 0) & (ab["raw_haa_vol_ml_2"] > 0)
    xv = 100.0 * np.log(ab.loc[ok_ab, "raw_vol_ml_2"] / ab.loc[ok_ab, "raw_vol_ml_1"])
    yv = 100.0 * np.log(ab.loc[ok_ab, "raw_haa_vol_ml_2"] / ab.loc[ok_ab, "raw_haa_vol_ml_1"])
    if len(xv) >= 5:
        res = stats.linregress(xv, yv)
        xs = np.linspace(xv.min() - 2, xv.max() + 2, 100)
        ax.plot(xs, res.intercept + res.slope * xs, color="black", lw=1.8, linestyle="-",
                label=f"A(|ΔV|>10%)+B fit: slope={res.slope:+.2f}, r={res.rvalue:+.2f}")
    ax.axhline(0, color="gray", lw=0.9, linestyle="--", label="Pure denominator (slope = 0)")
    dec_ab = summary.get("combined_swing_AB_raw_haa", {}).get("decomposition", {})
    if dec_ab:
        txt = (
            f"Var(Δlog HAA%) decomposition\n"
            f"(A |ΔV|>10% + B, n={dec_ab['n']}):\n"
            f"Numerator (V_HAA): {dec_ab['cov_share_numerator_pct']:.0f}%\n"
            f"Denominator (−V_L): {dec_ab['cov_share_denominator_pct']:.0f}%"
        )
        ax.text(0.03, 0.04, txt, transform=ax.transAxes, fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
                va="bottom", ha="left")
    ax.set_xlabel("Δlog Lung Volume (×100, %)")
    ax.set_ylabel("Δlog HAA Volume V_HAA (×100, %)")
    ax.set_title("(c) Numerator vs Denominator on Real Breath Swings")
    ax.legend(fontsize=7.0, frameon=True, loc="upper right")
    ax.grid(alpha=0.25, linestyle="--")

    # ---------------- Panel (d): Toshiba Raw-CT Voxel Audit ----------------
    ax = axes[1, 1]
    tosh = pair_df[pair_df["cohort"] == "C_toshiba_audit"].copy()
    if len(tosh) > 0:
        d_corner = (tosh["corner_air_median_hu_2"] - tosh["corner_air_median_hu_1"]).to_numpy()
        d_tr_raw = (tosh["trach_raw_median_2"] - tosh["trach_raw_median_1"]).to_numpy()
        d_tr_ero = (tosh["trach_ero_median_2"] - tosh["trach_ero_median_1"]).to_numpy()
        d_ao_ero = (tosh["aorta_ero_median_2"] - tosh["aorta_ero_median_1"]).to_numpy()
        d_mass_raw = 100.0 * (tosh["raw_mass_g_2"] - tosh["raw_mass_g_1"]) / tosh["raw_mass_g_1"]
        d_mass_raw = d_mass_raw.to_numpy()

        # Scatter Δair (corner vs eroded trachea vs aorta) against ΔRaw Mass %
        ax.scatter(d_corner, d_mass_raw, s=55, color=c_slate, marker="o", label=f"Outside corner air (r={np.corrcoef(d_corner, d_mass_raw)[0,1]:+.2f})", zorder=4)
        ax.scatter(d_tr_ero, d_mass_raw, s=55, color=c_2pt, marker="D", label=f"Eroded trachea lumen (r={np.corrcoef(d_tr_ero, d_mass_raw)[0,1]:+.2f})", zorder=5)
        ax.scatter(d_tr_raw, d_mass_raw, s=42, color=c_air1, marker="^", alpha=0.85, label=f"Raw trachea med (r={np.corrcoef(d_tr_raw, d_mass_raw)[0,1]:+.2f})", zorder=3)
        ax.scatter(d_ao_ero, d_mass_raw, s=42, color=c_vol, marker="x", linewidths=1.6, label=f"Eroded aorta blood (r={np.corrcoef(d_ao_ero, d_mass_raw)[0,1]:+.2f})", zorder=4)

        # Reference theoretical slope: +1 HU shift at rho=0.11 g/mL => +1/(1000*rho) ≈ +0.9% mass
        xg = np.linspace(min(d_corner.min(), d_tr_ero.min()) - 5, max(d_corner.max(), d_tr_ero.max()) + 5, 50)
        med_rho = float(np.median(tosh["raw_density_g_ml_1"]))
        ax.plot(xg, +xg / (med_rho * 1000.0) * 100.0, color="gray", linestyle="--", lw=1.3, label=f"Physics: +ΔHU/(1000·ρ) (ρ={med_rho:.2f})")
        ax.axhline(0, color="#AAAAAA", lw=0.7)
        ax.axvline(0, color="#AAAAAA", lw=0.7)
        ax.set_ylim(-20, 62)

        # Small inset note of mass rSD raw vs corner-cal vs eroded-2pt
        dm_corner = 100.0 * (tosh["corner_cal_mass_g_2"] - tosh["corner_cal_mass_g_1"]) / tosh["corner_cal_mass_g_1"]
        dm_cal2 = 100.0 * (tosh["cal2_mass_g_2"] - tosh["cal2_mass_g_1"]) / tosh["cal2_mass_g_1"]
        txt = (
            f"Toshiba n={len(tosh)} mass rSD:\n"
            f"Raw: {robust_sd(d_mass_raw):.1f}%  |  Corner-air: {robust_sd(dm_corner):.1f}%\n"
            f"Eroded 2-pt (Air+Aorta): {robust_sd(dm_cal2):.1f}%"
        )
        ax.text(0.03, 0.96, txt, transform=ax.transAxes, fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
                va="top", ha="left")

    ax.set_xlabel("Year-to-Year Reference ROI Shift, ΔHU")
    ax.set_ylabel("Raw Total Lung Mass Change (%)")
    ax.set_title("(d) Toshiba Raw-CT Voxel Audit: Air & Blood Drift")
    ax.legend(fontsize=6.9, frameon=True, loc="lower right")
    ax.grid(alpha=0.25, linestyle="--")

    fig.text(
        0.5,
        0.02,
        "Sources: IDC NLST CC BY 4.0 + TotalSegmentator v1.5.6 DICOM SEG (IOP-aligned, max 0.057% vol / <0.001 HU vs PyRadiomics) & RIDER Lung CT same-day repeats. Zero PHI.",
        ha="center",
        fontsize=8.0,
        color="#555555",
    )
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {OUT_FIG}")


def main() -> None:
    nlst = pd.read_csv(NLST_CSV, dtype={"patient_id": str})
    rider = pd.read_csv(RIDER_CSV, dtype={"patient_id": str})
    hu_res = json.loads(HU_JSON.read_text())

    # Combine into zero-PHI voxel_metrics_all.csv (drop any UID columns just to be lean & clean)
    drop_phi_or_uid = [c for c in ["series_uid", "study_uid"] if c in nlst.columns or c in rider.columns]
    df_all = pd.concat([nlst.drop(columns=[c for c in drop_phi_or_uid if c in nlst.columns]),
                        rider.drop(columns=[c for c in drop_phi_or_uid if c in rider.columns])], ignore_index=True, sort=False)
    df_all.to_csv(ALL_CSV, index=False)
    print(f"Saved merged CSV: {ALL_CSV} ({len(df_all)} rows, {df_all['pair_id'].nunique()} pairs)")

    pair_df = build_pair_table(df_all)
    print(f"Paired rows: {len(pair_df)}: {pair_df['cohort'].value_counts().to_dict()}")

    # Alignment summary for NLST
    align_summary = {
        "n_nlst_scans": int(len(nlst)),
        "max_abs_vol_err_pct": float(nlst["py_vol_err_pct"].abs().max()),
        "median_abs_vol_err_pct": float(nlst["py_vol_err_pct"].abs().median()),
        "max_abs_hu_err": float(nlst["py_hu_err"].abs().max()),
        "median_abs_hu_err": float(nlst["py_hu_err"].abs().median()),
        "max_abs_trach_med_err": float(nlst["py_trach_med_err"].abs().max()),
        "max_abs_aorta_med_err": float(nlst["py_aorta_med_err"].abs().max()),
        "total_unmatched_frames": int(nlst["align_unmatched"].sum()),
        "scans_y_flipped_from_seg_iop": int((nlst["align_n_flipped_y"] > 0).sum()),
    }

    # Cohort summaries (RAW HU and 1-pt AIR-CAL HU, plus 2-pt CAL2 for NLST)
    cohorts_raw = {}
    cohorts_air1 = {}
    cohorts_cal2 = {}
    for cname in ["A_fib61_both", "B_breath_submax", "C_toshiba_audit", "D_rider_same_day"]:
        sub = pair_df[pair_df["cohort"] == cname]
        cohorts_raw[cname] = {b: analyze_cohort_bands(sub, "raw", b) for b in BANDS}
        cohorts_air1[cname] = {b: analyze_cohort_bands(sub, "air1", b) for b in BANDS}
        if cname != "D_rider_same_day":
            cohorts_cal2[cname] = {b: analyze_cohort_bands(sub, "cal2", b) for b in BANDS}

    # Also split Cohort A into |dV|>10% vs |dV|<5%
    sub_a_hi = pair_df[(pair_df["cohort"] == "A_fib61_both") & (pair_df["cohort_subtag"] == "abs_dV_gt_10")]
    sub_a_lo = pair_df[(pair_df["cohort"] == "A_fib61_both") & (pair_df["cohort_subtag"] == "abs_dV_lt_5")]
    sub_b = pair_df[pair_df["cohort"] == "B_breath_submax"]
    sub_ab = pd.concat([sub_a_hi, sub_b], ignore_index=True)

    # Toshiba raw-CT voxel audit summary
    tosh = pair_df[pair_df["cohort"] == "C_toshiba_audit"].copy()
    tosh_audit = {}
    if len(tosh):
        d_c = (tosh["corner_air_median_hu_2"] - tosh["corner_air_median_hu_1"]).to_numpy()
        d_tr = (tosh["trach_raw_median_2"] - tosh["trach_raw_median_1"]).to_numpy()
        d_te = (tosh["trach_ero_median_2"] - tosh["trach_ero_median_1"]).to_numpy()
        d_ae = (tosh["aorta_ero_median_2"] - tosh["aorta_ero_median_1"]).to_numpy()
        d_mr = (100.0 * (tosh["raw_mass_g_2"] - tosh["raw_mass_g_1"]) / tosh["raw_mass_g_1"]).to_numpy()
        d_mc = (100.0 * (tosh["corner_cal_mass_g_2"] - tosh["corner_cal_mass_g_1"]) / tosh["corner_cal_mass_g_1"]).to_numpy()
        d_mte = (100.0 * (tosh["air1_mass_g_2"] - tosh["air1_mass_g_1"]) / tosh["air1_mass_g_1"]).to_numpy()
        d_mpy = (100.0 * (tosh["air1_py_mass_g_2"] - tosh["air1_py_mass_g_1"]) / tosh["air1_py_mass_g_1"]).to_numpy()
        d_m2 = (100.0 * (tosh["cal2_mass_g_2"] - tosh["cal2_mass_g_1"]) / tosh["cal2_mass_g_1"]).to_numpy()
        d_v = (100.0 * (tosh["raw_vol_ml_2"] - tosh["raw_vol_ml_1"]) / tosh["raw_vol_ml_1"]).to_numpy()

        tosh_scans = nlst[nlst["cohort"] == "C_toshiba_audit"]
        tosh_audit = {
            "n_pairs": int(len(tosh)),
            "median_corner_air_hu": float(tosh_scans["corner_air_median_hu"].median()),
            "median_trach_raw_hu": float(tosh_scans["trach_raw_median"].median()),
            "median_trach_ero_hu": float(tosh_scans["trach_ero_median"].median()),
            "median_aorta_raw_hu": float(tosh_scans["aorta_raw_median"].median()),
            "median_aorta_ero_hu": float(tosh_scans["aorta_ero_median"].median()),
            "median_trach_minus_corner_hu": float((tosh_scans["trach_raw_median"] - tosh_scans["corner_air_median_hu"]).median()),
            "median_trach_ero_minus_corner_hu": float((tosh_scans["trach_ero_median"] - tosh_scans["corner_air_median_hu"]).median()),
            "median_corner_pct_below_m1025": float(tosh_scans["corner_air_pct_below_m1025"].median()),
            "dcorner_rsd_hu": robust_sd(d_c),
            "dtrach_raw_rsd_hu": robust_sd(d_tr),
            "dtrach_ero_rsd_hu": robust_sd(d_te),
            "daorta_ero_rsd_hu": robust_sd(d_ae),
            "corr_dcorner_dtrach_ero": float(np.corrcoef(d_c, d_te)[0, 1]),
            "corr_dcorner_dtrach_raw": float(np.corrcoef(d_c, d_tr)[0, 1]),
            "corr_dcorner_dmass_raw": float(np.corrcoef(d_c, d_mr)[0, 1]),
            "corr_dtrach_ero_dmass_raw": float(np.corrcoef(d_te, d_mr)[0, 1]),
            "corr_daorta_ero_dmass_raw": float(np.corrcoef(d_ae, d_mr)[0, 1]),
            "mass_rsd_raw_pct": robust_sd(d_mr),
            "mass_rsd_corner_cal_pct": robust_sd(d_mc),
            "mass_rsd_trach_raw_cal_pct": robust_sd(d_mpy),
            "mass_rsd_trach_ero_cal_pct": robust_sd(d_mte),
            "mass_rsd_eroded_2pt_pct": robust_sd(d_m2),
            "vol_rsd_pct": robust_sd(d_v),
        }

    # RIDER header/mask summary
    rider_summary = {
        "n_patients": int(rider["patient_id"].nunique()),
        "n_scans": int(len(rider)),
        "median_vol_ml": float(rider["raw_vol_ml"].median()),
        "iqr_vol_ml": float(rider["raw_vol_ml"].quantile(0.75) - rider["raw_vol_ml"].quantile(0.25)),
        "min_vol_ml": float(rider["raw_vol_ml"].min()),
        "max_vol_ml": float(rider["raw_vol_ml"].max()),
        "median_dt_minutes": float(rider["dt_minutes"].median()),
        "kernels": rider["kernel_norm"].value_counts().to_dict(),
        "modes": rider["cohort_subtag"].value_counts().to_dict(),
        "dvol_rsd_pct": robust_sd(100.0 * (pair_df[pair_df["cohort"] == "D_rider_same_day"]["raw_vol_ml_2"] - pair_df[pair_df["cohort"] == "D_rider_same_day"]["raw_vol_ml_1"]) / pair_df[pair_df["cohort"] == "D_rider_same_day"]["raw_vol_ml_1"]),
        "dmass_rsd_pct": robust_sd(100.0 * (pair_df[pair_df["cohort"] == "D_rider_same_day"]["raw_mass_g_2"] - pair_df[pair_df["cohort"] == "D_rider_same_day"]["raw_mass_g_1"]) / pair_df[pair_df["cohort"] == "D_rider_same_day"]["raw_mass_g_1"]),
    }

    summary = {
        "alignment_verification": align_summary,
        "rider_summary": rider_summary,
        "toshiba_raw_voxel_audit": tosh_audit,
        "cohorts_raw": cohorts_raw,
        "cohorts_air1": cohorts_air1,
        "cohorts_cal2": cohorts_cal2,
        "cohort_A_hi_raw_haa": analyze_cohort_bands(sub_a_hi, "raw", "haa"),
        "cohort_A_lo_raw_haa": analyze_cohort_bands(sub_a_lo, "raw", "haa"),
        "combined_swing_AB_raw_haa": analyze_cohort_bands(sub_ab, "raw", "haa"),
        "combined_swing_AB_raw_dense": analyze_cohort_bands(sub_ab, "raw", "dense"),
        "combined_swing_AB_raw_broad": analyze_cohort_bands(sub_ab, "raw", "broad"),
        "combined_swing_AB_air1_haa": analyze_cohort_bands(sub_ab, "air1", "haa"),
        "combined_swing_AB_cal2_haa": analyze_cohort_bands(sub_ab, "cal2", "haa"),
        "task1_hu_calibration_highlights": {
            "n_total_pairs": hu_res["n_total_pairs"],
            "gsp_same_scanner": {m: hu_res["methods"][m]["strata"]["gsp_same_scanner"] for m in ["raw", "air1_tmed_univ", "air1_tp10_univ", "airblood2_tmed_univ", "airblood2_tp10_univ", "airblood2_tmed_cond_tosh"]},
            "toshiba_same_scanner": {m: hu_res["methods"][m]["strata"]["toshiba_same_scanner"] for m in ["raw", "air1_tmed_univ", "air1_tp10_univ", "airblood2_tmed_univ", "airblood2_tp10_univ", "airblood2_tmed_cond_tosh"]},
            "changed_model_same_kernel": {m: hu_res["methods"][m]["strata"]["changed_model_same_kernel"] for m in ["raw", "air1_tmed_univ", "air1_tp10_univ", "airblood2_tmed_univ", "airblood2_tp10_univ", "airblood2_tmed_cond_tosh"]},
            "breath_one_only": {m: hu_res["methods"][m]["strata"]["breath_one_only"] for m in ["raw", "air1_tmed_univ", "air1_tp10_univ", "airblood2_tmed_univ", "airblood2_tp10_univ", "airblood2_tmed_cond_tosh"]},
        },
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary JSON: {OUT_JSON}")
    make_figure(hu_res, pair_df, summary)

    # Print key headline numbers to stdout
    print("\n=== HEADLINE VOXEL RESULTS (RAW HU, HAA -600..-250 HU) ===")
    for ck in ["A_fib61_both", "B_breath_submax", "D_rider_same_day", "C_toshiba_audit"]:
        d = cohorts_raw[ck]["haa"]
        print(f"\n{ck} (n={d['n']}, dV rSD={d['lung_vol_rsd_pct']:.2f}%, dM rSD={d['lung_mass_rsd_pct']:.2f}%):")
        for dk in ["pct_of_vol", "abs_vol_ml", "vol_per_g_rescaled_pct", "mass_per_g_pct"]:
            s = d[dk]
            print(f"  {dk:24s}: abs_rSD={s['rsd']:5.2f} | rel_rSD={s['rel_rsd_pct']:5.2f}% | med|Δ|={s['median_abs']:5.2f} | >=2pp={s['pct_ge_2pp']:5.1f}%")
        if "decomposition" in d:
            dc = d["decomposition"]
            print(f"  Decomp: num_share={dc['cov_share_numerator_pct']:.1f}%, den_share={dc['cov_share_denominator_pct']:.1f}% | slope(dlogVb~dlogVl)={dc['slope_dlog_vb_vs_dlog_vl']:+.2f} (r={dc['corr_dlog_vl_dlog_vb']:+.2f}) | slope(dlogMb~dlogVl)={dc['slope_dlog_mb_vs_dlog_vl']:+.2f} (r={dc['corr_dlog_vl_dlog_mb']:+.2f})")

    if tosh_audit:
        print("\n=== TOSHIBA RAW-CT VOXEL AUDIT ===")
        for k, v in tosh_audit.items():
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
