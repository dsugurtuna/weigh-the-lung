#!/usr/bin/env python3
"""Draw the 4-panel summary figure for Weigh the Lung
and append verified Toshiba air-calibration & non-Toshiba summary stats to analysis_summary.json.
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
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def false_2pp(r: np.ndarray, f0: float) -> float:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    return float(100.0 * np.mean(np.abs(f0 * r - f0) >= 2.0))


def main() -> None:
    pairs = pd.read_parquet(DATA / "nlst_same_kernel_pairs.parquet")
    tr = pd.read_parquet(
        DATA / "lobes" / "pyradiomics_features_parquet" / "Trachea.parquet",
        columns=["CT_SeriesInstanceUID", "Median", "Minimum_grey_level", "Interquartile_range"],
    )
    for col in ["Median", "Minimum_grey_level", "Interquartile_range"]:
        tr[col] = pd.to_numeric(tr[col], errors="coerce").astype(float)

    pairs = pairs.merge(
        tr.rename(columns={c: f"tr1_{c}" for c in ["Median", "Minimum_grey_level", "Interquartile_range"]}),
        left_on="CT_SeriesInstanceUID_1", right_on="CT_SeriesInstanceUID", how="left",
    ).drop(columns=["CT_SeriesInstanceUID"])
    pairs = pairs.merge(
        tr.rename(columns={c: f"tr2_{c}" for c in ["Median", "Minimum_grey_level", "Interquartile_range"]}),
        left_on="CT_SeriesInstanceUID_2", right_on="CT_SeriesInstanceUID", how="left",
    ).drop(columns=["CT_SeriesInstanceUID"])
    pairs["dtr_med"] = pairs["tr2_Median"] - pairs["tr1_Median"]

    # Subsets
    ss_nt = pairs[pairs["same_scanner"] & (pairs["mfr_norm_1"] != "TOSHIBA")].copy()
    ss_tosh = pairs[pairs["same_scanner"] & (pairs["mfr_norm_1"] == "TOSHIBA")].copy()
    cs = pairs[~pairs["same_scanner"]].copy()
    breath1 = pairs[pairs["breath_one_only"]].copy()
    fib_ss_nt = ss_nt[ss_nt["fibrosis61_both"]].copy()
    ncv_ss_nt = ss_nt[ss_nt["dvol_pct"].abs() < 2.0].copy()

    # Toshiba trachea-median recalibrated mass
    tv = ss_tosh[ss_tosh["tr1_Median"].notna() & ss_tosh["tr2_Median"].notna()].copy()
    m1_cal = tv["vol_ml_1"] * ((tv["mean_hu_1"] - tv["tr1_Median"]) / 1000.0)
    m2_cal = tv["vol_ml_2"] * ((tv["mean_hu_2"] - tv["tr2_Median"]) / 1000.0)
    tosh_dmass_cal = 100.0 * (m2_cal - m1_cal) / m1_cal
    tosh_cal_rsd = robust_sd(tosh_dmass_cal.to_numpy())
    tosh_cal_gt10 = float(100.0 * np.mean(np.abs(tosh_dmass_cal.to_numpy()) > 10.0))
    tosh_corr = float(np.corrcoef(tv["dtr_med"], tv["dmass_pct"])[0, 1])

    # Non-Toshiba slopes & false-move rates
    f_ext = [10.0, 20.0, 30.0]
    nt_v_ratio = (ss_nt["vol_ml_1"] / ss_nt["vol_ml_2"]).to_numpy()
    nt_m_ratio = (ss_nt["mass_g_1"] / ss_nt["mass_g_2"]).to_numpy()
    br_v_ratio = (breath1["vol_ml_1"] / breath1["vol_ml_2"]).to_numpy()
    br_m_ratio = (breath1["mass_g_1"] / breath1["mass_g_2"]).to_numpy()

    nt_f2_v = [false_2pp(nt_v_ratio, f) for f in f_ext]
    nt_f2_m = [false_2pp(nt_m_ratio, f) for f in f_ext]
    br_f2_v = [false_2pp(br_v_ratio, f) for f in f_ext]
    br_f2_m = [false_2pp(br_m_ratio, f) for f in f_ext]

    # Save addendum into analysis_summary.json
    summary_path = ROOT / "analysis_summary.json"
    summary = json.load(open(summary_path))
    summary["non_toshiba_and_air_cal_diagnostics"] = {
        "same_scanner_non_toshiba": {
            "n_pairs": int(len(ss_nt)),
            "n_patients": int(ss_nt["PatientID"].nunique()),
            "vol_robust_sd_pct": robust_sd(ss_nt["dvol_pct"].to_numpy()),
            "mass_robust_sd_pct": robust_sd(ss_nt["dmass_pct"].to_numpy()),
            "vol_pct_gt10": float(100.0 * np.mean(np.abs(ss_nt["dvol_pct"]) > 10.0)),
            "mass_pct_gt10": float(100.0 * np.mean(np.abs(ss_nt["dmass_pct"]) > 10.0)),
            "false_2pp_vol_10_20_30": nt_f2_v,
            "false_2pp_mass_10_20_30": nt_f2_m,
            "near_const_vol_lt2_mass_rsd_pct": robust_sd(ncv_ss_nt["dmass_pct"].to_numpy()),
            "fibrosis61_both_n_pairs": int(len(fib_ss_nt)),
            "fibrosis61_both_vol_rsd_pct": robust_sd(fib_ss_nt["dvol_pct"].to_numpy()),
            "fibrosis61_both_mass_rsd_pct": robust_sd(fib_ss_nt["dmass_pct"].to_numpy()),
            "breath_only_dvol_gt10_dmass_lt3": int(((ss_nt["dvol_pct"].abs() > 10) & (ss_nt["dmass_pct"].abs() < 3)).sum()),
        },
        "toshiba_aquilion_same_scanner": {
            "n_pairs": int(len(ss_tosh)),
            "n_with_trachea_med": int(len(tv)),
            "vol_robust_sd_pct": robust_sd(ss_tosh["dvol_pct"].to_numpy()),
            "raw_mass_robust_sd_pct": robust_sd(ss_tosh["dmass_pct"].to_numpy()),
            "raw_mass_pct_gt10": float(100.0 * np.mean(np.abs(ss_tosh["dmass_pct"]) > 10.0)),
            "trachea_median_corr_with_dmass": tosh_corr,
            "trachea_median_cal_mass_robust_sd_pct": tosh_cal_rsd,
            "trachea_median_cal_mass_pct_gt10": tosh_cal_gt10,
            "trachea_median_cal_mass_median_pct": float(np.median(tosh_dmass_cal)),
        },
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # ---------- Plotting ----------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
    })

    C_VOL = "#C2413B"     # muted crimson
    C_MASS = "#0F766E"    # deep teal
    C_TOSH = "#D97706"    # amber
    C_BR = "#EA580C"      # coral orange
    C_SLATE = "#334155"

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.09, wspace=0.25, hspace=0.36)

    fig.suptitle(
        "Weigh the Lung: NLST Longitudinal Scale-Out (TotalSegmentator v1.5.6, CC BY 4.0)",
        fontsize=14.5, fontweight="bold", y=0.955, color="#0F172A",
    )
    fig.text(
        0.5, 0.918,
        "125,936 valid CT scans (26,193 patients)  •  39,330 clean consecutive same-kernel annual pairs (270–460 d)  •  "
        "Median Vol 5,431 mL, Mass 877 g, HU −839.5",
        ha="center", fontsize=10, color="#475569",
    )

    # --- Panel A: ΔVolume% vs ΔMass% hexbin + breath-hold overlay ---
    ax = axes[0, 0]
    mask_a = ss_nt["dvol_pct"].between(-45, 45) & ss_nt["dmass_pct"].between(-25, 25)
    hb = ax.hexbin(
        ss_nt.loc[mask_a, "dvol_pct"], ss_nt.loc[mask_a, "dmass_pct"],
        gridsize=52, bins="log", cmap="GnBu", mincnt=1, linewidths=0.1,
    )
    # Highlight breath-only training zone |ΔVol| > 10, |ΔMass| < 3
    for x0 in [-45, 10]:
        w = 35 if x0 < 0 else 35
        rect = mpatches.Rectangle((x0, -3), w, 6, linewidth=1.1, edgecolor=C_MASS, facecolor="none", linestyle="--", zorder=4)
        ax.add_patch(rect)
    # Weak-breath overlay
    mb = breath1["dvol_pct"].between(-45, 45) & breath1["dmass_pct"].between(-25, 25)
    ax.scatter(
        breath1.loc[mb, "dvol_pct"], breath1.loc[mb, "dmass_pct"],
        s=15, color=C_BR, alpha=0.80, edgecolors="white", linewidths=0.3, zorder=5,
        label=f"Submaximal breath-hold (n={len(breath1)})",
    )
    ax.axhline(0, color=C_SLATE, lw=0.7, alpha=0.6)
    ax.axvline(0, color=C_SLATE, lw=0.7, alpha=0.6)
    ax.plot([-25, 25], [-25, 25], color=C_VOL, lw=1.0, ls=":", alpha=0.8, label="1:1 (if mass tracked volume)")
    ax.set_xlim(-45, 45)
    ax.set_ylim(-25, 25)
    ax.set_xlabel("Year-to-year Δ Lung Volume (%)")
    ax.set_ylabel("Year-to-year Δ Lung Mass (%)")
    ax.set_title("A. Volume Swings Cancel Out in Lung Mass")
    ax.text(
        0.03, 0.96,
        "GE/Siemens/Philips same scanner (n=26,962)\n"
        "Δlog(ρ) / Δlog(V) slope = −0.91\n"
        "Submax breath slope = −1.02 (CI −1.06, −0.97)\n"
        "Dashed box: 3,292 breath-only ML pairs",
        transform=ax.transAxes, va="top", fontsize=7.8, zorder=10,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CBD5E1", alpha=0.96),
    )
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)
    cb = fig.colorbar(hb, ax=ax, pad=0.02, shrink=0.86)
    cb.set_label("log₁₀(pairs)", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)

    # --- Panel B: Robust SD bar chart across cohorts ---
    ax = axes[0, 1]
    labels = [
        "GE/Siemens/Philips\nSame scanner\n(n=26,962)",
        "Changed model\nSame kernel\n(n=9,937)",
        "Fibrosis flag (61)\nBoth yrs, G/S/P\n(n=4,175)",
        "Submax breath-hold\nOne scan\n(n=251)",
        "Toshiba Aquilion\nSame scanner\n(n=2,431)",
    ]
    vol_vals = [
        robust_sd(ss_nt["dvol_pct"].to_numpy()),
        robust_sd(cs["dvol_pct"].to_numpy()),
        robust_sd(fib_ss_nt["dvol_pct"].to_numpy()),
        robust_sd(breath1["dvol_pct"].to_numpy()),
        robust_sd(ss_tosh["dvol_pct"].to_numpy()),
    ]
    mass_vals = [
        robust_sd(ss_nt["dmass_pct"].to_numpy()),
        robust_sd(cs["dmass_pct"].to_numpy()),
        robust_sd(fib_ss_nt["dmass_pct"].to_numpy()),
        robust_sd(breath1["dmass_pct"].to_numpy()),
        robust_sd(ss_tosh["dmass_pct"].to_numpy()),
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, vol_vals, width=w, color=C_VOL, alpha=0.9, label="Lung Volume rSD (%)")
    mass_colors = [C_MASS, C_MASS, C_MASS, C_MASS, C_TOSH]
    b2 = ax.bar(x + w / 2, mass_vals, width=w, color=mass_colors, alpha=0.9, label="Lung Mass rSD (%)")
    # Overlay Toshiba trachea-median recalibrated bar marker
    ax.bar(
        x[-1] + w / 2, tosh_cal_rsd, width=w * 0.72,
        color="none", edgecolor="#0F172A", hatch="///", linewidth=1.2, zorder=5,
        label=f"Toshiba after trachea-median HU cal ({tosh_cal_rsd:.1f}%)",
    )
    # Near-constant volume floor line (labeled via legend for zero overlap)
    floor_val = robust_sd(ncv_ss_nt["dmass_pct"].to_numpy())
    ax.axhline(floor_val, color="#64748B", lw=1.1, ls="--", zorder=2, label=f"G/S/P |ΔV|<2% noise floor ({floor_val:.1f}%)")

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color=C_VOL, fontweight="bold")
    for i, rect in enumerate(b2):
        h = rect.get_height()
        col = C_TOSH if i == 4 else C_MASS
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color=col, fontweight="bold")
    ax.annotate(
        f"Air-cal\n{tosh_cal_rsd:.1f}%", xy=(x[-1] + w / 2, tosh_cal_rsd + 0.2), xytext=(x[-1] + w / 2, 10.5),
        fontsize=7.2, fontweight="bold", color="#0F172A", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", alpha=0.94),
        arrowprops=dict(arrowstyle="->", lw=0.8, color="#0F172A"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Year-to-year Robust SD (1.4826 × MAD, %)")
    ax.set_ylim(0, 27.5)
    ax.set_title("B. Mass Cuts Variability 1.7–4.2× (Until Toshiba Drift)")
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.92)

    # --- Panel C: Worst-case false >=2 pp move rate ---
    ax = axes[1, 0]
    xc = np.arange(len(f_ext))
    wc = 0.20
    ax.bar(xc - 1.5 * wc, nt_f2_v, width=wc, color=C_VOL, alpha=0.9, label="Per-litre (G/S/P same scanner)")
    ax.bar(xc - 0.5 * wc, nt_f2_m, width=wc, color=C_MASS, alpha=0.9, label="Per-gram (G/S/P same scanner)")
    ax.bar(xc + 0.5 * wc, br_f2_v, width=wc, color="#F87171", edgecolor=C_VOL, lw=0.8, hatch="..", label="Per-litre (submax breath-hold)")
    ax.bar(xc + 1.5 * wc, br_f2_m, width=wc, color="#5EEAD4", edgecolor=C_MASS, lw=0.8, hatch="..", label="Per-gram (submax breath-hold)")
    for offs, vals, col in [
        (-1.5 * wc, nt_f2_v, C_VOL), (-0.5 * wc, nt_f2_m, C_MASS),
        (0.5 * wc, br_f2_v, "#991B1B"), (1.5 * wc, br_f2_m, "#115E59"),
    ]:
        for xi, v in zip(xc, vals):
            ax.text(xi + offs, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(["10% baseline\nfibrosis", "20% baseline\nfibrosis", "30% baseline\nfibrosis"], fontsize=8.8)
    ax.set_ylabel("Pairs with |F_new − F₀| ≥ 2.0 pp (%)")
    ax.set_ylim(0, 82)
    ax.set_title("C. Worst-Case False ≥2 pp Move (Constant Scar)")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.94)
    ax.text(
        0.02, 0.72,
        "Model: F_new = F₀ × (D₁ / D₂)\n(constant non-inflating scar)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color="#475569",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.92),
    )

    # --- Panel D: Toshiba Aquilion air-HU drift root cause ---
    ax = axes[1, 1]
    nt_v = ss_nt[ss_nt["dtr_med"].notna()].copy()
    ax.scatter(
        nt_v["dtr_med"], nt_v["dmass_pct"],
        s=5, color="#64748B", alpha=0.14, rasterized=True, label=f"GE/Siemens/Philips (n={len(nt_v):,} w/ trachea)",
    )
    ax.scatter(
        tv["dtr_med"], tv["dmass_pct"],
        s=9, color=C_TOSH, alpha=0.55, edgecolors="none", rasterized=True,
        label=f"Toshiba Aquilion (n={len(tv):,}, r={tosh_corr:+.3f})",
    )
    # Trend line for Toshiba
    coef = np.polyfit(tv["dtr_med"].to_numpy(), tv["dmass_pct"].to_numpy(), 1)
    xs = np.linspace(-60, 60, 100)
    ax.plot(xs, coef[0] * xs + coef[1], color="#92400E", lw=1.6, ls="-", label=f"Toshiba slope: {coef[0]:.2f}% / HU")
    ax.axhline(0, color=C_SLATE, lw=0.7, alpha=0.5)
    ax.axvline(0, color=C_SLATE, lw=0.7, alpha=0.5)
    ax.set_xlim(-65, 65)
    ax.set_ylim(-40, 50)
    ax.set_xlabel("Year-to-year Δ Trachea Median HU")
    ax.set_ylabel("Year-to-year Δ Lung Mass (%)")
    ax.set_title("D. Root Cause of Toshiba Failure: Unclipped Air-HU Drift")
    ax.text(
        0.03, 0.96,
        f"Toshiba Aquilion (FC51/FC10):\n"
        f"• Raw mass rSD: {robust_sd(ss_tosh['dmass_pct'].to_numpy()):.2f}% (52.9% >10%)\n"
        f"• Trachea-median cal: {tosh_cal_rsd:.2f}% ({tosh_cal_gt10:.1f}% >10%)\n"
        f"• Physics: 1 HU drift ≈ 0.62% mass at −840 HU",
        transform=ax.transAxes, va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec="#FCD34D", alpha=0.95),
    )
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    out_path = ROOT / "nlst_mass_vs_volume.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")
    print(f"Toshiba trachea-median cal: rSD={tosh_cal_rsd:.2f}%, >10%={tosh_cal_gt10:.2f}%, corr={tosh_corr:.3f}")


if __name__ == "__main__":
    main()
