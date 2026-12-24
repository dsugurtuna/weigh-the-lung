#!/usr/bin/env python3
"""
Draw the 4-panel figure of the first CT-FM breath check:
  ctfm_breath_invariance.png
    (a) Normalized breath-drift ratio across all models on held-out breath-only (n=15)
        and radiologist-flagged breath_one_only (n=20) pairs + eval |dV|>10% (n=40).
    (b) Pareto frontier: downstream fibrosis61 & emphysema59 AUROC (95% bootstrap CIs)
        vs normalized breath-drift ratio (n=35 held-out breath-test pairs).
    (c) Out-of-fold fibrosis61 probability shift |dP| and binary flip rate under large
        breath swings (|dV|>10%, n=40) vs stable breath (|dV|<5%, n=40).
    (d) Anti-collapse diagnostics: effective rank (n=80), Top-1 patient self-retrieval
        (n=35), and per-dim std retention ratio.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(WORK_DIR / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = WORK_DIR / "ml_results.json"
OUT_FIG = WORK_DIR / "ctfm_breath_invariance.png"

MODEL_ORDER = [
    ("M0b_frozen_std", "M0: Frozen\nCT-FM", "#475569"),
    ("M1_naive_align", "M1: Naive\nAlign (Ctrl)", "#dc2626"),
    ("M2_synth_warp", "M2: Synth\nWarps", "#d97706"),
    ("M3_mass_mined", "M3: Mass-Mined\nPairs", "#0284c7"),
    ("M4a_lin_axis1", "M4a: Linear\nAxis-1", "#0d9488"),
    ("M4b_lin_pca", "M4b: Linear\nPCA-k", "#7c3aed"),
]


def main() -> None:
    res = json.loads(RESULTS_PATH.read_text())
    models = res["models"]
    cis = res["auroc_cis"]
    cohort = res["cohort"]
    k_sel = models["M4b_lin_pca"]["selected_k"]
    MODEL_LABELS = [
        (k, lbl.replace("PCA-k", f"PCA-{k_sel}"), c) for k, lbl, c in MODEL_ORDER
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=180)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.885, bottom=0.095, wspace=0.25, hspace=0.35)

    n_bo = cohort["split_counts"]["test_bo"]
    n_bf = cohort["split_counts"]["test_bflag"]
    n_35 = cohort["split_counts"]["test_all35"]
    n_hi = cohort["split_counts"]["eval_hi"]
    n_ev = cohort["split_counts"]["eval_all80"]
    n_emp = cohort["eval_emp_any_pos"]

    fig.suptitle(
        "Weigh the Lung: First Check of the CT-FM Breath Adapters on Held-Out NLST Patients",
        fontsize=13.5, fontweight="bold", y=0.96, color="#0f172a",
    )
    fig.text(
        0.5, 0.923,
        f"Non-Toshiba same-scanner pairs  |  Strictly patient-disjoint splits  |  "
        f"Train: {cohort['split_counts']['train_bo']} breath-only pairs  |  "
        f"Val: {cohort['split_counts']['val_bo']}  |  Breath Test: {n_35}  |  Disease Eval: {n_ev} (fib61={cohort['eval_fib_both_pos']}, emp59_any={n_emp})",
        ha="center", fontsize=9.2, color="#475569",
    )

    # --- Panel (a): Normalized Breath-Drift Ratio ---
    ax = axes[0, 0]
    x = np.arange(len(MODEL_LABELS))
    w = 0.26
    vals_bo = [models[k]["mean"]["test_bo_norm_l2"] for k, _, _ in MODEL_LABELS]
    vals_bf = [models[k]["mean"]["test_bflag_norm_l2"] for k, _, _ in MODEL_LABELS]
    vals_hi = [models[k]["mean"]["eval_hi_norm_l2"] for k, _, _ in MODEL_LABELS]
    err_bo = [models[k]["std"].get("test_bo_norm_l2", 0.0) for k, _, _ in MODEL_LABELS]
    err_bf = [models[k]["std"].get("test_bflag_norm_l2", 0.0) for k, _, _ in MODEL_LABELS]
    err_hi = [models[k]["std"].get("eval_hi_norm_l2", 0.0) for k, _, _ in MODEL_LABELS]

    b1 = ax.bar(x - w, vals_bo, w, yerr=err_bo, capsize=2.5, color="#0284c7", edgecolor="white", label=f"Held-out breath-only (n={n_bo})")
    b2 = ax.bar(x, vals_bf, w, yerr=err_bf, capsize=2.5, color="#0d9488", edgecolor="white", label=f"Radiologist weak-breath (n={n_bf})")
    b3 = ax.bar(x + w, vals_hi, w, yerr=err_hi, capsize=2.5, color="#64748b", edgecolor="white", label=f"Disease-eval |ΔV|>10% (n={n_hi})")
    ref_bo = vals_bo[0]
    ax.axhline(ref_bo, ls="--", lw=1.0, color="#94a3b8", alpha=0.8)
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, color="#1e293b", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in MODEL_LABELS], fontsize=7.8)
    ax.set_ylabel("Normalized L2 Drift Ratio (↓ better)")
    ax.set_title("(a) Intra-Patient Breath Drift / Inter-Patient Distance")
    ax.set_ylim(0, max(vals_bo + vals_bf + vals_hi) * 1.32)
    ax.legend(fontsize=7.3, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", loc="upper right")
    ax.grid(axis="y", alpha=0.25, ls=":")

    # --- Panel (b): Pareto Frontier (AUROC vs Normalized Drift) ---
    ax = axes[0, 1]
    for k, lbl, col in MODEL_LABELS:
        d = models[k]["mean"]["test_all35_norm_l2"]
        f_auc = models[k]["mean"]["fib_auroc_mean"]
        f_ci = cis[k]["fib_mean_ci95"]
        e_auc = models[k]["mean"]["emp_any_auroc_mean"]
        e_ci = cis[k]["emp_any_mean_ci95"]
        short_lbl = lbl.replace("\n", " ")
        ax.errorbar(
            d, f_auc,
            yerr=[[max(0, f_auc - f_ci[0])], [max(0, f_ci[1] - f_auc)]],
            fmt="o", ms=8.5, color=col, ecolor=col, elinewidth=1.3, capsize=3, zorder=5,
            label=f"{short_lbl} (fib)",
        )
        ax.scatter([d], [e_auc], marker="D", s=46, facecolors="none", edgecolors=col, linewidths=1.5, zorder=4)
        # Compact direct label for fibrosis point
        dx, dy = 0.006, 0.010
        if k == "M4a_lin_axis1":
            dx, dy = 0.006, -0.042
        elif k == "M4b_lin_pca":
            dx, dy = -0.005, 0.032
        elif k == "M2_synth_warp":
            dx, dy = 0.006, 0.018
        elif k == "M3_mass_mined":
            dx, dy = 0.006, -0.008
        elif k == "M0b_frozen_std":
            dx, dy = 0.006, 0.016
        ax.annotate(
            short_lbl.split(":")[0],
            (d, f_auc), xytext=(d + dx, f_auc + dy),
            fontsize=7.8, fontweight="bold", color=col,
        )
    ax.axhline(0.5, ls="--", lw=0.9, color="#cbd5e1")
    ax.set_xlabel(f"Normalized L2 Drift Ratio on Held-Out Breath Test (n={n_35}, ← better)")
    ax.set_ylabel("5-Fold Patient-Grouped CV AUROC (↑ better)")
    ax.set_title("(b) Breath Drift vs Disease AUROC (● fib61  ◇ emp59_any)")
    ax.set_xlim(0.512, 0.684)
    ax.set_ylim(0.32, 1.02)
    ax.legend(fontsize=6.7, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", loc="lower left", ncol=2)
    ax.grid(alpha=0.25, ls=":")

    # --- Panel (c): fibrosis61 Probability Shift |dP| & Flip Rate under |dV|>10% ---
    ax = axes[1, 0]
    dp_hi = [models[k]["mean"]["fib_dp_hi_mean"] for k, _, _ in MODEL_LABELS]
    dp_hi_e = [models[k]["std"].get("fib_dp_hi_mean", 0.0) for k, _, _ in MODEL_LABELS]
    flip_hi = [models[k]["mean"]["fib_flip_hi"] * 100.0 for k, _, _ in MODEL_LABELS]
    dp_lo = [models[k]["mean"]["fib_dp_lo_mean"] for k, _, _ in MODEL_LABELS]

    w2 = 0.34
    bars_hi = ax.bar(x - w2 / 2, dp_hi, w2, yerr=dp_hi_e, capsize=2.5, color=[c for _, _, c in MODEL_LABELS], edgecolor="white", label=f"Large swing |ΔV|>10% (n={n_hi})")
    bars_lo = ax.bar(x + w2 / 2, dp_lo, w2, color="#cbd5e1", edgecolor="white", label=f"Stable breath |ΔV|<5% (n={cohort['split_counts']['eval_lo']})")
    for bar, e_val, fl in zip(bars_hi, dp_hi_e, flip_hi):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2 - 0.02, h + e_val + 0.009, f"{h:.3f}\n({fl:.0f}% flip)", ha="center", va="bottom", fontsize=6.1, color="#0f172a")
    for bar in bars_lo:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.02, h + 0.009, f"{h:.3f}", ha="center", va="bottom", fontsize=6.1, color="#475569")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in MODEL_LABELS], fontsize=7.8)
    ax.set_ylabel("Mean Out-of-Fold |P(scan 2) − P(scan 1)| (↓ better)")
    ax.set_title("(c) fibrosis61 Probability Stability & Flip Rate (thr=0.5)")
    ax.set_ylim(0, max(dp_hi + dp_lo) * 1.46)
    ax.legend(fontsize=7.3, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", loc="upper right")
    ax.grid(axis="y", alpha=0.25, ls=":")

    # --- Panel (d): Anti-Collapse Diagnostics (Re-ID Top-1 & Effective Rank Retention) ---
    ax = axes[1, 1]
    reid = [models[k]["mean"]["reid_top1_35"] * 100.0 for k, _, _ in MODEL_LABELS]
    reid_e = [models[k]["std"].get("reid_top1_35", 0.0) * 100.0 for k, _, _ in MODEL_LABELS]
    erank_ret = [models[k]["mean"]["erank_ratio_80"] * 100.0 for k, _, _ in MODEL_LABELS]
    std_ret = [models[k]["mean"]["std_mean_ratio_80"] * 100.0 for k, _, _ in MODEL_LABELS]

    w3 = 0.26
    br1 = ax.bar(x - w3, reid, w3, yerr=reid_e, capsize=2.5, color="#0f766e", edgecolor="white", label=f"Re-ID Top-1 (%, n={n_35})")
    br2 = ax.bar(x, erank_ret, w3, color="#6366f1", edgecolor="white", label=f"Effective rank % of M0 (n={n_ev})")
    br3 = ax.bar(x + w3, std_ret, w3, color="#f59e0b", edgecolor="white", label=f"Per-dim std % of M0 (n={n_ev})")
    ax.axhline(100.0, ls="--", lw=0.9, color="#94a3b8", alpha=0.8)
    ax.axhline(100.0 / n_35, ls=":", lw=1.0, color="#dc2626", alpha=0.7)
    for bars, errs in [(br1, reid_e), (br2, [0.0]*len(br2)), (br3, [0.0]*len(br3))]:
        for bar, ev in zip(bars, errs):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + ev + 2.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.1, color="#1e293b", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in MODEL_LABELS], fontsize=7.8)
    ax.set_ylabel("Percentage (%) (↑ better; collapse → low)")
    ax.set_title("(d) Anti-Collapse Check: Self-Retrieval, Rank & Spread")
    ax.set_ylim(0, 152)
    ax.legend(fontsize=7.0, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.savefig(OUT_FIG, dpi=180)
    print(f"[Saved] {OUT_FIG}")


if __name__ == "__main__":
    main()
