#!/usr/bin/env python3
"""Draw the headline figure for the README.

It reads analysis_summary.json and shows how often lung volume and lung mass
changed by more than 10% between two yearly scans. No downloads are needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "analysis_summary.json"
OUT = HERE / "headline_volume_vs_mass.png"

C_VOLUME = "#257de0"
C_MASS = "#f47230"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def main() -> None:
    summary = json.loads(SUMMARY.read_text())
    everyone = summary["non_toshiba_and_air_cal_diagnostics"]["same_scanner_non_toshiba"]
    weak = summary["groups"]["breath_submax_one_only_sk"]

    # (row label, % of pairs where volume moved by more than 10%, same for mass)
    rows = [
        (f"Same scanner model\nGE, Siemens, Philips\n{everyone['n_pairs']:,} pairs", everyone["vol_pct_gt10"], everyone["mass_pct_gt10"]),
        (f"One weak breath\n{weak['n_pairs']:,} pairs", weak["vol"]["pct_gt_10"], weak["mass"]["pct_gt_10"]),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(9.0, 3.9), dpi=200)
    fig.subplots_adjust(left=0.22, right=0.95, top=0.70, bottom=0.14)

    bar_h = 0.30
    for i, (_, vol, mass) in enumerate(rows):
        for offset, value, colour in ((-0.17, vol, C_VOLUME), (0.17, mass, C_MASS)):
            y = i + offset
            ax.barh(y, value, height=bar_h, color=colour)
            ax.text(value + 1.0, y, f"{value:.1f}%", va="center", ha="left", color=INK, fontsize=11)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _, _ in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 70)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xticklabels(["0", "20%", "40%", "60%"], color=MUTED)
    ax.set_xlabel("Share of scan pairs that changed by more than 10%", color=MUTED)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    fig.text(0.03, 0.93, "A year apart, lung volume often jumps. Lung mass rarely does.",
             fontsize=14, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.03, 0.855, "Same person, two scans about a year apart. Public data from the NLST screening trial.",
             fontsize=10, color=MUTED, ha="left", va="center")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_VOLUME),
        plt.Rectangle((0, 0), 1, 1, color=C_MASS),
    ]
    fig.legend(handles, ["Lung volume (size)", "Lung mass (weight)"], loc="upper left",
               bbox_to_anchor=(0.022, 0.815), ncol=2, frameon=False, fontsize=10,
               handlelength=1.0, handleheight=1.0, columnspacing=1.6, labelcolor=INK)

    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"[Saved] {OUT}")


if __name__ == "__main__":
    main()
