#!/usr/bin/env python3
"""Recompute the numbers of the harder CT-FM check and draw its figure.

The question: with the add-on in place, can the breath still be read from
CT-FM's numbers? The check uses 60 new people with two scans each. A new probe
learns from these people only, in five parts. It learns from four parts, guesses
the fifth, and so on until every person has a guess from a probe that never saw
them.

breath_60_people.csv has one row per person:
  volume_change_percent    how much the lung volume really changed
  new_probe_*              the change that the new probe guessed
  curved_probe_*           the same with a probe that can follow curves (RBF SVR)
  first_probe_*            the guess of a probe trained on the add-on's own 70 pairs
scarring_100_people.csv has one row per person:
  scarring_flag            1 if the trial readers noted scarring on both scans,
                           0 if they noted it on neither
  one_scan_*               scarring score from the first scan alone
  both_scans_*             scarring score from both scans
Columns that end in _plain are CT-FM as it is. Columns that end in _addon are
CT-FM with the add-on, as the mean of its three training runs.

No downloads are needed, and there are no patient numbers in the tables.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
OUT = HERE / "breath_still_readable.png"
DRAWS = 5000

C_PLAIN = "#475569"
C_ADDON = "#0284c7"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def read_table(name: str) -> np.ndarray:
    return np.genfromtxt(HERE / name, delimiter=",", names=True)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def auroc(flag: np.ndarray, score: np.ndarray) -> float:
    """Chance that a person with the flag scores higher than one without it."""
    ranks = rankdata(score)
    pos = flag == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def compare(measure, truth: np.ndarray, plain: np.ndarray, addon: np.ndarray) -> dict:
    """The measure without and with the add-on, and the change between the two.

    The 95% ranges come from drawing the same number of people again, with
    replacement, DRAWS times.
    """
    rng = np.random.default_rng(0)
    draws = []
    while len(draws) < DRAWS:
        i = rng.integers(0, len(truth), len(truth))
        if np.ptp(truth[i]) == 0:  # AUROC needs people with and without the flag
            continue
        a, b = measure(truth[i], plain[i]), measure(truth[i], addon[i])
        draws.append((a, b, b - a))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    a, b = measure(truth, plain), measure(truth, addon)
    return {
        key: {"value": value, "low": float(low[k]), "high": float(high[k])}
        for k, (key, value) in enumerate((("plain", a), ("addon", b), ("change", b - a)))
    }


def compute() -> dict:
    breath = read_table("breath_60_people.csv")
    scar = read_table("scarring_100_people.csv")
    results = {
        probe: compare(pearson, breath["volume_change_percent"], breath[f"{probe}_plain"], breath[f"{probe}_addon"])
        for probe in ("new_probe", "curved_probe", "first_probe")
    }
    results |= {
        score: compare(auroc, scar["scarring_flag"], scar[f"{score}_plain"], scar[f"{score}_addon"])
        for score in ("one_scan", "both_scans")
    }
    return results


def draw(results: dict) -> plt.Figure:
    breath = read_table("breath_60_people.csv")
    x = breath["volume_change_percent"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 5.0), dpi=200, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.115, right=0.97, top=0.735, bottom=0.135, wspace=0.08)

    panels = (("plain", "Without the add-on", C_PLAIN), ("addon", "With the add-on", C_ADDON))
    for ax, (key, title, colour) in zip(axes, panels):
        y = breath[f"new_probe_{key}"]
        ax.scatter(x, y, s=26, color=colour, alpha=0.75, linewidths=0)
        ends = np.array([x.min(), x.max()])
        ax.plot(ends, np.polyval(np.polyfit(x, y, 1), ends), color=colour, linewidth=2)

        r = results["new_probe"][key]
        ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=22)
        ax.text(0, 1.035, f"r = {r['value']:.2f} (95% range {r['low']:.2f} to {r['high']:.2f})",
                transform=ax.transAxes, fontsize=10, color=MUTED)

        ax.set_xlim(-36, 68)
        ax.set_ylim(-35, 48)
        ax.set_xticks([-20, 0, 20, 40, 60], ["-20%", "0", "20%", "40%", "60%"], color=MUTED)
        ax.set_yticks([-20, 0, 20, 40], ["-20%", "0", "20%", "40%"], color=MUTED)
        ax.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)

    flat = breath["new_probe_addon"].mean()
    axes[1].axhline(flat, color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
    axes[1].annotate("With the breath gone, the dots\nwould follow this flat line",
                     xy=(52, flat), xytext=(66, -27), fontsize=10, color=INK, ha="right", va="center",
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
                     arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.8, "relpos": (0.77, 1), "shrinkB": 0})

    axes[0].set_ylabel("Change that the new probe\nread from CT-FM's numbers", color=MUTED)
    fig.supxlabel("Real change in lung volume between the two scans", x=0.5425, y=0.02,
                  fontsize=11, color=MUTED)
    fig.text(0.03, 0.945, "The add-on did not hide the breath.", fontsize=14, fontweight="bold",
             color=INK, ha="left", va="center")
    fig.text(0.03, 0.885, f"{len(x)} new people, two scans each. One dot is one person. Public data from the NLST screening trial.",
             fontsize=10, color=MUTED, ha="left", va="center")
    return fig


def main() -> None:
    results = compute()
    names = {
        "new_probe": "New probe, 60 new people (r)",
        "curved_probe": "New curved probe, 60 new people (r)",
        "first_probe": "Probe from the add-on's 70 pairs, 60 new people (r)",
        "one_scan": "Scarring flag from one scan, 100 new people (AUROC)",
        "both_scans": "Scarring flag from both scans, 100 new people (AUROC)",
    }
    for key, name in names.items():
        print(name)
        for part, label in (("plain", "without the add-on"), ("addon", "with the add-on"), ("change", "change")):
            v = results[key][part]
            print(f"  {label:<19} {v['value']:+.3f}  (95% range {v['low']:+.3f} to {v['high']:+.3f})")
    draw(results).savefig(OUT, dpi=200, facecolor="white")
    print(f"[Saved] {OUT}")


if __name__ == "__main__":
    main()
