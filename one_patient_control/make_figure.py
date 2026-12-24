"""Draw one_patient_control.png from results.json. python make_figure.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, GREY, INK, SOFT, GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
ARMS = ["untrained", "artificial", "1", "4", "16", "256"]
LABELS = ["not\ntrained", "made-up\nscans", "1", "4", "16", "256"]


def tidy(ax, title, grid):
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=10)
    ax.grid(axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side, s in ax.spines.items():
        s.set_visible(side == "bottom" and grid == "y")


def recognition(ax, exam, title):
    """Every run is a dot, the line is the mean of the runs."""
    rng = np.random.default_rng(1)
    rival = 100 * exam["thumbnail"]
    for i, arm in enumerate(ARMS):
        v = 100 * np.array(exam["runs"][arm])
        colour = BLUE if i > 1 else GREY
        ax.scatter(i + (rng.random(len(v)) - 0.5) * 0.26, v, s=26, color=colour, alpha=0.5, lw=0, zorder=2)
        ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=colour, lw=3, solid_capstyle="round", zorder=3)
        below = v.mean() < rival                             # keep the number clear of the dashed line
        ax.annotate(f"{v.mean():.0f}%", (i, v.min() if below else v.max()), xytext=(0, -8 if below else 7), textcoords="offset points",
                    ha="center", va="top" if below else "bottom", color=INK, fontsize=11, fontweight="bold")
    ax.axhline(rival, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(5.5, rival - 1.5, f"simplest rival, a tiny thumbnail: {rival:.0f}%", ha="right", va="top", color=SOFT, fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(-0.6, 5.6)
    ax.set_xticks(range(6), LABELS)
    ax.set_xlabel("Patients the model was trained on")
    tidy(ax, title, "y")


def gains(ax, results):
    """Points added by more patients and by more training, with 95% intervals."""
    longer = results["256 patients, 12800 steps against 800 steps"]
    rows = []
    for place, exam in (("US", "trained on US, tested on US"), ("Istanbul", "trained on US, tested on Istanbul")):
        rows += [(f"{place}\n256 patients, not 1", results["recognition"][exam]["many_minus_1"]), (f"{place}\n16 times longer training", longer[place]["time_effect"])]
    y = [4.2, 3.2, 1.7, 0.7]
    for q, (_, (gain, low, high)) in zip(y, rows):
        ax.barh(q, 100 * gain, height=0.52, color=BLUE, lw=0, zorder=2)
        ax.plot([100 * low, 100 * high], [q, q], color=INK, lw=1.4, zorder=3)
        ax.text(100 * high + 0.35, q, f"+{100 * gain:.1f}", va="center", color=INK, fontsize=11, fontweight="bold")
    ax.axvline(0, color=SOFT, lw=1, zorder=1)
    ax.set_yticks(y, [label for label, _ in rows])
    ax.set_ylim(0.1, 4.8)
    ax.set_xlim(-2, 16.5)
    ax.set_xticks([0, 5, 10])
    ax.set_xlabel("Points added (line: 95% interval)")
    tidy(ax, "What each change added\nto finding the same person", "x")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10.5, "axes.edgecolor": GRID,
                         "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    r = json.load(open(HERE + "/results.json"))
    us, ist = (r["recognition"][k] for k in ("trained on US, tested on US", "trained on US, tested on Istanbul"))
    fig = plt.figure(figsize=(14.4, 4.6), dpi=200)
    ax = [fig.add_axes((left, 0.2, width, 0.62)) for left, width in ((0.042, 0.28), (0.372, 0.28), (0.795, 0.195))]
    recognition(ax[0], us, f"Finds the same person one year later\nUS, {us['people']} people it never saw")
    recognition(ax[1], ist, f"Finds the same person 90+ days later\nIstanbul, {ist['people']} people it never saw")
    gains(ax[2], r)
    fig.savefig(HERE + "/one_patient_control.png", facecolor="white")
