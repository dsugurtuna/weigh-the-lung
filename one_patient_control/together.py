"""The same gap over several experiments at once, on the same exam people. Written after the results were known.

python together.py MAIN:12800 COMPARED:1600 LONGER:51200 LARGER:12800 --many 256 --few 1

Each argument is a feature folder and the step to read. The gap "many minus few" is averaged over the folders.
People are resampled once for all folders. Training runs are resampled inside each folder. One or two runs cannot show
how much runs differ, so such an arm borrows the spread between runs from the first folder.
"""
import argparse

import numpy as np

from recognise import arms, interval, score


def together(experiments, many=256, few=1, draws=10000, seed=0):
    rng, people, rows, spread, gaps, sums = np.random.default_rng(seed), None, None, {}, [], np.zeros(draws)
    for folder, step in experiments:
        who, hits, _ = score(folder)
        assert people in (None, who), "the folders must hold the same exam people"
        people, groups = who, arms(hits)
        rows = rng.integers(0, len(who), (draws, len(who))) if rows is None else rows
        mean = {}
        for n in (many, few):
            M = groups[n, step]
            spread.setdefault(n, M.mean(1).std(ddof=1) if len(M) > 2 else None)
            each = np.stack([m[rows].mean(1) for m in M], 1)
            if len(M) > 2:
                mean[n] = np.take_along_axis(each, rng.integers(0, len(M), (draws, len(M))), 1).mean(1)
            else:
                mean[n] = each.mean(1) + rng.normal(0, spread[n] / len(M) ** 0.5, draws)
        gaps.append(float(groups[many, step].mean() - groups[few, step].mean()))
        sums += mean[many] - mean[few]
    return dict(people=len(people), gaps=[round(g, 4) for g in gaps], together=[round(float(np.mean(gaps)), 4), *interval(sums / len(gaps))])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="+")
    p.add_argument("--many", type=int, default=256)
    p.add_argument("--few", type=int, default=1)
    a = p.parse_args()
    r = together([(e.rsplit(":", 1)[0], int(e.rsplit(":", 1)[1])) for e in a.experiments], a.many, a.few)
    for e, g in zip(a.experiments, r["gaps"]):
        print(f"{e}: {100 * g:.1f} points")
    print("together: {:.1f} points ({:.1f} to {:.1f})".format(*(100 * v for v in r["together"])), r["people"], "people")
