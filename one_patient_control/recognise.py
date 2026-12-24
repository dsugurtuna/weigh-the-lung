"""Find the same person's later scan. No labels, no further training.

python recognise.py FEATURE_FOLDER --scanners scanners.csv --many 256 --few 1,4,16 --step 12800

Features are standardised and whitened to 64 principal components, without using who is who. The score is the share of
people whose most similar scan at the other visit is their own, averaged over both directions.
Intervals resample people and training runs together, 10,000 times.
The scoring was fixed before the exam. --components, --distance and --mean-only try other ways of scoring.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd


def similarity(z, components=64, distance=False, mean_only=False):
    """components=0 skips the whitening. mean_only drops the standard deviations of the cube features."""
    names, X = [str(s) for s in z["name"]], z["X"].astype(np.float64)
    if mean_only:
        X = X[:, :X.shape[1] // 2]
    row = {s: i for i, s in enumerate(names)}
    first, later = "_0soft", "_1"
    people = sorted({s[:-len(first)] for s in names if s.endswith(first)} & {s[:-len(later)] for s in names if s.endswith(later)})
    A, B = X[[row[p + first] for p in people]], X[[row[p + later] for p in people]]
    both = np.concatenate([A, B])
    mean, sd = both.mean(0), both.std(0) + 1e-6
    A, B = (A - mean) / sd, (B - mean) / sd
    if components:
        _, S, V = np.linalg.svd(np.concatenate([A, B]), full_matrices=False)
        k = min(components, (S > S[0] * 1e-6).sum())
        A, B = A @ V[:k].T / S[:k], B @ V[:k].T / S[:k]
    if distance:
        return people, -((A[:, None] - B[None]) ** 2).sum(-1)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    return people, A @ B.T


def hits(S, allowed=None):
    """0, 0.5 or 1 for each person: how many of the two directions were right."""
    if allowed is not None:
        S = np.where(allowed, S, -np.inf)
    i = np.arange(len(S))
    return (S.argmax(1) == i) * 0.5 + (S.argmax(0) == i) * 0.5


def score(folder, scanners=None, **scoring):
    """{model name: hits per person}, and the same among people scanned on the same scanner model."""
    everyone, same = {}, {}
    for path in sorted(glob.glob(folder + "/*.npz")):
        people, S = similarity(np.load(path), **scoring)
        name = os.path.basename(path)[:-4]
        everyone[name] = hits(S)
        if scanners:
            g = pd.read_csv(scanners, dtype=str).set_index("person").scanner.loc[people].to_numpy(dtype=object)
            same[name] = hits(S, g[:, None] == g[None])
    return people, everyone, same


def arms(H):
    """Groups runs of the same arm: (patients, steps) or 'untrained' or the name itself."""
    out = {}
    for name, h in H.items():
        m = re.fullmatch(r"patients_(\d+)_\d+_(\d+)", name)
        key = (int(m[1]), int(m[2])) if m else "untrained" if name.startswith("untrained") else name
        out.setdefault(key, []).append(h)
    return {k: np.stack(v) for k, v in out.items()}


def bootstrap(groups, draws=10000, seed=0):
    n = next(iter(groups.values())).shape[1]
    rng = np.random.default_rng(seed)
    I, out = rng.integers(0, n, (draws, n)), {}
    for key, M in groups.items():
        g = np.stack([M[q][I].mean(1) for q in range(len(M))], 1)
        out[key] = np.take_along_axis(g, rng.integers(0, len(M), (draws, len(M))), 1).mean(1)
    return out


def label_of(key):
    return f"{key[0]} patients, {key[1]} steps" if isinstance(key, tuple) else key


def interval(v):
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--scanners", default="")
    p.add_argument("--many", type=int, default=256)
    p.add_argument("--few", default="1,4,16")
    p.add_argument("--step", type=int, default=12800)
    p.add_argument("--components", type=int, default=64)
    p.add_argument("--distance", action="store_true")
    p.add_argument("--mean-only", action="store_true")
    a = p.parse_args()
    people, everyone, same = score(a.folder, a.scanners or None, components=a.components, distance=a.distance, mean_only=a.mean_only)
    result = dict(people=len(people))
    for label, H in (("all candidates", everyone), ("same scanner model only", same)):
        if not H:
            continue
        G = arms(H)
        B, many = bootstrap(G), (a.many, a.step)
        r = result[label] = dict(score={label_of(k): [round(float(M.mean()), 4), *interval(B[k])] for k, M in G.items()})
        r["gain over untrained"] = [round(float(G[many].mean() - G["untrained"].mean()), 4), *interval(B[many] - B["untrained"])]
        for n in map(int, a.few.split(",")):
            if (n, a.step) in G:
                r[f"{a.many} minus {n}"] = [round(float(G[many].mean() - G[n, a.step].mean()), 4), *interval(B[many] - B[n, a.step])]
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
