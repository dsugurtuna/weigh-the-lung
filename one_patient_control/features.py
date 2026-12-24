"""One vector per scan from a frozen encoder. No labels, no further training.

python features.py WEIGHTS.safetensors OUT.npz 'EXAM/*.npy'
python features.py untrained:0 OUT.npz 'EXAM/*.npy'       # same network, random weights
python features.py histogram OUT.npz 'EXAM/*.npy'         # no network, HU histogram of the same cubes

EXAM is the folder made by exam_people.py. 32 cubes at the same relative places in every scan. The encoder sees all patches.
The vector is the mean and the standard deviation of the cube features.
"""
import argparse
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mae import CUBE, MAE, SMALL, TOKENS, half, to_patches


def cubes(path, n):
    v = np.load(path, mmap_mode="r")
    room = np.array(v.shape) - CUBE
    corners = (np.random.default_rng(5).random((n, 3)) * (room + 1)).astype(int)
    return np.stack([v[i:i + CUBE, j:j + CUBE, k:k + CUBE] for i, j, k in corners])


def encoder(source, size, n):
    if source == "histogram":
        return lambda v: np.stack([np.bincount(c.ravel() // 8, minlength=32) / c.size for c in v])
    untrained = source.startswith("untrained")
    mx.random.seed(int(source.split(":")[1]) if untrained else 0)
    model = MAE(**size)
    mx.eval(model.parameters())
    if not untrained:
        model.update(nn.utils.tree_unflatten(list(mx.load(source).items())))
    model.update(half(model.parameters()))
    everything = mx.broadcast_to(mx.arange(TOKENS)[None], (n, TOKENS))
    f = mx.compile(lambda v: model.encode(to_patches(v).astype(mx.bfloat16), everything).astype(mx.float32).mean(1))
    return lambda v: np.array(f(mx.array(v)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("volumes")
    p.add_argument("--cubes", type=int, default=32)
    p.add_argument("--size", default="")
    a = p.parse_args()
    paths, rows = sorted(glob.glob(a.volumes)), []
    f = encoder(a.source, json.loads(a.size) if a.size else SMALL, a.cubes)
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, len(paths), 48):
            for v in pool.map(lambda q: cubes(q, a.cubes), paths[i:i + 48]):
                o = f(v)
                rows.append(np.concatenate([o.mean(0), o.std(0)]))
    np.savez(a.out, name=[os.path.basename(q)[:-4] for q in paths], X=np.stack(rows).astype(np.float32))
    print(a.out, len(paths), "scans", flush=True)


if __name__ == "__main__":
    main()
