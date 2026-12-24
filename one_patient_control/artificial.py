"""The zero-patient control: volumes with CT-like tissue values and no anatomy.

python artificial.py OUT --n 64

Smooth random noise (power spectrum 1/f^b, b between 2.4 and 3.6) is ranked and mapped to textbook HU values for air, lung, fat,
soft tissue and bone, then noise is added. The shapes are random blobs. train.py can use the folder like any other data.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd


def volume(seed, n=192):
    rng = np.random.default_rng([99, seed])
    b = rng.uniform(2.4, 3.6)
    f = [np.fft.fftfreq(n)] * 2 + [np.fft.rfftfreq(n)]
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*f, indexing="ij")))
    k[0, 0, 0] = 1
    field = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((n,) * 3, dtype=np.float32)) * k ** (-b / 2), s=(n,) * 3, axes=(0, 1, 2))
    rank = np.empty(n ** 3, np.float32)
    rank[np.argsort(field.ravel())] = np.linspace(0, 1, n ** 3)
    u = np.concatenate([[0], np.cumsum(rng.dirichlet([4, 14, 3, 14, 1.5]))])      # shares of air, lung, fat, soft tissue, bone
    e = 1e-3
    hu = np.interp(rank, [0, u[1], u[1] + e, u[2], u[2] + e, u[3], u[3] + e, u[4], u[4] + e, 1],
                   [-1000, -990, -900, -800, -120, -80, 10, 70, 200, 900]).reshape((n,) * 3)
    hu += rng.normal(0, rng.uniform(10, 60), hu.shape)
    return np.clip(np.round((hu + 1024) / 6), 0, 255).astype(np.uint8)


def write(job):
    out, i = job
    np.save(f"{out}/vol/{i}_0soft.npy", volume(i))
    return i


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--n", type=int, default=64)
    a = p.parse_args()
    os.makedirs(a.out + "/vol", exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(write, [(a.out, i) for i in range(a.n)]))
    pd.DataFrame(dict(person=done, part="artificial", ok=1)).to_csv(a.out + "/info.csv", index=False)
