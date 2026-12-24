"""The simplest rivals. No network at all.

python rivals.py OUT_FOLDER DATA/info.csv 'EXAM/*.npy'
thumbnail.npz     the whole lung box shrunk to 16 x 16 x 16
five_numbers.npz  lung volume, mean lung HU and the three sides of the box
"""
import ast
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage


def thumbnail(path, n=16):
    v = np.load(path).astype(np.float32)
    v = ndimage.uniform_filter(v, [max(1, s // n) for s in v.shape])
    return ndimage.zoom(v, [n / s for s in v.shape], order=1).ravel()


if __name__ == "__main__":
    out, info, volumes = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    paths = sorted(glob.glob(volumes))
    names = [os.path.basename(p)[:-4] for p in paths]
    with ThreadPoolExecutor(6) as pool:
        np.savez(f"{out}/thumbnail.npz", name=names, X=np.stack(list(pool.map(thumbnail, paths))))
    table = pd.read_csv(info)
    table = table[table.ok == 1].set_index("person")
    rows = []
    for name in names:
        person, scan = name.rsplit("_", 1)
        r, t = table.loc[person if person in table.index else int(person)], scan[0]
        rows.append([r[f"litres{t}"], r[f"hu{t}"], *ast.literal_eval(r[f"shape{t}"])])
    np.savez(f"{out}/five_numbers.npz", name=names, X=np.array(rows, np.float32))
