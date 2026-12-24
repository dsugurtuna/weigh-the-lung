"""Train the same model from scratch on 1, 4, 16 or 256 patients. Everything else stays fixed.

python train.py DATA OUT --people people_nlst.csv --pool exam-train:0:256 --test exam-test \
                --sizes 1,4,16,256 --seeds 0,1,2 --steps 800,3200,12800

DATA holds vol/<person>_{0soft,0sharp,1}.npy and info.csv, as written by fetch_nlst.py.
Every arm gets the same number of steps, the same number of cubes and the same starting weights for a given seed.
Each patient gives one image. A seed also decides which patients are drawn. Finished runs are skipped.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from mae import CUBE, SMALL, TOKENS, train


def number(person):
    return int(str(person).split("_")[-1])


def one_image(person):
    """Soft or sharp first scan, decided by a coin that depends only on the person."""
    return ("0soft", "0sharp")[np.random.default_rng([7, number(person)]).integers(2)]


def part(table, text):
    """'exam-train:0:256' means rows 0 to 255 of that part."""
    p = text.split(":")
    rows = table[table.part == p[0]]
    return (rows.iloc[int(p[1]):int(p[2])] if len(p) > 1 else rows).person.tolist()


def test_cubes(data, people, per_person=8):
    """The same cubes and the same masks for every model, cut from both reconstructions of the first scan."""
    cubes, order, who = [], [], []
    for person in people:
        rng = np.random.default_rng([11, number(person)])
        soft, sharp = (np.load(f"{data}/vol/{person}_{k}.npy") for k in ("0soft", "0sharp"))
        if soft.shape != sharp.shape:
            continue
        for j in range(per_person):
            a = [rng.integers(0, n - CUBE + 1) for n in soft.shape]
            mask = np.argsort(rng.random(TOKENS, dtype=np.float32)).astype(np.int32)
            for k, v in enumerate((soft, sharp)):
                cubes.append(v[a[0]:a[0] + CUBE, a[1]:a[1] + CUBE, a[2]:a[2] + CUBE])
                order.append(mask)
                who.append((number(person), k, j))
    return (np.stack(cubes), np.stack(order)), np.array(who)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--people", required=True)
    p.add_argument("--pool", default="exam-train:0:256")
    p.add_argument("--test", default="exam-test")
    p.add_argument("--sizes", default="1,256")
    p.add_argument("--seeds", default="0")
    p.add_argument("--steps", default="800,3200,12800")
    p.add_argument("--size", default="", help='model size as JSON, for example {"d":384,"l":8,"h":6,"dd":192,"dl":2,"dh":4}')
    p.add_argument("--name", default="", help="prefix for the output files")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    table, info = pd.read_csv(a.people), pd.read_csv(f"{a.data}/info.csv")
    table = table[table.person.isin(info[info.ok == 1].person)]
    pool, held_out = part(table, a.pool), part(table, a.test)
    assert not set(pool) & set(held_out)
    test, who = test_cubes(a.data, held_out)
    steps, size = sorted(map(int, a.steps.split(","))), json.loads(a.size) if a.size else SMALL

    for seed in map(int, a.seeds.split(",")):
        drawn = [pool[i] for i in np.random.default_rng([3, seed]).permutation(len(pool))]
        for n in map(int, a.sizes.split(",")):
            path = f"{a.out}/{a.name}patients_{n}_{seed}"
            if os.path.exists(path + ".npz"):
                continue
            assert n <= len(drawn), (n, len(drawn))
            start = time.time()
            volumes = [np.load(f"{a.data}/vol/{k}_{one_image(k)}.npy") for k in drawn[:n]]
            errors, curve = train(volumes, steps, test, seed=seed, size=size, save_to=path)
            np.savez(path + ".npz", who=who, curve=curve, steps=list(errors), error=np.stack(list(errors.values())),
                     people=np.array(drawn[:n]).astype(str), voxels=[v.size for v in volumes], size=json.dumps(size))
            print(f"{n} patients, seed {seed}: hidden voxel error",
                  " ".join(f"{e.mean():.0f}" for e in errors.values()), f"HU^2, {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
