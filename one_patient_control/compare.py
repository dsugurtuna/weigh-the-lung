"""The same encoder with another lesson: learning by comparing (SimCLR style), from scratch.

python compare.py DATA OUT --people people_nlst.csv --sizes 1,256 --seeds 0,1 --steps 800,1600

Two views of one place are two cubes from the same scan that share at least half of their voxels. Each view keeps a
random 25% of its patches and gets its own brightness, contrast and noise. The two views should end up with similar
codes, and the other places in the batch with different ones. 1,600 steps of 64 cubes are as many cubes as the
12,800 steps of 8 in train.py. The saved weights have the same names, so features.py reads them as they are.
"""
import argparse
import os
import queue
import threading
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pandas as pd
from mlx.utils import tree_flatten, tree_map

from mae import CUBE, MAE, PATCH, SMALL, TOKENS, VISIBLE, half, to_patches
from train import one_image, part

SHIFT = 13                       # voxels per axis, (51 / 64)^3 leaves at least half of the cube shared


class Comparer(nn.Module):
    """The encoder of mae.py and a small head that is thrown away after training."""

    def __init__(self, size):
        super().__init__()
        self.mae = MAE(**size)
        self.head1, self.head2 = nn.Linear(size["d"], 512), nn.Linear(512, 128)

    def __call__(self, patches, ids):
        x = self.mae.encode(mx.take_along_axis(patches, ids[..., None], 1), ids).mean(1)
        return self.head2(nn.gelu_approx(self.head1(x)))


def loss(model, params, cubes, ids, change, noise, temperature=0.15):
    """Row i and row i + n of the batch are two views of one place."""
    model.update(half(params))
    y = to_patches(cubes) * change[:, :1, None] + change[:, 1:2, None] + noise * change[:, 2:3, None]
    z = model(y.astype(mx.bfloat16), ids).astype(mx.float32)
    z = z / mx.linalg.norm(z, axis=1, keepdims=True)
    n = z.shape[0] // 2
    s, i = z[:n] @ z[n:].T / temperature, mx.arange(n)
    return 0.5 * (nn.losses.cross_entropy(s, i).mean() + nn.losses.cross_entropy(s.T, i).mean())


class PairFeeder:
    """Cuts pairs of overlapping cubes in background threads. Every volume is equally likely."""

    def __init__(self, volumes, pairs, seed, workers=5):
        self.volumes, self.pairs, self.queue, self.stop = volumes, pairs, queue.Queue(8), False
        for i in range(workers):
            threading.Thread(target=self._work, args=(np.random.default_rng([seed, i]),), daemon=True).start()

    def _work(self, rng):
        n = 2 * self.pairs
        while not self.stop:
            v = np.empty((n, CUBE, CUBE, CUBE), np.uint8)
            for i in range(self.pairs):
                h = self.volumes[rng.integers(len(self.volumes))]
                room = np.array(h.shape) - CUBE
                a = rng.integers(0, room + 1)
                b = np.clip(a + rng.integers(-SHIFT, SHIFT + 1, 3), 0, room)
                for j, c in ((i, a), (i + self.pairs, b)):
                    v[j] = h[c[0]:c[0] + CUBE, c[1]:c[1] + CUBE, c[2]:c[2] + CUBE]
            ids = np.argsort(rng.random((n, TOKENS), dtype=np.float32), 1)[:, :VISIBLE].astype(np.int32)
            change = np.stack([rng.uniform(0.8, 1.2, n), rng.uniform(-0.2, 0.2, n), rng.uniform(0, 0.15, n)], 1).astype(np.float32)
            while not self.stop:
                try:
                    self.queue.put((v, ids, change), timeout=0.5)
                    break
                except queue.Full:
                    pass

    def __next__(self):
        return self.queue.get()


def train(volumes, checkpoints, pairs=32, lr=1e-3, wd=0.05, seed=0, size=None, save_to=None, workers=5):
    """Same optimiser, warm-up and weight averaging as mae.train. Returns the averaged encoder and the loss curve."""
    mx.random.seed(seed)
    model = Comparer(size or SMALL)
    mx.eval(model.parameters())
    params = model.trainable_parameters()
    average = tree_map(lambda a: a + 0, params)
    schedule = optim.join_schedules([optim.linear_schedule(lr / 100, lr, 200), lambda _: mx.array(lr)], [200])
    opt = optim.AdamW(schedule, betas=[0.9, 0.95], weight_decay=wd)
    opt.init(params)
    grad = mx.value_and_grad(lambda p, *batch: loss(model, p, *batch))

    def step(p, state, avg, v, ids, change, noise, b):
        opt.state = state
        value, g = grad(p, v, ids, change, noise)
        g, _ = optim.clip_grad_norm(g, 1.0)
        p = opt.apply_gradients(g, p)
        return p, opt.state, tree_map(lambda x, y: x * b + y * (1 - b), avg, p), value

    step = mx.compile(step)
    feeder, state, curve = PairFeeder(volumes, pairs, seed, workers), opt.state, []
    for i in range(1, max(checkpoints) + 1):
        v, ids, change = next(feeder)
        b = min(0.999, (1 + i) / (20 + i) if i < 200 else 1 - 10 / i)
        noise = mx.random.normal((2 * pairs, TOKENS, PATCH ** 3))
        params, state, average, value = step(params, state, average, mx.array(v), mx.array(ids), mx.array(change), noise, mx.array(b, mx.float32))
        mx.async_eval(params, state, average, value)
        curve.append(value)
        if i % 50 == 0:
            mx.eval(value)
        if i in checkpoints and save_to:
            mx.save_safetensors(f"{save_to}_{i}.safetensors", dict(tree_flatten(average["mae"])))
    feeder.stop = True
    return average["mae"], np.array(mx.stack(curve))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--people", required=True)
    p.add_argument("--pool", default="exam-train:0:256")
    p.add_argument("--sizes", default="1,256")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--steps", default="800,1600")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    table, info = pd.read_csv(a.people), pd.read_csv(f"{a.data}/info.csv")
    pool = part(table[table.person.isin(info[info.ok == 1].person)], a.pool)
    for seed in map(int, a.seeds.split(",")):
        drawn = [pool[i] for i in np.random.default_rng([3, seed]).permutation(len(pool))]
        for n in map(int, a.sizes.split(",")):
            path = f"{a.out}/patients_{n}_{seed}"
            if os.path.exists(path + ".npz"):
                continue
            assert n <= len(drawn), (n, len(drawn))
            start = time.time()
            volumes = [np.load(f"{a.data}/vol/{k}_{one_image(k)}.npy") for k in drawn[:n]]
            _, curve = train(volumes, sorted(map(int, a.steps.split(","))), seed=seed, save_to=path, workers=a.workers)
            np.savez(path + ".npz", curve=curve, people=np.array(drawn[:n]).astype(str))
            print(f"{n} patients, seed {seed}: loss {curve[-200:].mean():.3f}, {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
