"""A small 3D masked autoencoder, written from scratch in MLX. No pretrained weights anywhere.

Input: 64^3 voxel cubes at 1.5 mm, cut into 512 patches of 8^3. The encoder sees a random 25% of the patches.
A light decoder predicts the other 75%. The loss is the squared error on the hidden voxels, on a fixed HU scale.
"""
import queue
import threading
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map

CUBE, PATCH = 64, 8
GRID = CUBE // PATCH
TOKENS = GRID ** 3
VISIBLE = TOKENS // 4
MEAN, SD = 0.42, 0.33            # fixed scale for uint8/255, not fitted to any data
HU2 = (SD * 255 * 6) ** 2        # turns the normalised loss into HU^2
SMALL = dict(d=256, l=6, h=4, dd=128, dl=2, dh=4)      # 5.4 million weights


def positions(d):
    """Fixed 3D sine and cosine position code."""
    def one(d1, p):
        a = p[:, None] * (1.0 / 10000 ** (np.arange(d1 // 2) / (d1 / 2)))[None]
        return np.concatenate([np.sin(a), np.cos(a)], 1)
    axes = np.meshgrid(*[np.arange(GRID)] * 3, indexing="ij")
    d1 = d // 6 * 2
    e = np.concatenate([one(d1, q.ravel().astype(float)) for q in axes], 1)
    return mx.array(np.pad(e, ((0, 0), (0, d - e.shape[1]))).astype(np.float32))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def __call__(self, x):
        b, n, d = x.shape
        q, k, v = mx.split(self.qkv(self.n1(x)).reshape(b, n, 3 * self.h, d // self.h).transpose(0, 2, 1, 3), 3, axis=1)
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // self.h) ** -0.5)
        x = x + self.out(a.transpose(0, 2, 1, 3).reshape(b, n, d))
        return x + self.down(nn.gelu_approx(self.up(self.n2(x))))


class MAE(nn.Module):
    def __init__(self, d=256, l=6, h=4, dd=128, dl=2, dh=4):
        super().__init__()
        self.embed, self.encoder, self.enc_norm = nn.Linear(PATCH ** 3, d), [Block(d, h) for _ in range(l)], nn.LayerNorm(d)
        self.bridge, self.decoder = nn.Linear(d, dd), [Block(dd, dh) for _ in range(dl)]
        self.dec_norm, self.to_voxels = nn.LayerNorm(dd), nn.Linear(dd, PATCH ** 3)
        self.mask_token = mx.random.normal((1, 1, dd)) * 0.02
        self._pos_enc, self._pos_dec = positions(d), positions(dd)

    def encode(self, patches, ids):
        """patches [B, n, 512], ids [B, n] = where each patch sits in the cube."""
        x = self.embed(patches) + mx.take(self._pos_enc, ids, axis=0).astype(patches.dtype)
        for block in self.encoder:
            x = block(x)
        return self.enc_norm(x)

    def __call__(self, patches, order):
        """order [B, TOKENS] is a random permutation. The first VISIBLE entries are shown, the rest are hidden."""
        seen = order[:, :VISIBLE]
        x = self.bridge(self.encode(mx.take_along_axis(patches, seen[..., None], 1), seen))
        b, _, d = x.shape
        hidden = mx.broadcast_to(self.mask_token.astype(x.dtype), (b, TOKENS - VISIBLE, d))
        x = mx.concatenate([x, hidden], 1) + mx.take(self._pos_dec, order, axis=0).astype(x.dtype)
        for block in self.decoder:
            x = block(x)
        return self.to_voxels(self.dec_norm(x[:, VISIBLE:]))


def to_patches(v):
    """uint8 cubes [B, 64, 64, 64] to normalised patches [B, 512, 512]."""
    b = v.shape[0]
    x = v.reshape(b, GRID, PATCH, GRID, PATCH, GRID, PATCH).transpose(0, 1, 3, 5, 2, 4, 6).reshape(b, TOKENS, PATCH ** 3)
    return (x.astype(mx.float32) / 255 - MEAN) / SD


def half(tree):
    """Weights are kept in float32, the arithmetic runs in bfloat16."""
    return tree_map(lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a, tree)


def hidden_error(model, params, cubes, order):
    """Mean squared error on hidden voxels, one number per cube."""
    model.update(half(params))
    y = to_patches(cubes)
    p = model(y.astype(mx.bfloat16), order).astype(mx.float32)
    return ((p - mx.take_along_axis(y, order[:, VISIBLE:, None], 1)) ** 2).mean((1, 2))


class Feeder:
    """Cuts random cubes in background threads. Every volume is equally likely."""

    def __init__(self, volumes, batch, seed, workers=4):
        self.volumes, self.batch, self.queue, self.stop = volumes, batch, queue.Queue(8), False
        for i in range(workers):
            threading.Thread(target=self._work, args=(np.random.default_rng([seed, i]),), daemon=True).start()

    def _work(self, rng):
        while not self.stop:
            v = np.empty((self.batch, CUBE, CUBE, CUBE), np.uint8)
            for i in range(self.batch):
                h = self.volumes[rng.integers(len(self.volumes))]
                a = [rng.integers(0, n - CUBE + 1) for n in h.shape]
                v[i] = h[a[0]:a[0] + CUBE, a[1]:a[1] + CUBE, a[2]:a[2] + CUBE]
            order = np.argsort(rng.random((self.batch, TOKENS), dtype=np.float32), 1).astype(np.int32)
            while not self.stop:
                try:
                    self.queue.put((v, order), timeout=0.5)
                    break
                except queue.Full:
                    pass

    def __next__(self):
        return self.queue.get()


def evaluate(model, params, cubes, order, batch=256):
    f = mx.compile(lambda p, a, s: hidden_error(model, p, a, s))
    out = []
    for i in range(0, len(cubes), batch):
        o = f(params, mx.array(cubes[i:i + batch]), mx.array(order[i:i + batch]))
        mx.eval(o)
        out.append(np.array(o))
    return np.concatenate(out) * HU2


def train(volumes, checkpoints, test, batch=8, lr=1e-3, wd=0.05, seed=0, size=None, save_to=None):
    """One run gives every time budget. The learning rate stays flat after a short warm-up and each checkpoint is an
    exponential average of the weights over roughly the last tenth of the run so far.
    Returns {step: hidden error per test cube} and the training loss curve, both in HU^2."""
    mx.random.seed(seed)
    model = MAE(**(size or SMALL))
    mx.eval(model.parameters())
    params = model.trainable_parameters()
    schedule = optim.join_schedules([optim.linear_schedule(lr / 100, lr, 200), lambda _: mx.array(lr)], [200])
    opt = optim.AdamW(schedule, betas=[0.9, 0.95], weight_decay=wd)
    opt.init(params)
    grad = mx.value_and_grad(lambda p, v, s: hidden_error(model, p, v, s).mean())
    average = tree_map(lambda a: a + 0, params)

    def step(p, state, avg, v, s, b):
        opt.state = state
        loss, g = grad(p, v, s)
        g, _ = optim.clip_grad_norm(g, 1.0)
        p = opt.apply_gradients(g, p)
        return p, opt.state, tree_map(lambda x, y: x * b + y * (1 - b), avg, p), loss

    step = mx.compile(step)
    feeder, state, results, curve = Feeder(volumes, batch, seed), opt.state, {}, []
    for i in range(1, max(checkpoints) + 1):
        v, s = next(feeder)
        b = min(0.999, (1 + i) / (20 + i) if i < 200 else 1 - 10 / i)
        params, state, average, loss = step(params, state, average, mx.array(v), mx.array(s), mx.array(b, mx.float32))
        mx.async_eval(params, state, average, loss)
        curve.append(loss)
        if i % 50 == 0:
            mx.eval(loss)
        if i in checkpoints:
            results[i] = evaluate(model, average, *test)
            if save_to:
                mx.save_safetensors(f"{save_to}_{i}.safetensors", dict(tree_flatten(average)))
    feeder.stop = True
    return results, np.array(mx.stack(curve)) * HU2
