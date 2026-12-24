"""Quick checks that need no downloads. Run with: pytest. They are skipped where MLX is not installed."""
import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlx.utils import tree_flatten  # noqa: E402

import compare  # noqa: E402

from mae import CUBE, GRID, MAE, PATCH, TOKENS, VISIBLE, to_patches, train  # noqa: E402
from recognise import hits, similarity  # noqa: E402
from together import together  # noqa: E402

TINY = dict(d=48, l=1, h=2, dd=48, dl=1, dh=2)


def cube(seed):
    return np.random.default_rng(seed).integers(0, 255, (1, CUBE, CUBE, CUBE)).astype(np.uint8)


def test_patches_keep_their_place():
    v = cube(0)
    p = np.array(to_patches(mx.array(v)))[0]
    i = 3 * GRID * GRID + 2 * GRID + 5
    block = v[0, 3 * PATCH:4 * PATCH, 2 * PATCH:3 * PATCH, 5 * PATCH:6 * PATCH].astype(np.float32)
    assert np.allclose(p[i], (block.ravel() / 255 - 0.42) / 0.33, atol=1e-5)


def test_the_model_cannot_see_hidden_voxels():
    mx.random.seed(0)
    model, v = MAE(**TINY), cube(1)
    order = np.random.default_rng(2).permutation(TOKENS).astype(np.int32)[None]
    z, y, x = np.unravel_index(order[0, VISIBLE], (GRID,) * 3)          # the first hidden patch
    w = v.copy()
    w[0, z * PATCH:(z + 1) * PATCH, y * PATCH:(y + 1) * PATCH, x * PATCH:(x + 1) * PATCH] = 0
    a, b = (np.array(model(to_patches(mx.array(q)), mx.array(order))) for q in (v, w))
    assert np.array_equal(a, b)


def test_training_lowers_the_error():
    volume = np.full((80, 80, 80), 60, np.uint8)
    volume[:, :, 40:] = 180
    test = (volume[None, :CUBE, :CUBE, 8:8 + CUBE].copy(), np.random.default_rng(0).permutation(TOKENS).astype(np.int32)[None])
    errors, _ = train([volume], [5, 60], test, batch=4, size=TINY)
    assert errors[60].mean() < errors[5].mean()


def test_recognition_score():
    rng = np.random.default_rng(0)
    first = rng.normal(size=(40, 100))
    name = [f"{i}_0soft" for i in range(40)] + [f"{i}_1" for i in range(40)]
    _, same = similarity(dict(name=name, X=np.concatenate([first, first + 0.01 * rng.normal(size=first.shape)])))
    _, other = similarity(dict(name=name, X=np.concatenate([first, rng.normal(size=first.shape)])))
    assert hits(same).mean() == 1.0 and hits(other).mean() < 0.2


def test_identical_arms_have_no_gap(tmp_path):
    X = np.random.default_rng(0).normal(size=(60, 20)).astype(np.float32)
    for n in (1, 256):
        for seed in range(3):
            np.savez(tmp_path / f"patients_{n}_{seed}_10.npz", name=[f"{i}_{k}" for k in ("0soft", "1") for i in range(30)], X=X)
    r = together([(str(tmp_path), 10)] * 2, draws=50)
    assert r["people"] == 30 and r["gaps"] == [0, 0] and r["together"] == [0, 0, 0]


def test_comparing_rewards_matching_views():
    mx.random.seed(0)
    model, n = compare.Comparer(TINY), 6
    views = np.concatenate([cube(i) // (i + 1) for i in range(n)])
    ids = np.stack([np.random.default_rng(i).permutation(TOKENS)[:VISIBLE] for i in range(n)]).astype(np.int32)
    change, noise = np.tile(np.float32([1, 0, 0]), (2 * n, 1)), mx.zeros((2 * n, TOKENS, PATCH ** 3))

    def value(order):
        batch = (mx.array(np.concatenate([a, a[order]])) for a in (views, ids))
        return compare.loss(model, model.trainable_parameters(), *batch, mx.array(change), noise).item()
    assert value(np.arange(n)) < value(np.roll(np.arange(n), 1))


def test_names_of_saved_weights():
    keys = {k.split(".")[0] for k, _ in tree_flatten(MAE(**TINY).trainable_parameters())}
    assert keys == {"embed", "encoder", "enc_norm", "bridge", "decoder", "dec_norm", "to_voxels", "mask_token"}


def test_pytorch_reads_the_same_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from torch_encoder import load
    mx.random.seed(3)
    model, v = MAE(d=48, l=2, h=2, dd=48, dl=1, dh=2), cube(4)
    mx.save_safetensors(str(tmp_path / "m.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    a = np.array(model.encode(to_patches(mx.array(v)), mx.arange(TOKENS)[None]))
    with torch.no_grad():
        b = load(str(tmp_path / "m.safetensors"), d=48, l=2, h=2)(torch.from_numpy(v)).numpy()
    assert np.abs(a - b).max() < 0.02 and np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.9999      # Apple GPUs round more coarsely
