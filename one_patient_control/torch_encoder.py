"""The same encoder in PyTorch, for people who do not use MLX. It reads the weights saved by train.py.

from torch_encoder import load, scan_vector
model = load("patients_256_0_12800.safetensors")
v = scan_vector(model, volume)          # volume: uint8 array [z, y, x] at 1.5 mm, HU = value * 6 - 1024
"""
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

CUBE, PATCH, GRID, TOKENS = 64, 8, 8, 512


def positions(d):
    def one(d1, p):
        a = p[:, None] * (1.0 / 10000 ** (np.arange(d1 // 2) / (d1 / 2)))[None]
        return np.concatenate([np.sin(a), np.cos(a)], 1)
    axes, d1 = np.meshgrid(*[np.arange(GRID)] * 3, indexing="ij"), d // 6 * 2
    e = np.concatenate([one(d1, q.ravel().astype(float)) for q in axes], 1)
    return torch.tensor(np.pad(e, ((0, 0), (0, d - e.shape[1]))).astype(np.float32))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out, self.up, self.down = nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3 * self.h, d // self.h).transpose(1, 2).chunk(3, dim=1)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.down(F.gelu(self.up(self.n2(x)), approximate="tanh"))


class Encoder(nn.Module):
    def __init__(self, d=256, l=6, h=4):
        super().__init__()
        self.embed, self.encoder, self.enc_norm = nn.Linear(PATCH ** 3, d), nn.ModuleList(Block(d, h) for _ in range(l)), nn.LayerNorm(d)
        self.register_buffer("pos", positions(d), persistent=False)

    def forward(self, cubes):
        """uint8 cubes [B, 64, 64, 64] to patch features [B, 512, d]."""
        b = cubes.shape[0]
        x = cubes.reshape(b, GRID, PATCH, GRID, PATCH, GRID, PATCH).permute(0, 1, 3, 5, 2, 4, 6).reshape(b, TOKENS, PATCH ** 3)
        x = self.embed((x.float() / 255 - 0.42) / 0.33) + self.pos
        for block in self.encoder:
            x = block(x)
        return self.enc_norm(x)


def load(path, **size):
    model = Encoder(**size)
    weights = {k: v for k, v in load_file(path).items() if k.split(".")[0] in ("embed", "encoder", "enc_norm")}
    model.load_state_dict(weights, strict=True)
    return model.eval()


@torch.no_grad()
def scan_vector(model, volume, cubes=32):
    """The same 32 places and the same pooling as features.py."""
    room = np.array(volume.shape) - CUBE
    corners = (np.random.default_rng(5).random((cubes, 3)) * (room + 1)).astype(int)
    v = np.stack([volume[i:i + CUBE, j:j + CUBE, k:k + CUBE] for i, j, k in corners])
    f = model(torch.from_numpy(v).to(model.pos.device)).mean(1)
    return torch.cat([f.mean(0), f.std(0, unbiased=False)]).cpu().numpy()
