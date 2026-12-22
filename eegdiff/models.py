"""Networks: patch transformer (main), 1-D U-Net, and the toy MLP."""
import math

import torch
import torch.nn.functional as F
from torch import nn


def time_embedding(t, dim):
    """Sinusoidal embedding of t in [0, 1]."""
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    h = 1000 * t.float()[:, None] * f
    return torch.cat([h.sin(), h.cos()], 1)


class Conditioner(nn.Module):
    def __init__(self, dim, n_cls=2):
        super().__init__()
        self.dim, self.cls = dim, nn.Embedding(n_cls, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t, cls):
        return self.mlp(time_embedding(t, self.dim)) + self.cls(cls)


class Block(nn.Module):
    """Pre-norm transformer block with adaLN-Zero conditioning (Peebles & Xie, 2023)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim, elementwise_affine=False), nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.ada = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(F.silu(c))[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        B, N, C = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        x = x + g1 * self.proj(h)
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)


class PatchTransformer(nn.Module):
    """1-D analogue of JiT: a token is `patch` consecutive samples of all channels, embedded linearly.

    There is no skip connection from input to output, so whatever the output needs (including noise, for
    the eps and v targets) must pass through the `dim`-wide tokens.
    """

    def __init__(self, patch, n_ch=22, n_times=512, dim=256, depth=6, heads=4):
        super().__init__()
        self.patch, self.n_ch = patch, n_ch
        self.inp = nn.Linear(patch * n_ch, dim)
        self.pos = nn.Parameter(0.02 * torch.randn(1, n_times // patch, dim))
        self.cond = Conditioner(dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm, self.ada = nn.LayerNorm(dim, elementwise_affine=False), nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, patch * n_ch)
        for m in (self.ada, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, t, cls):
        B, C, T = x.shape
        h = x.view(B, C, T // self.patch, self.patch).permute(0, 2, 1, 3).flatten(2)
        h, c = self.inp(h) + self.pos, self.cond(t, cls)
        for blk in self.blocks:
            h = blk(h, c)
        s, b = self.ada(F.silu(c))[:, None].chunk(2, -1)
        h = self.out(self.norm(h) * (1 + s) + b)
        return h.view(B, T // self.patch, C, self.patch).permute(0, 2, 1, 3).reshape(B, C, T)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv1d(cin, cout, 5, padding=2)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv1d(cout, cout, 5, padding=2)
        self.e = nn.Linear(emb, 2 * cout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        sc, sh = self.e(e)[:, :, None].chunk(2, 1)
        return self.c2(F.silu(self.n2(h) * (1 + sc) + sh)) + self.skip(x)


class UNet1D(nn.Module):
    """Convolutional U-Net over time, without attention. Base width 48 keeps its size close to the transformer's."""

    def __init__(self, n_ch=22, base=48, mults=(1, 2, 4), emb=256):
        super().__init__()
        self.cond, self.inp = Conditioner(emb), nn.Conv1d(n_ch, base, 5, padding=2)
        w = [base * m for m in mults]
        self.down, self.pool, c = nn.ModuleList(), nn.ModuleList(), base
        for i, k in enumerate(w):
            self.down.append(nn.ModuleList([ResBlock(c, k, emb), ResBlock(k, k, emb)]))
            self.pool.append(nn.Conv1d(k, k, 4, 2, 1) if i < len(w) - 1 else nn.Identity())
            c = k
        self.mid = nn.ModuleList([ResBlock(c, c, emb), ResBlock(c, c, emb)])
        self.up, self.unpool = nn.ModuleList(), nn.ModuleList()
        for i, k in reversed(list(enumerate(w))):
            self.up.append(nn.ModuleList([ResBlock(c + k, k, emb), ResBlock(k, k, emb)]))
            self.unpool.append(nn.ConvTranspose1d(k, k, 4, 2, 1) if i > 0 else nn.Identity())
            c = k
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, n_ch, 5, padding=2))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, cls):
        e, h, skips = self.cond(t, cls), self.inp(x), []
        for blocks, pool in zip(self.down, self.pool):
            for b in blocks:
                h = b(h, e)
            skips.append(h)
            h = pool(h)
        for b in self.mid:
            h = b(h, e)
        for blocks, unpool in zip(self.up, self.unpool):
            h = torch.cat([h, skips.pop()], 1)
            for b in blocks:
                h = b(h, e)
            h = unpool(h)
        return self.out(h)


class ToyMLP(nn.Module):
    """Five linear layers, 256 ReLU units, as in the toy experiment of Li & He (2025)."""

    def __init__(self, D, width=256, layers=5):
        super().__init__()
        dims = [D + 32] + [width] * (layers - 1)
        self.net = nn.Sequential(*[m for i in range(layers - 1) for m in (nn.Linear(dims[i], dims[i + 1]), nn.ReLU())],
                                 nn.Linear(width, D))

    def forward(self, x, t, cls=None):
        return self.net(torch.cat([x, time_embedding(t, 32)], 1))


def build(arch):
    """'unet', 'patchP' (P = patch length in samples, width 256) or 'patchPwW' (width W)."""
    if arch == "unet":
        return UNet1D()
    patch, _, width = arch.removeprefix("patch").partition("w")
    return PatchTransformer(int(patch), dim=int(width or 256))
