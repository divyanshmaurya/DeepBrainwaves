"""Diffusion with a selectable prediction target and one shared loss.

Forward process (variance preserving, cosine):  x_t = a x0 + s e,  a = cos(pi t/2), s = sin(pi t/2).
The network output is read as x0, e, or v = a e - s x0, converted to v, and the loss is always
|v_hat - v|^2. So the three variants have the same loss, noise levels, network and sampler, and differ
only in what the raw network output means (the "prediction space" of Li & He, 2025, Table 1).

Converting x0- or e-output to v divides by s or a. Time is limited so that both stay >= 0.05; the
conversions are then exact, with no clipping that would favour one target.
"""
import math

import torch

A_S_MIN = 0.05
T_MIN = 2 / math.pi * math.asin(A_S_MIN)
T_MAX = 1 - T_MIN


def coeffs(t, ndim):
    t = t.view(-1, *[1] * (ndim - 1))
    return torch.cos(math.pi / 2 * t), torch.sin(math.pi / 2 * t)


def to_v(out, xt, a, s, target):
    if target == "v":
        return out
    if target == "x":
        return (a * xt - out) / s
    if target == "eps":
        return (out - s * xt) / a
    raise ValueError(target)


def v_loss(model, x0, cls, target, t=None, eps=None):
    t = T_MIN + (T_MAX - T_MIN) * torch.rand(len(x0), device=x0.device) if t is None else t
    eps = torch.randn_like(x0) if eps is None else eps
    a, s = coeffs(t, x0.ndim)
    xt = a * x0 + s * eps
    out = model(xt, t, cls).float()
    return ((to_v(out, xt, a, s, target) - (a * eps - s * x0)) ** 2).mean()


@torch.no_grad()
def sample(model, shape, cls, target, steps=50, seed=0, device="cpu"):
    """Deterministic DDIM on a uniform time grid. `steps` = number of network evaluations."""
    g = torch.Generator().manual_seed(seed)  # CPU generator: same starting noise on every machine
    x = torch.randn(shape, generator=g).to(device)
    ts = torch.linspace(T_MAX, T_MIN, steps, device=device)
    for i, t in enumerate(ts):
        tb = t.expand(shape[0])
        a, s = coeffs(tb, x.ndim)
        v = to_v(model(x, tb, cls).float(), x, a, s, target)
        x0, eps = a * x - s * v, s * x + a * v
        if i + 1 < steps:
            a, s = coeffs(ts[i + 1].expand(shape[0]), x.ndim)
            x = a * x0 + s * eps
    return x0
