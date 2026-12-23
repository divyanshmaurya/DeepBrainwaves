import numpy as np
import torch

from eegdiff.diffusion import T_MAX, T_MIN, to_v
from eegdiff.width_theory import direction_cost, excess_loss, patch_covariance


def test_no_loss_when_everything_fits_and_noise_ratio_rule():
    lam = np.r_[np.full(30, 2.0), np.zeros(70)]
    for t in ("x", "eps", "v"):
        assert excess_loss(lam, 100, t) == 0
    assert excess_loss(lam, 30, "x") == 0  # clean prediction needs only the signal directions
    z = np.zeros(400)  # pure noise prediction: the loss depends on width / dimension only
    assert np.isclose(excess_loss(z[:200], 150, "eps"), excess_loss(z, 300, "eps"))


def test_cost_matches_simulation():
    """Leaving a direction out (output 0) against the best linear output, through the training-loss conversion."""
    g, n = torch.Generator().manual_seed(0), 2_000_000
    lam = 0.5
    t = T_MIN + (T_MAX - T_MIN) * torch.rand(n, generator=g, dtype=torch.float64)
    a, s = torch.cos(torch.pi / 2 * t), torch.sin(torch.pi / 2 * t)
    x, e = (torch.randn(n, generator=g, dtype=torch.float64) for _ in range(2))
    x = x * lam ** 0.5
    xt, d = a * x + s * e, a * a * lam + s * s
    best = {"x": a * lam / d * xt, "eps": s / d * xt, "v": a * s * (1 - lam) / d * xt}
    for k, out in best.items():
        loss = lambda o: ((to_v(o, xt, a, s, k) - (a * e - s * x)) ** 2).mean()
        assert np.isclose(float(loss(torch.zeros(n)) - loss(out)), direction_cost([lam], k)[0], rtol=0.02)


def test_patch_covariance_matches_numpy():
    X = np.random.default_rng(0).normal(size=(300, 3, 8)).astype(np.float32)
    P = np.concatenate([X[:, :, :4].reshape(300, -1), X[:, :, 4:].reshape(300, -1)])
    assert np.allclose(patch_covariance(X, 4), P.T @ P / 600)
