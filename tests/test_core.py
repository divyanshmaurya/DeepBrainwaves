import numpy as np
import pytest
import torch

from eegdiff.alignment import align_per_subject
from eegdiff.bands import band_mask, occupancy, out_of_band_fraction, project
from eegdiff.config import BANDS, TARGETS
from eegdiff.data import subject_split
from eegdiff.diffusion import T_MAX, T_MIN, coeffs, sample, to_v, v_loss
from eegdiff.metrics import detectability, evaluate, spectral_distance
from eegdiff.models import build

rng = np.random.default_rng(0)


@pytest.mark.parametrize("target", TARGETS)
def test_perfect_output_converts_to_v(target):
    x0, eps = torch.randn(64, 3, 16, dtype=torch.float64), torch.randn(64, 3, 16, dtype=torch.float64)
    t = torch.linspace(T_MIN, T_MAX, 64, dtype=torch.float64)
    a, s = coeffs(t, 3)
    v = a * eps - s * x0
    out = {"x": x0, "eps": eps, "v": v}[target]
    assert torch.allclose(to_v(out, a * x0 + s * eps, a, s, target), v, atol=1e-9)
    assert min(a.min(), s.min()) >= 0.05 - 1e-9


class Oracle(torch.nn.Module):
    """Optimal denoiser for x0 ~ N(0, S^2 I), expressed in each prediction space."""

    def __init__(self, target, S):
        super().__init__()
        self.target, self.S = target, S

    def forward(self, x, t, cls=None):
        a, s = coeffs(t, x.ndim)
        x0 = a * self.S ** 2 / (a ** 2 * self.S ** 2 + s ** 2) * x
        eps = (x - a * x0) / s
        return {"x": x0, "eps": eps, "v": a * eps - s * x0}[self.target]


def test_sampler_recovers_gaussian_and_targets_agree():
    out = [sample(Oracle(t, 0.5), (4000, 8), None, t, steps=200) for t in TARGETS]
    assert abs(out[0].std() - 0.5) < 0.03
    assert torch.allclose(out[0], out[1], atol=1e-3) and torch.allclose(out[0], out[2], atol=1e-3)


def test_oracle_loss_is_equal_across_targets():
    x0, t, eps = 0.5 * torch.randn(512, 8), torch.linspace(T_MIN, T_MAX, 512), torch.randn(512, 8)
    losses = [float(v_loss(Oracle(k, 0.5), x0, None, k, t, eps)) for k in TARGETS]
    assert max(losses) - min(losses) < 1e-4


@pytest.mark.parametrize("band", BANDS.values(), ids=BANDS)
def test_projection_is_exact_and_dimension_is_known(band):
    X = rng.standard_normal((6, 22, 512))
    P = project(X, band)
    assert out_of_band_fraction(P, band) < 1e-10
    assert np.allclose(project(P, band), P, atol=1e-5)
    assert np.linalg.matrix_rank(project(np.eye(512), band), tol=1e-3) == round(512 * occupancy(band))
    assert abs(out_of_band_fraction(rng.standard_normal((50, 22, 512)), band) - (1 - occupancy(band))) < 0.01


def test_alignment_whitens_and_keeps_the_band():
    A, s = rng.standard_normal((22, 22)), np.repeat([1, 2], 20)
    X = align_per_subject(project(A @ rng.standard_normal((40, 22, 512)), BANDS["8-13"]), s)
    for k in (1, 2):
        cov = np.einsum("nct,ndt->cd", X[s == k], X[s == k]) / (20 * 512)
        assert np.allclose(cov, np.eye(22), atol=1e-3)
    assert out_of_band_fraction(X, BANDS["8-13"]) < 1e-8


def test_subject_split_is_disjoint_complete_and_fixed():
    s = np.repeat(np.arange(1, 106), 3)
    a, b = subject_split(s), subject_split(s)
    parts = [set(a[k]) for k in ("train", "val", "test")]
    assert sum(map(len, parts)) == 105 == len(set.union(*parts))
    assert all((a[k] == b[k]).all() for k in a)


def test_width_suffix():
    assert build("patch32").inp.out_features == 256 and build("patch32w512").inp.out_features == 512


@pytest.mark.parametrize("arch", ["patch4", "patch16", "patch32", "unet"])
def test_models_keep_shape_and_use_time_and_class(arch):
    torch.manual_seed(0)
    m, x = build(arch), torch.randn(2, 22, 512)
    for p in m.parameters():  # undo zero init so conditioning can have an effect
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.02)
    t, c = torch.tensor([0.3, 0.3]), torch.tensor([0, 0])
    y = m(x, t, c)
    assert y.shape == x.shape
    assert not torch.allclose(y, m(x, t + 0.4, c)) and not torch.allclose(y, m(x, t, 1 - c))
    assert 2e6 < sum(p.numel() for p in m.parameters()) < 8e6


def test_patches_do_not_mix_time_and_channels():
    m = build("patch16")
    x = torch.arange(22 * 512.).view(1, 22, 512)
    h = x.view(1, 22, 32, 16).permute(0, 2, 1, 3).flatten(2)
    assert torch.equal(h[0, 3].view(22, 16), x[0, :, 48:64])
    assert torch.equal(h.view(1, 32, 22, 16).permute(0, 2, 1, 3).reshape(1, 22, 512), x)
    assert m(x, torch.tensor([0.5]), torch.tensor([0])).abs().sum() == 0  # zero-initialised output


def test_metrics_separate_good_from_bad_samples():
    band = BANDS["8-30"]
    make = lambda n: project(rng.standard_normal((n, 22, 512)), band)
    real, same, scaled = make(300), make(300), 1.5 * make(300)
    assert spectral_distance(same, real, band) < 0.05 < spectral_distance(scaled, real, band)
    assert detectability(same, real, band) < 0.6 and detectability(scaled, real, band) > 0.95
    y = np.arange(300) % 2
    noisy = evaluate(same + 0.5 * rng.standard_normal(same.shape), y, real, y, make(300), band)
    assert noisy["oob"] > 0.2 and band_mask(band).sum() == 89


def test_decoding_accuracy_finds_class_signal_and_ignores_scale():
    from eegdiff.metrics import decoding_accuracy
    rng = np.random.default_rng(0)
    t = np.arange(512) / 128

    def trials(n, scale=1.0):
        y = np.arange(n) % 2
        X = rng.normal(size=(n, 22, 512))
        X[:, 7] += 2 * (y == 0)[:, None] * np.sin(2 * np.pi * 12 * t)   # 12 Hz rhythm at C3 for class 0
        X[:, 11] += 2 * (y == 1)[:, None] * np.sin(2 * np.pi * 12 * t)  # and at C4 for class 1
        return (scale * X).astype(np.float32), y

    (Xa, ya), (Xb, yb) = trials(200, scale=50.0), trials(200)
    assert decoding_accuracy(Xa, ya, Xb, yb) > 0.95
    assert abs(decoding_accuracy(Xa, rng.permutation(ya), Xb, yb) - 0.5) < 0.15
