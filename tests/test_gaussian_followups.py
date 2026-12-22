import numpy as np
import pytest
import torch

from eegdiff.bands import occupancy, patch_spectrum, project
from eegdiff.config import BANDS, N_TIMES, TARGETS
from eegdiff.diffusion import coeffs, sample
from eegdiff.rank_ablation import ddim_gain, oracle_terms


class RankLimitedOracle(torch.nn.Module):
    def __init__(self, variance, target, rank):
        super().__init__()
        self.variance = variance
        self.target = target
        self.rank = rank

    def forward(self, x, t, cls=None):
        a, s = coeffs(t[:1].double(), 2)
        gain, cost = oracle_terms(self.variance, a.item(), s.item(), self.target)
        gain[np.argsort(cost, kind="stable")[:len(gain) - self.rank]] = 0
        return x * torch.as_tensor(gain, dtype=x.dtype, device=x.device)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("rank", [128, N_TIMES])
@pytest.mark.parametrize("steps", [5, 50])
@pytest.mark.parametrize("signal_dim, signal_variance", [(42, 1), (178, 512 / 178), (290, 512 / 290)])
def test_ddim_gain_matches_production_sampler(target, rank, steps, signal_dim, signal_variance):
    variance = np.zeros(N_TIMES)
    variance[:signal_dim] = signal_variance
    model = RankLimitedOracle(variance, target, rank)
    shape, seed = (4, N_TIMES), 271
    original = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    expected = original.numpy() * ddim_gain(variance, target, rank, steps)
    actual = sample(model, shape, None, target, steps, seed).numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("band", BANDS.values(), ids=BANDS)
@pytest.mark.parametrize("length", [4, 16, 32])
def test_patch_spectrum_matches_fft_projector(band, length):
    indices = np.arange(173, 173 + length)
    block = project(np.eye(N_TIMES)[indices], band)[:, indices].astype(np.float64)
    expected = np.linalg.eigvalsh(block)[::-1]
    actual = patch_spectrum(length, band)
    np.testing.assert_allclose(actual, expected, atol=2e-8)
    np.testing.assert_allclose(actual.sum(), length * occupancy(band), atol=1e-12)
