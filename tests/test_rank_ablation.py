import numpy as np
import pytest

from eegdiff.config import TARGETS
from eegdiff.diffusion import T_MAX, T_MIN
from eegdiff.rank_ablation import excess_at_ranks, oracle_terms
from scripts.run_rank_ablation import expected_excess


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("t", [0.13, 0.5, 0.87])
def test_rank_excess_matches_svd_in_a_rotated_basis(target, t):
    variance = np.array([3.0, 1.0, 0.0, 0.0])
    rng = np.random.default_rng(91)
    basis, _ = np.linalg.qr(rng.standard_normal((len(variance), len(variance))))
    I = np.eye(len(variance))
    a, s = np.cos(np.pi * t / 2), np.sin(np.pi * t / 2)
    # Independent construction: map the joint clean signal and noise to the noisy input and target.
    clean = np.column_stack((basis * np.sqrt(variance), np.zeros_like(I)))
    noise = np.column_stack((np.zeros_like(I), I))
    noisy = a * clean + s * noise
    raw = {"x": clean, "eps": noise, "v": a * noise - s * clean}[target]
    scale = {"x": -1 / s, "eps": 1 / a, "v": 1}[target]
    chol = np.linalg.cholesky(noisy @ noisy.T)
    singular = np.linalg.svd(scale * np.linalg.solve(chol, noisy @ raw.T), compute_uv=False)
    ranks = np.arange(len(variance) + 1)
    reference = [np.square(singular[rank:]).sum() / len(variance) for rank in ranks]
    _, cost = oracle_terms(variance, a, s, target)
    np.testing.assert_allclose(excess_at_ranks(cost, ranks), reference, atol=1e-13)


def test_uniform_time_integral_matches_closed_form_for_unit_inband_clean_target():
    variance = np.array([1.0, 1.0, 0.0, 0.0])

    # The cost of each missed active direction is cot(pi * t / 2)^2.
    def antiderivative(t):
        return -2 / np.pi / np.tan(np.pi * t / 2) - t

    mean = (antiderivative(T_MAX) - antiderivative(T_MIN)) / (T_MAX - T_MIN)
    np.testing.assert_allclose(
        expected_excess(variance, "x", (0, 1, 2, 4)), mean * np.array([0.5, 0.25, 0, 0])
    )
