import numpy as np
import pytest
import torch

from eegdiff.diffusion import T_MAX, T_MIN, coeffs, sample, v_loss
from eegdiff.projector_ablation import ddim_factors, leakage_bounds, output_gain, projector_schedule


class ProjectorVelocity(torch.nn.Module):
    def __init__(self, signal_dim, masks):
        super().__init__()
        self.signal_dim = signal_dim
        self.register_buffer("masks", torch.from_numpy(masks))
        self.register_buffer("times", torch.linspace(T_MAX, T_MIN, len(masks)))

    def forward(self, x, t, cls=None):
        nearest = (t[:, None] - self.times).abs().argmin(dim=1)
        a, s = coeffs(t, x.ndim)
        inside, outside = torch.split(x, (self.signal_dim, self.masks.shape[1]), dim=1)
        return torch.cat((torch.zeros_like(inside), (a / s) * outside * self.masks[nearest]), dim=1)


@pytest.mark.parametrize("policy", ["fixed", "last_switch", "balanced"])
@pytest.mark.parametrize("rank", [2, 5])
def test_projector_matches_production_sampler_and_has_optimal_training_loss(policy, rank):
    k, m, steps = 3, 8, 10
    terminal, corrected, omitted = ddim_factors(steps)
    masks = projector_schedule(m, rank, corrected, omitted, policy)
    assert np.all(masks.sum(axis=1) == rank)
    model = ProjectorVelocity(k, masks)
    seed, shape = 41, (8, k + m)
    starting = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    gain = np.concatenate((np.full(k, terminal * omitted.prod()), output_gain(masks, terminal, corrected, omitted)))
    np.testing.assert_allclose(sample(model, shape, None, "v", steps=steps, seed=seed),
                               starting.numpy() * gain, atol=2e-6)

    # Deterministic paired probes with exact covariance and zero clean-noise cross covariance.
    dim = k + m
    basis = torch.eye(dim) * np.sqrt(2 * dim)
    eps = torch.cat((torch.zeros_like(basis), basis))
    basis[:, k:] = 0
    x0 = torch.cat((basis, torch.zeros_like(basis)))
    for time in model.times:
        times = time.expand(len(x0))
        a, _ = coeffs(times[:1], 2)
        risk = (k + (m - rank) * a.item()**2) / dim
        assert float(v_loss(model, x0, None, "v", t=times, eps=eps)) == pytest.approx(risk, abs=2e-7)


@pytest.mark.parametrize("m, rank", [(8, 2), (8, 4), (9, 5)])
def test_leakage_envelope_includes_noncommuting_projectors(m, rank):
    terminal, corrected, omitted = ddim_factors(5)
    lower, upper = leakage_bounds(m, rank, terminal, corrected, omitted)
    rng = np.random.default_rng(143)
    identity = np.eye(m)
    for _ in range(10):
        orthogonal, _ = np.linalg.qr(rng.normal(size=(5, m, rank)))
        projectors = orthogonal @ orthogonal.transpose(0, 2, 1)
        transfer = identity
        for p, q, b in zip(projectors[:-1], corrected, omitted):
            transfer = (b * identity + (q - b) * p) @ transfer
        gain = terminal * (identity - projectors[-1]) @ transfer
        leakage = np.square(gain).sum()
        assert lower <= leakage <= upper

    energies = {}
    for policy in ("fixed", "last_switch", "balanced"):
        masks = projector_schedule(m, rank, corrected, omitted, policy)
        energies[policy] = np.square(output_gain(masks, terminal, corrected, omitted)).sum()
        assert lower - 1e-12 <= energies[policy] <= upper + 1e-12
    assert energies["fixed"] == pytest.approx(upper)
    if 2 * rank >= m:
        assert energies["last_switch"] == pytest.approx(lower)
        assert energies["balanced"] == pytest.approx(lower)
