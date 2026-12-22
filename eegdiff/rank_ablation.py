"""Population reduced-rank regression for a Gaussian diffusion target at fixed time."""
import numpy as np

from .bands import occupancy
from .config import BANDS, N_TIMES
from .diffusion import T_MAX, T_MIN


def band_variances():
    """Yield the two E5 covariance scalings for each band in the shared eigenbasis."""
    for scale in ("unit_in_band", "unit_average"):
        for band, hz in BANDS.items():
            k = round(N_TIMES * occupancy(hz))
            variance = np.zeros(N_TIMES)
            variance[:k] = 1 if scale == "unit_in_band" else N_TIMES / k
            yield scale, band, variance


def oracle_terms(variance, a, s, target):
    """Return the Bayes raw-target gain and excess v-loss from omitting each direction.

    Work in the eigenbasis of the clean covariance. After whitening the noisy input, the
    population regression matrix is diagonal. Its squared singular values, scaled to the shared
    v-loss, are the costs returned here. A rank-r predictor keeps the r largest costs.
    """
    noisy_variance = a**2 * variance + s**2
    if target == "x":
        cross_covariance, scale = a * variance, 1 / s
    elif target == "eps":
        cross_covariance, scale = s, 1 / a
    elif target == "v":
        cross_covariance, scale = a * s * (1 - variance), 1
    else:
        raise ValueError(target)
    gain = cross_covariance / noisy_variance
    cost = (scale * cross_covariance)**2 / noisy_variance
    return gain, cost


def excess_at_ranks(cost, ranks):
    """Return the per-coordinate excess for each rank along the last axis."""
    ordered = np.sort(cost, axis=-1)
    prefix = np.cumsum(np.concatenate((np.zeros_like(ordered[..., :1]), ordered), axis=-1), axis=-1)
    dim = cost.shape[-1]
    return prefix[..., dim - np.asarray(ranks)] / dim


def ddim_gain(variance, target, rank, steps):
    """Coordinate gains from initial noise to final output for an E5 predictor."""
    if not 0 <= rank <= len(variance) or steps < 1:
        raise ValueError("rank must be within the ambient dimension and steps must be positive")
    angles = np.pi / 2 * np.linspace(T_MAX, T_MIN, steps)
    signal, noise = np.cos(angles), np.sin(angles)
    transfer = np.ones_like(variance, dtype=np.float64)
    for i, (a, s) in enumerate(zip(signal, noise)):
        _, cost = oracle_terms(variance, a, s, target)
        omitted = np.argsort(cost, kind="stable")[:len(variance) - rank]
        clean_gain = a * variance / (a**2 * variance + s**2)
        clean_gain[omitted] = {"x": 0, "eps": 1 / a, "v": a}[target]
        if i + 1 < steps:
            eps_gain = (1 - a * clean_gain) / s
            transfer *= signal[i + 1] * clean_gain + noise[i + 1] * eps_gain
    return transfer * clean_gain
