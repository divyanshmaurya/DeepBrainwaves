"""Population reduced-rank regression for a Gaussian diffusion target at fixed time."""
import numpy as np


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
