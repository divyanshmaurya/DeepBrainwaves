"""How much v-loss must a patch transformer lose because its last layer is narrower than its output?

The last layer maps a token of `width` numbers to a patch of P x channels numbers, so the output always lies in
one fixed subspace of at most `width` dimensions, at every noise level and however the layers before it behave.
For patches with covariance S we compute the loss of the best such subspace. Everything is diagonal in the
eigenbasis of S, where a direction with variance lam that is left out costs the energy of its optimal output:

    clean      a^2 lam^2 / (a^2 lam + s^2) / s^2          (divided by s^2: conversion to velocity)
    noise      s^2       / (a^2 lam + s^2) / a^2
    velocity   a^2 s^2 (1 - lam)^2 / (a^2 lam + s^2)

This treats patches as Gaussian and denoises each one on its own. Nothing is fitted to the trained models.
"""
import numpy as np

from .diffusion import T_MAX, T_MIN


def patch_covariance(X, patch):
    """Covariance of flattened patches (channels x patch) for trials X (n, channels, times)."""
    n, c, t = X.shape
    C, m = np.zeros((c * patch, c * patch)), 0
    for i in range(0, n, 256):
        P = X[i:i + 256].reshape(-1, c, t // patch, patch).transpose(0, 2, 1, 3).reshape(-1, c * patch).astype(np.float64)
        C += P.T @ P
        m += len(P)
    return C / m


def direction_cost(lam, target, n_t=4000):
    """Time-averaged v-loss from leaving out a direction of variance lam."""
    th = np.pi / 2 * (T_MIN + (T_MAX - T_MIN) * (np.arange(n_t) + 0.5) / n_t)
    a2, s2 = np.cos(th)[:, None] ** 2, np.sin(th)[:, None] ** 2
    lam = np.clip(np.asarray(lam, float), 0, None)[None]
    top = {"x": a2 * lam ** 2 / s2, "eps": s2 / a2, "v": a2 * s2 * (1 - lam) ** 2}[target]
    return (top / (a2 * lam + s2)).mean(0)


def excess_loss(lam, width, target):
    """Smallest extra v-loss per output number when only `width` directions can be produced."""
    cost = np.sort(direction_cost(lam, target))
    return cost[:max(len(cost) - width, 0)].sum() / len(cost)
