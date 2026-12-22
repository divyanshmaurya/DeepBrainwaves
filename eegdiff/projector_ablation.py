"""DDIM leakage bounds for tied rank-r velocity optima on a Gaussian subspace."""
import numpy as np

from .diffusion import T_MAX, T_MIN


def ddim_factors(steps):
    """Return the terminal clean gain and intermediate corrected/omitted gains."""
    if steps < 2:
        raise ValueError("the projector comparison requires at least two evaluations")
    angles = np.pi / 2 * np.linspace(T_MAX, T_MIN, steps)
    noise = np.sin(angles)
    return np.cos(angles[-1]), noise[1:] / noise[:-1], np.cos(np.diff(angles))


def leakage_bounds(m, rank, terminal, corrected, omitted):
    """Bound total leaked energy over all time-varying rank-r orthogonal projectors."""
    surviving = m - rank
    fraction = min(rank, surviving) / surviving
    fixed = surviving * (terminal * omitted.prod())**2
    lower = fixed * ((corrected / omitted).prod()**2)**fraction
    return lower, fixed


def projector_schedule(m, rank, corrected, omitted, policy):
    """Return the coordinate projectors' diagonal masks at each DDIM evaluation."""
    if not 0 < rank < m:
        raise ValueError("rank must be positive and below the out-of-band dimension")
    if policy not in ("fixed", "last_switch", "balanced"):
        raise ValueError(policy)
    surviving = m - rank
    masks = np.zeros((len(corrected) + 1, m), dtype=bool)
    masks[-1, surviving:] = True
    if policy == "fixed":
        masks[:-1] = masks[-1]
    elif policy == "last_switch":
        masks[:-1, :rank] = True
    else:
        budget = min(rank, surviving)
        attenuation = np.log(omitted / corrected)
        cumulative = np.zeros(surviving)
        # Intermediate diagonal maps commute. Assign the strongest corrections first
        # to the least attenuated final survivors, then put each mask back at its time.
        for step in np.argsort(-attenuation, kind="stable"):
            selected = np.argsort(cumulative, kind="stable")[:budget]
            masks[step, selected] = True
            cumulative[selected] += attenuation[step]
        masks[:-1, surviving:surviving + rank - budget] = True
    return masks


def output_gain(masks, terminal, corrected, omitted):
    """Map initial out-of-band coordinates to final sampled coordinates."""
    intermediate = np.where(masks[:-1], corrected[:, None], omitted[:, None])
    return terminal * intermediate.prod(axis=0) * ~masks[-1]
