"""E5: write exact Gaussian rank-ablation results and a paired Monte Carlo check to CSV."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.integrate import quad_vec  # noqa: E402

from eegdiff.bands import occupancy  # noqa: E402
from eegdiff.config import BANDS, N_TIMES, RESULTS, TARGETS  # noqa: E402
from eegdiff.diffusion import T_MAX, T_MIN, coeffs, to_v  # noqa: E402
from eegdiff.rank_ablation import excess_at_ranks, oracle_terms  # noqa: E402

RANKS = (32, 64, 128, 256, 384, N_TIMES)
SEEDS = (0, 1, 2)
MC_DRAWS = 4096


def expected_excess(variance, target, ranks):
    """Average the optimal excess loss over the repository's uniform training time."""
    def loss(t):
        angle = np.pi / 2 * t
        _, cost = oracle_terms(variance, np.cos(angle), np.sin(angle), target)
        return excess_at_ranks(cost, ranks)

    integral, _ = quad_vec(loss, T_MIN, T_MAX, epsabs=1e-10, epsrel=1e-10)
    return integral / (T_MAX - T_MIN)


def midpoint_check(variance, target, ranks, pairs):
    """Estimate excess using the production conversion at t=0.5 on independent noisy draws."""
    a, s = coeffs(torch.tensor([0.5], dtype=torch.float64), 2)
    gain, cost = oracle_terms(variance, a.item(), s.item(), target)
    order = np.argsort(cost, kind="stable")
    gain = torch.from_numpy(gain)
    std = torch.from_numpy(np.sqrt(variance))
    estimates = []
    for standard_signal, eps in pairs:
        xt = a * (std * standard_signal) + s * eps
        oracle = to_v(gain * xt, xt, a, s, target)
        zero_output = to_v(torch.zeros_like(xt), xt, a, s, target)
        # Each retained coordinate matches the oracle. Measure the error on the omitted ones.
        by_direction = (zero_output - oracle).square().mean(dim=0).numpy()
        prefix = np.concatenate(([0.0], np.cumsum(by_direction[order])))
        estimates.append(prefix[len(variance) - np.asarray(ranks)] / len(variance))
    exact = excess_at_ranks(cost, ranks)
    return exact, np.array(estimates)


def rows():
    pairs = []
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        signal, noise = torch.randn(2, MC_DRAWS, N_TIMES, generator=rng, dtype=torch.float64)
        pairs.append((signal, noise))
    for scale in ("unit_in_band", "unit_average"):
        for band, hz in BANDS.items():
            k = round(N_TIMES * occupancy(hz))
            variance = np.zeros(N_TIMES)
            variance[:k] = 1 if scale == "unit_in_band" else N_TIMES / k
            for target in TARGETS:
                exact = expected_excess(variance, target, RANKS)
                midpoint, estimates = midpoint_check(variance, target, RANKS, pairs)
                for i, rank in enumerate(RANKS):
                    yield dict(scale=scale, band=band, band_dimension=k, rank=rank, target=target,
                               excess_v_loss=exact[i], midpoint_excess=midpoint[i],
                               **{f"midpoint_seed_{seed}": estimates[j, i] for j, seed in enumerate(SEEDS)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=RESULTS / "e5_rank_ablation.csv")
    args = ap.parse_args()
    torch.set_num_threads(2)
    records = list(rows())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: format(value, ".12g") if isinstance(value, float) else value
                          for key, value in record.items()} for record in records)
    print(f"{args.out} ({len(records)} conditions)")
