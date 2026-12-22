"""E8: measure exact sample leakage for equally optimal velocity projectors."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from eegdiff.config import N_TIMES, RESULTS  # noqa: E402
from eegdiff.projector_ablation import ddim_factors, leakage_bounds, output_gain, projector_schedule  # noqa: E402
from eegdiff.rank_ablation import band_variances, ddim_gain  # noqa: E402

RANKS = (32, 64, 128, 192, 256, 384)
STEPS = (5, 10, 25, 50)
POLICIES = ("fixed", "last_switch", "balanced")


def rows():
    for scale, band, variance in band_variances():
        if scale != "unit_in_band":
            continue
        k = np.count_nonzero(variance)
        m = N_TIMES - k
        for rank in (r for r in RANKS if r < m):
            for steps in STEPS:
                terminal, corrected, omitted = ddim_factors(steps)
                lower, upper = leakage_bounds(m, rank, terminal, corrected, omitted)
                inband_error = (terminal * omitted.prod() - 1)**2
                clean_std = ddim_gain(variance, "x", rank, steps)
                clean_error = np.square(np.abs(clean_std[:k]) - 1).mean()
                record = dict(band=band, band_dimension=k, oob_dimension=m, rank=rank, steps=steps,
                              v_loss=(k + 0.5 * (m - rank)) / N_TIMES, inband_w2_sq=inband_error,
                              oob_lower=lower / k, oob_upper=upper / k, clean_w2_sq=clean_error)
                for policy in POLICIES:
                    masks = projector_schedule(m, rank, corrected, omitted, policy)
                    leakage = np.square(output_gain(masks, terminal, corrected, omitted)).sum() / k
                    record[f"oob_{policy}"] = leakage
                    record[f"w2_sq_{policy}"] = inband_error + leakage
                yield record


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=RESULTS / "e8_projector_ablation.csv")
    args = ap.parse_args()
    records = list(rows())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: format(value, ".12g") if isinstance(value, float) else value
                          for key, value in record.items()} for record in records)
    print(f"{args.out} ({len(records)} conditions)")
