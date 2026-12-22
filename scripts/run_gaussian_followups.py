"""E6 and E7: evaluate exact DDIM output and local patch geometry on CPU."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from eegdiff.bands import occupancy, patch_spectrum  # noqa: E402
from eegdiff.config import BANDS, N_TIMES, RESULTS, TARGETS  # noqa: E402
from eegdiff.rank_ablation import band_variances, ddim_gain  # noqa: E402


def sampling_rows():
    for scale, band, variance in band_variances():
        in_band = variance > 0
        reference_energy = variance.sum()
        reference_std = np.sqrt(variance[in_band])
        for rank in (128, N_TIMES):
            for steps in (5, 10, 25, 50):
                for target in TARGETS:
                    std = np.abs(ddim_gain(variance, target, rank, steps))
                    inband = np.square(std[in_band] - reference_std).sum() / reference_energy
                    leakage_energy = np.square(std[~in_band]).sum()
                    leakage = leakage_energy / reference_energy
                    yield dict(scale=scale, band=band, rank=rank, steps=steps, target=target,
                               relative_w2_sq=inband + leakage, inband_w2_sq=inband,
                               oob_energy_relative=leakage, oob_fraction=leakage_energy / np.square(std).sum())


def geometry_rows():
    for band, hz in BANDS.items():
        k = round(N_TIMES * occupancy(hz))
        for length in (4, 16, 32):
            eigenvalues = patch_spectrum(length, hz)
            power = eigenvalues / eigenvalues.sum()
            yield dict(band=band, band_dimension=k, patch_length=length, exact_rank=min(k, length),
                       effective_rank_fraction=1 / (np.square(power).sum() * length),
                       rank_for_99pct=int(np.searchsorted(np.cumsum(power), 0.99) + 1),
                       half_rank_residual=power[length // 2:].sum())
    for length in (4, 16, 32):
        yield dict(band="white", band_dimension=N_TIMES, patch_length=length, exact_rank=length,
                   effective_rank_fraction=1., rank_for_99pct=length, half_rank_residual=0.5)


def write(path, records):
    records = list(records)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: format(value, ".12g") if isinstance(value, float) else value
                          for key, value in record.items()} for record in records)
    print(f"{path} ({len(records)} conditions)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "e6_sampling.csv", sampling_rows())
    write(args.out / "e7_patch_geometry.csv", geometry_rows())
