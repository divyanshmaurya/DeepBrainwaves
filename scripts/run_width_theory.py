"""E10: predict the trained transformers' losses from patch covariance and token width alone (no fitted numbers).

Usage: python scripts/run_width_theory.py      (needs data/physionet.npz and results/runs)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eegdiff.data import load_band  # noqa: E402
from eegdiff.width_theory import excess_loss, patch_covariance  # noqa: E402

CONFIGS = [("patch4", 4, 256, "4-40"), ("patch16", 16, 256, "4-40"), ("patch32", 32, 256, "4-40"),
           ("patch32w512", 32, 512, "4-40"), ("patch32w768", 32, 768, "4-40"),
           ("patch32", 32, 256, "8-30"), ("patch32", 32, 256, "8-13")]

eig = {}
with open(ROOT / "results/e10_width_theory.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["arch", "band", "patch", "width", "target", "numbers_per_patch", "directions_99", "predicted_excess", "measured_loss"])
    for arch, patch, width, band in CONFIGS:
        if (patch, band) not in eig:
            eig[patch, band] = np.linalg.eigvalsh(patch_covariance(load_band(band)["train"][0], patch))[::-1]
        lam = eig[patch, band]
        d99 = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.99)) + 1
        for t in ("x", "eps", "v"):
            m = np.mean([json.loads((ROOT / f"results/runs/{arch}_{band}_{t}_s{s}.json").read_text())["curve"][-1]["val"] for s in range(3)])
            row = [arch, band, patch, width, t, len(lam), d99, round(excess_loss(lam, width, t), 5), round(float(m), 5)]
            w.writerow(row)
            print(*row, sep="\t")
