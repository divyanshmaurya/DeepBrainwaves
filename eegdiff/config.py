"""Shared constants: channel list, sampling rate, trial window, bands and targets."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "physionet.npz"
RESULTS = ROOT / "results"

CHANNELS = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
SFREQ, N_TIMES = 128, 512                      # 4 s after the cue
BANDS = {"4-40": (4.0, 40.0), "8-30": (8.0, 30.0), "8-13": (8.0, 13.0)}
TARGETS = ("x", "eps", "v")
