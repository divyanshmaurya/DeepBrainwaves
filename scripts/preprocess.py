"""Download PhysioNet EEGMMIDB (about 1.7 GB streamed, not kept) and write data/physionet.npz (about 0.2 GB)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eegdiff.data import preprocess  # noqa: E402

if __name__ == "__main__":
    preprocess()
