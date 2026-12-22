"""PhysioNet EEG Motor Movement/Imagery: download, epoching, subject-level splits.

Left/right-fist trials, executed (runs 3, 7, 11) and imagined (4, 8, 12). In these runs T1 = left fist and
T2 = right fist. Raw files are deleted as soon as their trials are extracted.
"""
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .alignment import align_per_subject
from .bands import project
from .config import BANDS, CHANNELS, DATA, N_TIMES, SFREQ

URL = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/S{s:03d}/S{s:03d}R{r:02d}.edf"
RUNS = (3, 4, 7, 8, 11, 12)
ARTEFACT = 10.0  # drop trials whose aligned 4-40 Hz signal exceeds 10 standard deviations


def _load_run(s, r):
    import mne
    mne.set_log_level("ERROR")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / f"S{s:03d}R{r:02d}.edf"
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(URL.format(s=s, r=r), path)
                break
            except OSError:
                if attempt == 3:
                    raise
        raw = mne.io.read_raw_edf(path, preload=True)
    if raw.info["sfreq"] != 160:  # a few subjects were recorded at 128 Hz with different timing
        return None
    mne.datasets.eegbci.standardize(raw)
    raw.pick(CHANNELS).reorder_channels(CHANNELS)
    # Wide filter only; the exact band limits are applied per experiment by bands.project.
    raw.filter(1.0, 45.0, method="iir", iir_params=dict(order=4, ftype="butter"))
    events, ids = mne.events_from_annotations(raw, event_id={"T1": 0, "T2": 1})
    raw, events = raw.resample(SFREQ, events=events)
    sig = raw.get_data() * 1e6
    X, y = [], []
    for start, _, lab in events:
        seg = sig[:, start:start + N_TIMES]
        if seg.shape[1] == N_TIMES:
            X.append(seg)
            y.append(lab)
    return np.array(X, np.float32), np.array(y), np.full(len(y), r)


def _load_subject(s):
    parts = [_load_run(s, r) for r in RUNS]
    if any(p is None for p in parts):
        return s, None
    return s, [np.concatenate(a) for a in zip(*parts)]


def preprocess(subjects=range(1, 110), workers=2, path=DATA):
    Xs, ys, ss, rs = [], [], [], []
    with ThreadPoolExecutor(workers) as pool:
        for s, out in pool.map(_load_subject, subjects):
            if out is None:
                print(f"subject {s}: skipped (not 160 Hz)", flush=True)
                continue
            Xs.append(out[0]); ys.append(out[1]); rs.append(out[2]); ss.append(np.full(len(out[1]), s))
            if s % 10 == 0:
                print(f"subject {s} done", flush=True)
    X, y, subject, run = map(np.concatenate, (Xs, ys, ss, rs))
    ref = align_per_subject(project(X, BANDS["4-40"]), subject)
    keep = np.abs(ref).max((1, 2)) <= ARTEFACT
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X[keep].astype(np.float16), y=y[keep], subject=subject[keep], run=run[keep])
    print(f"{keep.sum()} trials kept, {(~keep).sum()} dropped as artefacts, "
          f"{len(np.unique(subject[keep]))} subjects -> {path}")


def subject_split(subjects, seed=0):
    """70/15/15 % of subjects. Fixed for every experiment; no subject is in two parts."""
    s = np.random.default_rng(seed).permutation(np.unique(subjects))
    n = round(0.15 * len(s))
    return dict(test=np.sort(s[:n]), val=np.sort(s[n:2 * n]), train=np.sort(s[2 * n:]))


def load_band(band, path=DATA):
    """Band-limit, then align per subject. Returns {part: (X, y)}; channels have unit variance."""
    with np.load(path) as f:
        X, y, subject = f["X"].astype(np.float32), f["y"], f["subject"]
    out = {}
    for part, subs in subject_split(subject).items():
        m = np.isin(subject, subs)
        out[part] = (align_per_subject(project(X[m], BANDS[band]), subject[m]), y[m].astype(np.int64))
    return out
