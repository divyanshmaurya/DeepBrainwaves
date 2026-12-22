"""Exact band-limiting with an FFT mask.

A trial limited to [lo, hi] Hz lies exactly in a known linear subspace of the 512-sample space, so the
dimension of the data's support is an experimental knob: `occupancy` = subspace dimension / 512.
"""
import numpy as np

from .config import N_TIMES, SFREQ

FREQS = np.fft.rfftfreq(N_TIMES, 1 / SFREQ)


def band_mask(band):
    return (FREQS >= band[0]) & (FREQS <= band[1])


def occupancy(band):
    return 2 * band_mask(band).sum() / N_TIMES  # each interior rfft bin has a sine and a cosine


def project(X, band):
    """Orthogonal projection of (..., 512) signals onto the band."""
    X, mask = np.asarray(X), band_mask(band)
    out = np.empty(X.shape, np.float32)
    for i in range(0, len(X), 256):  # in chunks: float64 spectra of the full dataset would need several GB
        F = np.fft.rfft(X[i:i + 256].astype(np.float64), axis=-1)
        out[i:i + 256] = np.fft.irfft(F * mask, n=N_TIMES, axis=-1)
    return out


def out_of_band_fraction(X, band):
    """Share of signal energy outside the band (0 for real data by construction)."""
    X = np.asarray(X, dtype=np.float64)
    total = (X ** 2).sum()
    return float(((X - project(X, band)) ** 2).sum() / total)
