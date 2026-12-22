"""Euclidean alignment (He & Wu, 2020).

Each subject's trials are multiplied by R^{-1/2}, R = the subject's mean spatial covariance, so every
subject has identity mean covariance. It uses no labels and never mixes subjects.
"""
import numpy as np


def align(X):
    X = X.astype(np.float64)
    R = np.einsum("nct,ndt->cd", X, X) / (len(X) * X.shape[-1])
    w, V = np.linalg.eigh(R)
    w = np.maximum(w, 1e-10 * w.max())
    return np.einsum("cd,ndt->nct", (V / np.sqrt(w)) @ V.T, X).astype(np.float32)


def align_per_subject(X, subject):
    out = np.empty_like(X, dtype=np.float32)
    for s in np.unique(subject):
        out[subject == s] = align(X[subject == s])
    return out
