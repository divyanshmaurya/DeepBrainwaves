"""Sample-quality metrics.

`oob` is measured on raw samples. Every other metric is computed after projecting samples onto the band, so
it answers a separate question: is the in-band part right once leakage outside the band is removed?
"""
import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .bands import FREQS, band_mask, out_of_band_fraction, project
from .config import BANDS, CHANNELS

C3, C4 = CHANNELS.index("C3"), CHANNELS.index("C4")


def power(X):
    return np.abs(np.fft.rfft(X, axis=-1)) ** 2


def band_power(X, band):
    """Mean power per trial, channel and ~1 Hz bin inside the band."""
    P, idx = power(X), np.where(band_mask(band))[0]
    return np.stack([P[..., b].mean(-1) for b in np.array_split(idx, max(1, len(idx) // 4))], -1)


def spectral_distance(Xs, Xr, band):
    """Mean |log power ratio| over channels and 1 Hz bins."""
    return float(np.abs(np.log(band_power(Xs, band).mean(0) + 1e-9) - np.log(band_power(Xr, band).mean(0) + 1e-9)).mean())


def detectability(Xs, Xr, band, seed=0):
    """Real-vs-generated accuracy of a linear classifier on log band powers and channel covariances (5-fold)."""
    n, rng = min(len(Xs), len(Xr)), np.random.default_rng(seed)
    iu = np.triu_indices(Xs.shape[1])

    def feats(X):
        X = X[rng.choice(len(X), n, replace=False)]
        cov = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
        return np.concatenate([np.log(band_power(X, band) + 1e-9).reshape(n, -1), cov[:, iu[0], iu[1]]], 1)

    F, lab = np.concatenate([feats(Xs), feats(Xr)]), np.r_[np.ones(n), np.zeros(n)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.01))
    order = rng.permutation(2 * n)
    return float(cross_val_score(clf, F[order], lab[order], cv=5).mean())


def lateralization(X, y):
    """Cohen's d (right minus left fist) of log 8-13 Hz power at C4 minus C3."""
    m = (FREQS >= 8) & (FREQS <= 13)
    lp = np.log(power(X[:, [C3, C4]])[..., m].mean(-1) + 1e-9)
    li = lp[:, 1] - lp[:, 0]
    a, b = li[y == 0], li[y == 1]
    return float((b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12))


def decoding_accuracy(Xa, ya, Xb, yb, n_filters=6):
    """Left- versus right-fist accuracy on (Xb, yb) of a standard decoder trained on (Xa, ya).

    Common spatial patterns on 8-30 Hz signals, then linear discriminant analysis on log variances. Every trial
    is scaled to unit power first, so the overall amplitude of generated trials does not matter.
    """
    def cov(X):
        X = project(X, BANDS["8-30"]).astype(np.float64)
        C = np.einsum("nct,ndt->ncd", X, X)
        return C / (np.trace(C, axis1=1, axis2=2)[:, None, None] + 1e-12)

    Ca, Cb = cov(Xa), cov(Xb)
    C0, C1 = Ca[ya == 0].mean(0), Ca[ya == 1].mean(0)
    _, W = eigh(C0, C0 + C1 + 1e-9 * np.eye(len(C0)))
    W = W[:, np.r_[:n_filters // 2, -(n_filters // 2):0]]
    feats = lambda C: np.log(np.einsum("cf,ncd,df->nf", W, C, W) + 1e-12)  # noqa: E731
    return float(LinearDiscriminantAnalysis().fit(feats(Ca), ya).score(feats(Cb), yb))


def _unit(X):
    X = X.reshape(len(X), -1)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def nn_distance(A, B):
    """Median distance from each trial in A to its nearest neighbour in B (amplitude-invariant)."""
    return float(np.median(np.sqrt(np.maximum(2 - 2 * (_unit(A) @ _unit(B).T).max(1), 0))))


def evaluate(Xs, ys, Xr, yr, Xtrain, band):
    """Metrics against real held-out trials (Xr, yr). `decode` trains a decoder on the samples and tests it on
    these real trials. Detectability is the exception: it compares with training trials, because a classifier separates any two groups of *people*, which would hide generation errors."""
    P = project(Xs, band)
    return dict(oob=out_of_band_fraction(Xs, band), variance=float(Xs.var()), inband_variance=float(P.var()),
                spectral=spectral_distance(P, Xr, band), detect=detectability(P, Xtrain, band),
                lat_d=lateralization(P, ys), decode=decoding_accuracy(P, ys, Xr, yr),
                nn_ratio=nn_distance(P, Xtrain) / nn_distance(Xr, Xtrain))
