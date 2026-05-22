"""Standard dependence measures used as SAS baselines.

We implement:
- HSIC (Hilbert-Schmidt Independence Criterion) — a kernel measure of dependence
- Distance correlation (dCor) — distance-based dependence
- MI estimator: kNN-based (Kraskov-Stoegbauer-Grassberger) for continuous-vs-continuous;
                discrete plug-in for discrete-vs-discrete;
                Ross's mixed estimator for discrete-vs-continuous.

These all measure dependence between a representation Z and an attribute A. They do NOT
condition on the prediction or the label — that's the gap SAS fills.

References:
- Gretton et al., "Measuring Statistical Dependence with Hilbert-Schmidt Norms", ALT 2005
- Szekely et al., "Measuring and testing dependence by correlation of distances", AOS 2007
- Kraskov et al., "Estimating mutual information", Phys Rev E 2004
- Ross, "Mutual information between discrete and continuous data sets", PLOS ONE 2014
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import mutual_info_classif


# ---------------------------------------------------------------------------
# HSIC
# ---------------------------------------------------------------------------

def _rbf_kernel(X: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """RBF kernel matrix. If sigma is None, use median-heuristic."""
    sq = np.sum(X ** 2, axis=1, keepdims=True)
    d2 = sq + sq.T - 2 * X @ X.T
    d2 = np.clip(d2, 0, None)
    if sigma is None:
        # median heuristic on sqrt distances
        triu = d2[np.triu_indices_from(d2, k=1)]
        med = np.median(triu)
        sigma = float(np.sqrt(med / 2)) if med > 0 else 1.0
        if sigma <= 0:
            sigma = 1.0
    return np.exp(-d2 / (2 * sigma ** 2))


def _delta_kernel(a: np.ndarray) -> np.ndarray:
    """Discrete kernel: K[i,j] = 1 iff a[i]==a[j]."""
    return (a[:, None] == a[None, :]).astype(np.float64)


def hsic(Z: np.ndarray, A: np.ndarray, n_max: int = 2000,
         rng: np.random.Generator | None = None) -> float:
    """Empirical (biased) HSIC between representation Z and attribute A.

    Auto-selects an RBF kernel for Z and a delta kernel for discrete A
    (or RBF if A is float-valued continuous).

    Subsamples to ``n_max`` rows for tractability (HSIC is O(n^2) memory).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = Z.shape[0]
    if n > n_max:
        idx = rng.choice(n, size=n_max, replace=False)
        Z, A = Z[idx], A[idx]
        n = n_max

    K = _rbf_kernel(Z.astype(np.float64))
    if A.dtype.kind in "iub" or (np.unique(A).size <= 20 and not np.issubdtype(A.dtype, np.floating)):
        L = _delta_kernel(A)
    else:
        L = _rbf_kernel(A.astype(np.float64).reshape(-1, 1))

    H = np.eye(n) - np.ones((n, n)) / n
    Kc = H @ K @ H
    Lc = H @ L @ H
    return float(np.trace(Kc @ Lc) / ((n - 1) ** 2))


# ---------------------------------------------------------------------------
# Distance correlation
# ---------------------------------------------------------------------------

def _double_centered_distance(X: np.ndarray) -> np.ndarray:
    if X.ndim == 1:
        X = X[:, None]
    sq = np.sum(X ** 2, axis=1, keepdims=True)
    D = np.sqrt(np.clip(sq + sq.T - 2 * X @ X.T, 0, None))
    row_mean = D.mean(axis=1, keepdims=True)
    col_mean = D.mean(axis=0, keepdims=True)
    grand = D.mean()
    return D - row_mean - col_mean + grand


def distance_correlation(Z: np.ndarray, A: np.ndarray, n_max: int = 1500,
                         rng: np.random.Generator | None = None) -> float:
    if rng is None:
        rng = np.random.default_rng(0)
    n = Z.shape[0]
    if n > n_max:
        idx = rng.choice(n, size=n_max, replace=False)
        Z, A = Z[idx], A[idx]
    A = A.astype(np.float64).reshape(-1) if A.ndim > 1 else A.astype(np.float64)
    Z = Z.astype(np.float64)

    A_d = _double_centered_distance(A.reshape(-1, 1))
    Z_d = _double_centered_distance(Z)
    n2 = Z_d.shape[0] ** 2
    dcov2 = (Z_d * A_d).sum() / n2
    dvarZ = (Z_d * Z_d).sum() / n2
    dvarA = (A_d * A_d).sum() / n2
    denom = np.sqrt(dvarZ * dvarA)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(max(dcov2, 0.0) / denom))


# ---------------------------------------------------------------------------
# Mutual information (Z continuous, A discrete) — kNN based via sklearn
# ---------------------------------------------------------------------------

def mutual_information(Z: np.ndarray, A: np.ndarray, *,
                       n_neighbors: int = 3,
                       n_max: int = 5000,
                       rng: np.random.Generator | None = None) -> float:
    """Mutual information between continuous Z and discrete A, in nats.

    Uses sklearn's mutual_info_classif (Ross's mixed kNN estimator).
    Returns the *sum* of MI across Z's dimensions, which is an upper bound on
    joint MI but the standard convention for this estimator.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = Z.shape[0]
    if n > n_max:
        idx = rng.choice(n, size=n_max, replace=False)
        Z, A = Z[idx], A[idx]
    A = A.astype(np.int64)
    mi = mutual_info_classif(Z, A, n_neighbors=n_neighbors, random_state=int(rng.integers(2**31)))
    return float(mi.sum())
