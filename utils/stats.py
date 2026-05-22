"""Statistical helpers: bootstrap confidence intervals and multiple-testing correction.

We avoid importing higher-level libs (statsmodels) so the project stays lean.
All routines here are implemented from primitives and unit-tested in tests/test_stats.py.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    statistic_fn: Callable[..., float],
    *arrays: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
    stratify: np.ndarray | None = None,
    method: str = "bootstrap",
    subsample_frac: float = 0.5,
) -> tuple[float, float, float]:
    """Compute a (point, lower, upper) percentile CI for ``statistic_fn``.

    Parameters
    ----------
    statistic_fn : Callable
        Function applied to the resampled arrays. Must accept the same number of
        positional args as ``arrays``.
    arrays : np.ndarray
        Arrays to resample together (must share length along axis 0).
    n_boot : int
        Number of resamples.
    alpha : float
        Two-sided coverage = 1 - alpha.
    rng : np.random.Generator | None
        Random generator. Pass one for reproducibility.
    stratify : np.ndarray | None
        If given, resample within each unique stratum (e.g., class label).
    method : {"bootstrap", "subsample"}
        - "bootstrap": classic resampling WITH replacement. Use for smooth statistics
          (mean, AUROC, correlation).
        - "subsample": draw m = subsample_frac * n WITHOUT replacement. Use for
          kNN-based MI estimators where bootstrap duplicates cause severe bias.
    subsample_frac : float
        Fraction for the subsampling variant.

    Returns
    -------
    point, lo, hi : tuple of floats
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = arrays[0].shape[0]
    for a in arrays:
        if a.shape[0] != n:
            raise ValueError("All input arrays must share length on axis 0.")

    point = float(statistic_fn(*arrays))
    boot_stats = np.empty(n_boot, dtype=np.float64)

    if stratify is not None:
        if stratify.shape[0] != n:
            raise ValueError("stratify must share length with arrays.")
        groups = {g: np.where(stratify == g)[0] for g in np.unique(stratify)}
    else:
        groups = None

    if method == "bootstrap":
        for b in range(n_boot):
            if groups is None:
                idx = rng.integers(0, n, size=n)
            else:
                idx = np.concatenate([
                    rng.choice(g_idx, size=g_idx.size, replace=True)
                    for g_idx in groups.values()
                ])
            boot_stats[b] = statistic_fn(*[a[idx] for a in arrays])
    elif method == "subsample":
        # m = subsample_frac * n, but never larger than n-1 (subsampling without
        # replacement). Floor at min(30, n-1) so very small samples still get a CI.
        m = min(max(int(subsample_frac * n), min(30, n - 1)), n - 1)
        for b in range(n_boot):
            if groups is None:
                idx = rng.choice(n, size=m, replace=False)
            else:
                idx_pieces = []
                for g_idx in groups.values():
                    g_n = g_idx.size
                    g_m = min(max(int(subsample_frac * g_n), min(5, g_n - 1)), g_n - 1)
                    if g_m < 1:
                        continue
                    idx_pieces.append(rng.choice(g_idx, size=g_m, replace=False))
                if not idx_pieces:
                    boot_stats[b] = point   # degenerate group sizes; fall back to point
                    continue
                idx = np.concatenate(idx_pieces)
            boot_stats[b] = statistic_fn(*[a[idx] for a in arrays])
    else:
        raise ValueError(f"Unknown method: {method}")

    valid = np.isfinite(boot_stats)
    if valid.sum() < max(10, n_boot // 10):
        # Too few valid resamples — return NaN CI but keep point estimate
        return float(point), float("nan"), float("nan")
    lo = float(np.quantile(boot_stats[valid], alpha / 2))
    hi = float(np.quantile(boot_stats[valid], 1 - alpha / 2))
    return point, lo, hi


def bonferroni_holm(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Bonferroni-Holm step-down correction.

    Returns a boolean array of rejections (True = reject H0) at FWER ``alpha``.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    sorted_p = p[order]
    rejected = np.zeros(n, dtype=bool)
    # Step-down: reject p_(i) iff p_(i) <= alpha / (n - i) AND all earlier rejected
    for i in range(n):
        threshold = alpha / (n - i)
        if sorted_p[i] <= threshold:
            rejected[order[i]] = True
        else:
            break  # step-down: stop on first non-rejection
    return rejected


def kendall_tau(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Kendall's tau-b. Returns (tau, p-value).

    Thin wrapper around scipy.stats.kendalltau so callers don't need to import scipy.
    """
    from scipy.stats import kendalltau
    res = kendalltau(x, y)
    return float(res.statistic), float(res.pvalue)
