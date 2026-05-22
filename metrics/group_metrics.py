"""Subgroup-fairness style metrics: worst-group AUROC and subgroup AUROC gap.

These are *baseline* shortcut-reliance proxies (Sagawa et al. 2020; Larrazabal et al. 2020).
They measure end-task disparity rather than internal mechanism — but they're the standard
benchmark for what shortcut reliance does to performance. SAS will need to track these
to validate itself (research question Q1).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC that returns NaN when only one class is present (caller decides what to do)."""
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def per_group_auroc(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> dict[int, float]:
    """AUROC computed within each unique group value."""
    out = {}
    for g in np.unique(groups):
        mask = groups == g
        out[int(g)] = _safe_auroc(y_true[mask], scores[mask])
    return out


def worst_group_auroc(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> float:
    per_g = per_group_auroc(y_true, scores, groups)
    vals = [v for v in per_g.values() if not np.isnan(v)]
    return float(min(vals)) if vals else float("nan")


def subgroup_gap(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> float:
    """Difference between best-group and worst-group AUROC. Larger = more disparity."""
    per_g = per_group_auroc(y_true, scores, groups)
    vals = [v for v in per_g.values() if not np.isnan(v)]
    if not vals:
        return float("nan")
    return float(max(vals) - min(vals))


def overall_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return _safe_auroc(y_true, scores)
