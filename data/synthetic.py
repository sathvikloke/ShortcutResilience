"""Synthetic data generators with controlled shortcut structure.

These are not just test fixtures: they are part of the paper's Q1 validation experiment.
We use them to verify SAS recovers known ground-truth shortcut strength as a sanity
check on real-data results.

Three regimes:
- INDEPENDENT  : A ⊥ Y, model only uses Y signal
- SHORTCUT     : model has a learned A-pathway that is or isn't useful for Y
- JUSTIFIED    : A correlates with Y in the population, model uses only Y

All return (Z, pred_logit, A, Y) with shapes:
    Z          : (N, D) representation
    pred_logit : (N,)   prediction logits (or scores)
    A          : (N,)   discrete attribute
    Y          : (N,)   discrete label
"""
from __future__ import annotations

import numpy as np


def gen_independent(n: int = 1500, d: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    Y = rng.integers(0, 2, size=n)
    A = rng.integers(0, 2, size=n)
    Z = rng.normal(size=(n, d)) * 0.5
    Z[:, 0] += 2.0 * Y
    pred_logit = 2.0 * Y + rng.normal(scale=0.5, size=n)
    return Z, pred_logit, A, Y


def gen_shortcut(n: int = 1500, d: int = 16, seed: int = 0,
                 a_y_corr: float = 0.0, model_a_weight: float = 2.0):
    rng = np.random.default_rng(seed)
    Y = rng.integers(0, 2, size=n)
    if a_y_corr > 0:
        A = np.where(rng.uniform(size=n) < a_y_corr, Y, 1 - Y)
    else:
        A = rng.integers(0, 2, size=n)
    Z = rng.normal(size=(n, d)) * 0.5
    Z[:, 0] += 2.0 * Y
    Z[:, 1] += 2.0 * A
    pred_logit = 1.0 * Y + model_a_weight * A + rng.normal(scale=0.5, size=n)
    return Z, pred_logit, A, Y


def gen_justified(n: int = 1500, d: int = 16, seed: int = 0, a_y_corr: float = 0.7):
    rng = np.random.default_rng(seed)
    Y = rng.integers(0, 2, size=n)
    # With probability a_y_corr, copy Y; otherwise sample A independently.
    # a_y_corr=0 -> independence, a_y_corr=1 -> A==Y. This is *not* the same as
    # `1 - Y` which would be anti-correlation.
    A_random = rng.integers(0, 2, size=n)
    A = np.where(rng.uniform(size=n) < a_y_corr, Y, A_random)
    Z = rng.normal(size=(n, d)) * 0.5
    Z[:, 0] += 2.0 * Y
    pred_logit = 2.0 * Y + rng.normal(scale=0.5, size=n)
    return Z, pred_logit, A, Y
