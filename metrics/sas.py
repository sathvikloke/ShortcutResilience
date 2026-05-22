"""Shortcut Attribution Score (SAS).

The methodological contribution of SHORTCUT-MED.

Motivation
----------
Standard dependence measures (HSIC, dCor, MI) measure I(Z; A) for a
representation Z and attribute A. High values flag that Z encodes A,
but they do NOT tell us whether the *prediction* relies on A.
A model can encode A in Z and still ignore A in the prediction head h(Z).
Conversely, a model can use a feature that legitimately correlates with A
(e.g., age does correlate with cardiomegaly), and any A-dependence measure
will flag this — but it isn't a "shortcut".

SAS solves both by (1) measuring dependence on the *prediction logits* not the
representation, and (2) subtracting an explainable-by-prior baseline so
clinically-justified A-correlation isn't penalized.

Definition
----------
For frozen encoder phi, classifier head h, target Y, attribute A:

    SAS(phi, h ; A, Y) =  D( h(phi(X)) ; A | Y )  -  D_useful( P(Y|A) )

where:
- D(P; A | Y) is conditional dependence of the prediction on A given the
  *true* label Y.  This is what we want: A-information used by the model
  beyond what Y already carries.
- D_useful is a "fair" baseline: how much A-Y correlation is justified by
  external clinical knowledge or marginal label statistics.

Estimators implemented
----------------------
1. SAS-CMI  : conditional mutual information I(h(phi(X)) ; A | Y), estimated
              via stratification by Y and an MI estimator on each stratum.
2. SAS-CHSIC: conditional HSIC, computed with the same stratification.
3. SAS-CF  : counterfactual differential — change in prediction logits when
              A is intervened on via nearest-neighbor matching with Y fixed.

The 'calibration-aware' part: the I_useful baseline can be configured via
``baseline_kind``:
- 'marginal'  : use the marginal A-Y dependence on data, set baseline = D(Y; A)
                so any signal explainable by *true Y* is subtracted out
- 'oracle'    : pass an explicit clinical prior P_clin(Y|A) (rarely available)
- 'none'      : no subtraction (compares directly to MI/HSIC baselines)

We report SAS-CMI as the headline number. The other variants are for ablation.

References
----------
- Belghazi et al., "MINE: Mutual Information Neural Estimation", ICML 2018
- Williams & Beer, "Nonnegative decomposition of multivariate information", 2010
- Tian et al., "Conditional independence testing", JASA 2024 (general framing)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import mutual_info_classif

from .dependence import hsic, mutual_information


@dataclass
class SASResult:
    score: float
    raw_dep: float                  # the raw conditional dependence D(.;A|Y)
    baseline: float                 # subtracted baseline (the "useful" part)
    method: str                     # which estimator
    per_y_dep: dict[int, float]     # dependence per Y value (for diagnostics)
    n_per_y: dict[int, int]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _safe_logits(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert P(Y=1|X) probabilities to logits, clipped for stability."""
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def _conditional_mi_stratified(
    pred_signal: np.ndarray,    # shape (N,) or (N, K) — prediction logits/scores
    A: np.ndarray,              # shape (N,) — discrete attribute
    Y: np.ndarray,              # shape (N,) — discrete label
    *,
    n_neighbors: int = 3,
    min_per_stratum: int = 30,
    rng: np.random.Generator | None = None,
) -> tuple[float, dict[int, float], dict[int, int]]:
    """E_y [ MI(pred_signal ; A | Y=y) ], averaged over Y values.

    A stratum is skipped if it has fewer than ``min_per_stratum`` samples or only
    one A value (MI is undefined). The expectation is taken w.r.t. retained-stratum
    weight P(Y=y).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if pred_signal.ndim == 1:
        pred_signal = pred_signal.reshape(-1, 1)
    A = A.astype(np.int64)
    Y = Y.astype(np.int64)

    per_y: dict[int, float] = {}
    n_per_y: dict[int, int] = {}
    weights: list[float] = []
    vals: list[float] = []
    for y_val in np.unique(Y):
        mask = Y == y_val
        n_y = int(mask.sum())
        n_per_y[int(y_val)] = n_y
        if n_y < min_per_stratum or np.unique(A[mask]).size < 2:
            continue
        seed = int(rng.integers(2**31))
        mi = mutual_info_classif(
            pred_signal[mask], A[mask],
            n_neighbors=min(n_neighbors, max(1, n_y - 2)),
            random_state=seed,
        ).sum()
        per_y[int(y_val)] = float(mi)
        vals.append(float(mi))
        weights.append(n_y)

    if not vals:
        return float("nan"), per_y, n_per_y

    # Weight by P(Y=y) restricted to retained strata
    w = np.asarray(weights, dtype=np.float64)
    w /= w.sum()
    return float(np.dot(w, np.asarray(vals))), per_y, n_per_y


def _conditional_hsic_stratified(
    Z: np.ndarray, A: np.ndarray, Y: np.ndarray,
    *, min_per_stratum: int = 30, rng: np.random.Generator | None = None,
) -> tuple[float, dict[int, float], dict[int, int]]:
    if rng is None:
        rng = np.random.default_rng(0)
    per_y, n_per_y = {}, {}
    vals, weights = [], []
    for y_val in np.unique(Y):
        mask = Y == y_val
        n_y = int(mask.sum())
        n_per_y[int(y_val)] = n_y
        if n_y < min_per_stratum or np.unique(A[mask]).size < 2:
            continue
        h = hsic(Z[mask], A[mask], rng=rng)
        per_y[int(y_val)] = float(h)
        vals.append(float(h))
        weights.append(n_y)
    if not vals:
        return float("nan"), per_y, n_per_y
    w = np.asarray(weights, dtype=np.float64)
    w /= w.sum()
    return float(np.dot(w, np.asarray(vals))), per_y, n_per_y


def _baseline_useful(Y: np.ndarray, A: np.ndarray, kind: str = "marginal",
                     oracle_p_y_given_a: np.ndarray | None = None,
                     rng: np.random.Generator | None = None) -> float:
    """Compute the 'fair' shortcut baseline that should NOT be flagged as a shortcut.

    'marginal': empirical I(Y;A) — any A-Y dependence in the data is justified.
    'oracle' : 0 (the only thing legitimate is whatever clinical priors say).
               Caller can subclass / extend if a real prior is available.
    'none'   : 0 (no subtraction).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if kind == "none":
        return 0.0
    if kind == "marginal":
        # I(Y;A) for discrete Y, A using plug-in estimator
        Y = Y.astype(np.int64); A = A.astype(np.int64)
        n = Y.size
        if n == 0:
            return 0.0
        ys = np.unique(Y); a_s = np.unique(A)
        if ys.size < 2 or a_s.size < 2:
            return 0.0
        # Joint table
        joint = np.zeros((ys.size, a_s.size), dtype=np.float64)
        for i, y in enumerate(ys):
            for j, a in enumerate(a_s):
                joint[i, j] = ((Y == y) & (A == a)).sum()
        joint /= n
        py = joint.sum(axis=1, keepdims=True)
        pa = joint.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_term = np.where(joint > 0, np.log(joint / (py @ pa)), 0.0)
        return float((joint * log_term).sum())
    if kind == "oracle":
        # Use an explicit prior P_clin(Y|A) to set what a 'fair' model would do, and
        # subtract the MI between THAT distribution and A. (Caller-supplied.)
        if oracle_p_y_given_a is None:
            return 0.0
        p_y_given_a = oracle_p_y_given_a  # shape (Y_card, A_card)
        a_freq = np.bincount(A.astype(np.int64)) / A.size
        # marginal P(Y) under prior
        p_y = (p_y_given_a * a_freq[None, :]).sum(axis=1)
        joint = p_y_given_a * a_freq[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            log_term = np.where(joint > 0,
                                np.log(joint / (p_y[:, None] * a_freq[None, :] + 1e-30)),
                                0.0)
        return float((joint * log_term).sum())
    raise ValueError(f"Unknown baseline kind: {kind}")


def sas_cmi(
    pred_signal: np.ndarray,    # logits / probabilities / scores per sample (N, K) or (N,)
    A: np.ndarray,              # discrete attribute (N,)
    Y: np.ndarray,              # discrete label (N,)
    *,
    baseline_kind: str = "none",
    oracle_p_y_given_a: np.ndarray | None = None,
    n_neighbors: int = 3,
    min_per_stratum: int = 30,
    rng: np.random.Generator | None = None,
) -> SASResult:
    """SAS via conditional mutual information.

    SAS-CMI = E_y [ I(pred_signal ; A | Y=y) ]

    Why the default baseline is 'none' here (not 'marginal'):
    Conditioning on Y inside the CMI estimator already removes A-Y correlation that's
    explained by the true label. Subtracting MI(Y;A) again would double-correct.
    The 'marginal' / 'oracle' baseline modes are useful for the *unconditional* MI/HSIC
    variants (sas_chsic_unconditional, etc.) where the user wants to subtract a
    'fair' amount of dependence — see ``sas_chsic`` for that case.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    raw, per_y, n_per_y = _conditional_mi_stratified(
        pred_signal, A, Y,
        n_neighbors=n_neighbors, min_per_stratum=min_per_stratum, rng=rng,
    )
    base = _baseline_useful(Y, A, kind=baseline_kind,
                            oracle_p_y_given_a=oracle_p_y_given_a, rng=rng)
    score = raw - base
    return SASResult(
        score=float(score), raw_dep=float(raw), baseline=float(base),
        method="SAS-CMI", per_y_dep=per_y, n_per_y=n_per_y,
    )


def sas_chsic(
    Z: np.ndarray,              # representation (N, D) — for HSIC variant we use representation
    A: np.ndarray, Y: np.ndarray,
    *,
    baseline_kind: str = "marginal",
    rng: np.random.Generator | None = None,
    min_per_stratum: int = 30,
) -> SASResult:
    rng = rng if rng is not None else np.random.default_rng(0)
    raw, per_y, n_per_y = _conditional_hsic_stratified(
        Z, A, Y, min_per_stratum=min_per_stratum, rng=rng,
    )
    # baseline for HSIC version: HSIC of Y vs A as a one-hot proxy
    if baseline_kind == "marginal":
        base = float(hsic(Y.reshape(-1, 1).astype(np.float64), A, rng=rng))
    else:
        base = 0.0
    return SASResult(
        score=float(raw - base), raw_dep=float(raw), baseline=float(base),
        method="SAS-CHSIC", per_y_dep=per_y, n_per_y=n_per_y,
    )


def sas_mi_calibrated(
    pred_signal: np.ndarray,    # logits/scores (N,) or (N, K)
    A: np.ndarray, Y: np.ndarray,
    *,
    baseline_kind: str = "marginal",
    oracle_p_y_given_a: np.ndarray | None = None,
    n_neighbors: int = 3,
    n_max: int = 5000,
    rng: np.random.Generator | None = None,
) -> SASResult:
    """Calibration-aware unconditional MI variant.

    SAS-MI = I(pred_signal ; A) - I_useful(Y, A)

    This is the variant where the calibration-aware baseline subtraction is essential:
    plain I(pred ; A) flags any A-pred dependence, but if Y and A are correlated for
    legitimate reasons, an honest model that uses only Y will *also* show I(pred;A) > 0.
    Subtracting I(Y;A) (under 'marginal') corrects for this.

    Use this when you want the calibration-aware framing without the per-stratum
    sample-size demands of conditional MI.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    if pred_signal.ndim == 1:
        pred_signal = pred_signal.reshape(-1, 1)
    raw = mutual_information(pred_signal, A.astype(np.int64),
                             n_neighbors=n_neighbors, n_max=n_max, rng=rng)
    base = _baseline_useful(Y, A, kind=baseline_kind,
                            oracle_p_y_given_a=oracle_p_y_given_a, rng=rng)
    return SASResult(
        score=float(raw - base), raw_dep=float(raw), baseline=float(base),
        method="SAS-MI", per_y_dep={}, n_per_y={},
    )


def sas_counterfactual(
    Z: np.ndarray,              # representation, used for matching
    pred_signal: np.ndarray,    # logits or scores (N,) or (N, K)
    A: np.ndarray, Y: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    k_match: int = 5,
) -> SASResult:
    """Counterfactual variant: average change in prediction when we swap a sample's
    A-counterpart with Y fixed.

    For each sample i with attribute a_i and label y_i, find its k nearest neighbors
    in Z-space among samples with label = y_i and attribute != a_i. Compare logits.
    Larger expected absolute change = stronger reliance on A.

    Returns a *normalized* score in [0, 1] approximately, by dividing by the
    overall logit standard deviation.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    if pred_signal.ndim == 1:
        pred_signal = pred_signal.reshape(-1, 1)
    Y = Y.astype(np.int64); A = A.astype(np.int64)
    n = Z.shape[0]

    # Z-normalize for matching
    Zn = (Z - Z.mean(axis=0, keepdims=True)) / (Z.std(axis=0, keepdims=True) + 1e-8)

    deltas: list[float] = []
    per_y: dict[int, list[float]] = {}
    for i in range(n):
        y_i, a_i = int(Y[i]), int(A[i])
        # candidate set: same Y, different A
        mask = (Y == y_i) & (A != a_i)
        if mask.sum() < 1:
            continue
        cand_idx = np.where(mask)[0]
        # nearest k by L2 in normalized representation
        d = np.linalg.norm(Zn[cand_idx] - Zn[i], axis=1)
        k = min(k_match, cand_idx.size)
        nn = cand_idx[np.argpartition(d, k - 1)[:k]]
        delta = np.linalg.norm(pred_signal[nn].mean(axis=0) - pred_signal[i])
        deltas.append(float(delta))
        per_y.setdefault(y_i, []).append(float(delta))

    if not deltas:
        return SASResult(score=float("nan"), raw_dep=float("nan"), baseline=0.0,
                         method="SAS-CF", per_y_dep={}, n_per_y={})

    overall_std = float(pred_signal.std()) + 1e-8
    raw = float(np.mean(deltas) / overall_std)
    return SASResult(
        score=raw, raw_dep=raw, baseline=0.0, method="SAS-CF",
        per_y_dep={k: float(np.mean(v)) for k, v in per_y.items()},
        n_per_y={k: len(v) for k, v in per_y.items()},
    )
