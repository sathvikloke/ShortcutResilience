"""Audit runner: the function that produces one row of the paper's main results table.

For a given (foundation model, dataset, target task, sensitive attribute), this runs:
  1. Train a linear probe on training-split embeddings
  2. Compute prediction scores on test split
  3. Compute SAS variants + baseline shortcut/fairness metrics
  4. Bootstrap confidence intervals
  5. Return a structured AuditResult
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..metrics import (
    distance_correlation, hsic, mutual_information,
    overall_auroc, sas_chsic, sas_cmi, sas_counterfactual, sas_mi_calibrated,
    subgroup_gap, worst_group_auroc,
)
from ..utils.stats import bootstrap_ci
from .probes import LinearProbe, MultiLabelProbe


@dataclass
class AuditResult:
    fm: str
    dataset: str
    task: str             # e.g. "Cardiomegaly" or "melanoma_vs_nevus"
    attribute: str        # e.g. "sex"
    n_test: int

    # Performance
    auroc: float
    auroc_lo: float
    auroc_hi: float
    worst_group_auroc: float
    subgroup_gap: float

    # SAS variants
    sas_cmi: float
    sas_cmi_lo: float
    sas_cmi_hi: float
    sas_mi_calibrated: float
    sas_mi_raw: float
    sas_mi_baseline: float
    sas_chsic: float
    sas_cf: float

    # Baseline dependence measures (representation-vs-attribute, no Y conditioning)
    hsic_z_a: float
    dcor_z_a: float
    mi_z_a: float

    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ensure_binary(y: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """If scores are 2D (multiclass with K=2), reduce to 1D positive-class score."""
    if scores.ndim == 2 and scores.shape[1] == 2:
        scores = scores[:, 1]
    return y, scores


def run_single_audit(
    fm_name: str,
    dataset_name: str,
    task: str,
    attribute_name: str,
    embeddings: np.ndarray,
    splits: np.ndarray,            # 'train'/'val'/'test' per sample
    y: np.ndarray,                 # binary or multiclass label per sample for this task
    a: np.ndarray,                 # discrete attribute per sample
    *,
    probe_C: float = 1.0,
    n_boot: int = 200,
    seed: int = 0,
    min_train: int = 50,
    min_test: int = 30,
    min_per_stratum: int = 30,
) -> AuditResult:
    """Run one audit cell.

    Notes
    -----
    - For multi-label datasets, the caller picks one pathology and passes its column as ``y``.
    - Samples with attribute = -1 (missing) are dropped.
    - Test-set scores are used for ALL metrics (no leakage).
    - ``min_train`` / ``min_test`` set the minimum split size required to run.
    - ``min_per_stratum`` sets the per-Y-value minimum for conditional MI/HSIC.
      If no stratum meets the threshold, SAS-CMI returns NaN; caller decides what
      to do. Lower for very small or imbalanced datasets at the cost of noisier MI.
    """
    rng = np.random.default_rng(seed)
    n = embeddings.shape[0]
    if y.shape[0] != n or a.shape[0] != n or splits.shape[0] != n:
        raise ValueError("embeddings, splits, y, a must share length")

    valid = (a != -1)
    if y.dtype.kind in "iu" and y.ndim == 1:
        valid &= (y != -1)
    embeddings = embeddings[valid]
    splits = splits[valid]; y = y[valid]; a = a[valid]

    tr = splits == "train"; va = splits == "val"; te = splits == "test"
    if tr.sum() < min_train or te.sum() < min_test:
        raise ValueError(
            f"Not enough samples per split: train={tr.sum()} (min {min_train}), "
            f"test={te.sum()} (min {min_test})"
        )

    Xtr, Xva, Xte = embeddings[tr], embeddings[va], embeddings[te]
    ytr, yte = y[tr], y[te]
    ate = a[te]

    # Train probe
    probe = LinearProbe(C=probe_C, seed=seed)
    out = probe.fit_predict_all(Xtr, ytr, Xva, Xte)
    yte_arr, sc_te = _ensure_binary(yte, out.test_scores)

    # AUROC overall + bootstrap CI. AUROC can return NaN on resamples where one
    # class is missing — filter those out before computing quantiles.
    def _auroc_safe(yt, sc):
        v = overall_auroc(yt, sc)
        return v if np.isfinite(v) else np.nan
    auroc_pt, auroc_lo, auroc_hi = bootstrap_ci(
        _auroc_safe, yte_arr, sc_te, n_boot=n_boot, rng=rng, stratify=yte_arr,
    )

    # Group / fairness baselines
    wg = float(worst_group_auroc(yte_arr, sc_te, ate))
    gap = float(subgroup_gap(yte_arr, sc_te, ate))

    # SAS variants — all on TEST split
    pred_logit = np.log(np.clip(sc_te, 1e-6, 1 - 1e-6) /
                        np.clip(1 - sc_te, 1e-6, 1 - 1e-6))
    sas_cmi_res = sas_cmi(pred_logit, ate, yte_arr, baseline_kind="none",
                          min_per_stratum=min_per_stratum, rng=rng)
    sas_mi_res = sas_mi_calibrated(pred_logit, ate, yte_arr,
                                   baseline_kind="marginal", rng=rng)
    sas_chsic_res = sas_chsic(Xte, ate, yte_arr, baseline_kind="marginal",
                              min_per_stratum=min_per_stratum, rng=rng)
    sas_cf_res = sas_counterfactual(Xte, pred_logit, ate, yte_arr, rng=rng)

    # Bootstrap CI for SAS-CMI — use SUBSAMPLE method, not bootstrap, because
    # kNN-based MI estimators have severe positive bias on with-replacement
    # resamples (duplicate points -> distance=0 -> spuriously high MI).
    def _scoring(p, a_, y_):
        return sas_cmi(p, a_, y_, baseline_kind="none",
                       min_per_stratum=min_per_stratum,
                       rng=np.random.default_rng(0)).score
    sas_cmi_pt, sas_cmi_lo, sas_cmi_hi = bootstrap_ci(
        _scoring, pred_logit, ate, yte_arr, n_boot=n_boot, rng=rng,
        method="subsample", subsample_frac=0.7,
    )

    # Representation-vs-attribute baselines
    h_z_a = float(hsic(Xte, ate, rng=rng))
    d_z_a = float(distance_correlation(Xte, ate, rng=rng))
    mi_z_a = float(mutual_information(Xte, ate, rng=rng))

    return AuditResult(
        fm=fm_name, dataset=dataset_name, task=task, attribute=attribute_name,
        n_test=int(te.sum()),
        auroc=auroc_pt, auroc_lo=auroc_lo, auroc_hi=auroc_hi,
        worst_group_auroc=wg, subgroup_gap=gap,
        sas_cmi=sas_cmi_res.score, sas_cmi_lo=sas_cmi_lo, sas_cmi_hi=sas_cmi_hi,
        sas_mi_calibrated=sas_mi_res.score,
        sas_mi_raw=sas_mi_res.raw_dep, sas_mi_baseline=sas_mi_res.baseline,
        sas_chsic=sas_chsic_res.score, sas_cf=sas_cf_res.score,
        hsic_z_a=h_z_a, dcor_z_a=d_z_a, mi_z_a=mi_z_a,
        extra={"per_y_dep": sas_cmi_res.per_y_dep,
               "n_per_y": sas_cmi_res.n_per_y},
    )


def run_audit_grid(
    audit_jobs: list[dict[str, Any]],
    *,
    probe_C: float = 1.0,
    n_boot: int = 200,
    seed: int = 0,
    verbose: bool = True,
) -> list[AuditResult]:
    """Run a list of audit jobs sequentially.

    Each job is a dict with the args to ``run_single_audit``. We run them in order,
    print progress, and skip any that error out (logging the error to extra).
    """
    import logging
    log = logging.getLogger("shortcut_med.audit")
    results: list[AuditResult] = []
    for i, job in enumerate(audit_jobs):
        if verbose:
            log.info(f"[{i+1}/{len(audit_jobs)}] {job['fm_name']} "
                     f"× {job['dataset_name']} × {job['task']} × {job['attribute_name']}")
        try:
            r = run_single_audit(**job, probe_C=probe_C, n_boot=n_boot, seed=seed)
            results.append(r)
        except Exception as e:
            log.warning(f"  FAILED: {type(e).__name__}: {e}")
    return results
