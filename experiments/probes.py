"""Linear probes on frozen embeddings.

Two probe types:
  - ``LinearProbe``: single-task multinomial logistic regression
  - ``MultiLabelProbe``: 14-pathology multi-label (one-vs-rest LR per pathology)

We use sklearn LogisticRegression for both because:
  - convex objective ⇒ stable, deterministic at fixed seed
  - standard practice for FM probing (Tschandl et al., medical FM benchmark)
  - sub-second training on cached embeddings

Outputs include both *predicted scores* (for SAS / AUROC) and *predicted labels*
(for accuracy and worst-group accuracy).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass
class ProbeOutputs:
    train_scores: np.ndarray   # (N_train, K) for multiclass; (N_train,) for binary
    val_scores: np.ndarray
    test_scores: np.ndarray
    train_pred: np.ndarray     # argmax / threshold predictions
    val_pred: np.ndarray
    test_pred: np.ndarray


class LinearProbe:
    """Multinomial / binary logistic regression probe with class-balanced weighting."""

    def __init__(self, C: float = 1.0, max_iter: int = 2000, seed: int = 0,
                 standardize: bool = True, class_weight: str | None = "balanced"):
        self.C = C
        self.max_iter = max_iter
        self.seed = seed
        self.standardize = standardize
        self.class_weight = class_weight
        self._scaler: StandardScaler | None = None
        self._clf: LogisticRegression | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.standardize:
            self._scaler = StandardScaler().fit(X)
            X = self._scaler.transform(X)
        self._clf = LogisticRegression(
            C=self.C, max_iter=self.max_iter, random_state=self.seed,
            class_weight=self.class_weight, solver="lbfgs",
        )
        self._clf.fit(X, y)

    def _xfm(self, X: np.ndarray) -> np.ndarray:
        return self._scaler.transform(X) if self._scaler is not None else X

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(self._xfm(X))

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        """For binary tasks, returns a (N,) score (positive class probability or logit).
        For multiclass, returns (N, K) probability vector.
        """
        proba = self.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict(self._xfm(X))

    def fit_predict_all(self, X_tr, y_tr, X_va, X_te) -> ProbeOutputs:
        self.fit(X_tr, y_tr)
        return ProbeOutputs(
            train_scores=self.decision_scores(X_tr),
            val_scores=self.decision_scores(X_va),
            test_scores=self.decision_scores(X_te),
            train_pred=self.predict(X_tr),
            val_pred=self.predict(X_va),
            test_pred=self.predict(X_te),
        )


class MultiLabelProbe:
    """K independent binary logistic-regression heads, one per label."""

    def __init__(self, K: int, C: float = 1.0, max_iter: int = 2000, seed: int = 0,
                 standardize: bool = True, class_weight: str | None = "balanced"):
        self.K = K
        self.probes = [
            LinearProbe(C=C, max_iter=max_iter, seed=seed + k,
                        standardize=standardize, class_weight=class_weight)
            for k in range(K)
        ]

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        if Y.shape[1] != self.K:
            raise ValueError(f"Expected Y with {self.K} columns, got {Y.shape}")
        for k, p in enumerate(self.probes):
            yk = Y[:, k]
            # Skip degenerate columns (no positives or no negatives)
            if np.unique(yk).size < 2:
                p._clf = None
                continue
            p.fit(X, yk)

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((X.shape[0], self.K), dtype=np.float64)
        for k, p in enumerate(self.probes):
            if p._clf is None:
                out[:, k] = np.nan
                continue
            out[:, k] = p.decision_scores(X)
        return out

    def predict(self, X: np.ndarray, thresh: float = 0.5) -> np.ndarray:
        return (self.decision_scores(X) >= thresh).astype(np.int64)

    def fit_predict_all(self, X_tr, Y_tr, X_va, X_te) -> ProbeOutputs:
        self.fit(X_tr, Y_tr)
        return ProbeOutputs(
            train_scores=self.decision_scores(X_tr),
            val_scores=self.decision_scores(X_va),
            test_scores=self.decision_scores(X_te),
            train_pred=self.predict(X_tr),
            val_pred=self.predict(X_va),
            test_pred=self.predict(X_te),
        )
