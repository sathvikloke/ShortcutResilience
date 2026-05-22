"""Counterfactual matching protocols for SAS validation (Q3).

Question (Q3 in the blueprint):
    Do high-SAS models show measurable prediction changes on counterfactual
    test slices where the attribute is changed but the underlying clinical
    content is matched?

Why this matters beyond SAS-CMI:
    SAS-CMI is a statistical-information measure. A reviewer asking "but does
    the model *causally* depend on A?" wants to see that flipping A while
    holding everything else fixed actually changes the prediction. Counter-
    factual matching gives that evidence — *if* the matching is done with
    features independent of the audited model.

Three matching strategies (with strict separation from the audited representation):

1. ``MatchingByMetadata``: match samples on a set of metadata features (e.g.
    age, sex, body site for HAM10000). Each sample's counterfactual is its
    nearest neighbor on metadata that has the same Y but different A. *Most
    defensible* — uses no model output at all.

2. ``MatchingByExternalEncoder``: match in the embedding of a *different*
    foundation model (e.g., audit BiomedCLIP using DINOv2 embeddings as
    matching features). Uses model output but never the audited one.

3. ``MatchingByPropensityScore``: match on a propensity P(A=1 | features)
    estimated from the metadata + external encoder features. The standard
    causal-inference approach.

Each strategy returns a counterfactual outcome that the audit can use:

    SAS-Counterfactual-Validated(model, A, Y) =
        E_i [ |h(φ(x_i)) - h(φ(x_match(i)))| ]   where x_match has same Y but A flipped.

Tests in tests/test_counterfactual.py validate that:
- On a synthetic where the model truly uses A: SAS-CF is large
- On a synthetic where the model uses only Y: SAS-CF is ~0, even with A correlating with Y
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


@dataclass
class CounterfactualResult:
    score: float                # mean absolute prediction change across matched pairs
    n_matched: int              # number of samples that had a valid counterfactual
    per_y_score: dict[int, float]
    per_y_n: dict[int, int]
    method: str                 # which matching strategy was used


# ---------------------------------------------------------------------------
# Base class — defines the protocol; subclasses provide _matching_features
# ---------------------------------------------------------------------------

class CounterfactualMatcher(ABC):
    """Base class for counterfactual matching protocols.

    Implementations differ only in how they construct the matching feature
    matrix. The matching itself (NN with constraints on Y and A) is shared.
    """
    method: str = "base"

    @abstractmethod
    def matching_features(
        self, *, embeddings: np.ndarray, metadata: dict[str, np.ndarray] | None,
    ) -> np.ndarray:
        """Return a (N, F) feature matrix used for nearest-neighbor matching.

        Implementations MUST NOT use the audited model's output (logits, scores,
        etc.) when computing this — that would create a circular validation.
        """

    def find_counterfactuals(
        self, *,
        embeddings: np.ndarray,         # the audited representation (for caller's pred)
        a: np.ndarray,                  # discrete attribute, shape (N,)
        y: np.ndarray,                  # discrete label, shape (N,)
        metadata: dict[str, np.ndarray] | None = None,
        k: int = 5,
        max_features_dim: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """For each sample i, return (matched_idx, valid_mask) arrays.

        matched_idx[i] = index of the chosen counterfactual neighbor.
            We pick the mean over k nearest neighbors satisfying:
                Y[neighbor] == Y[i]  AND  A[neighbor] != A[i]
        valid_mask[i] = True iff at least one valid neighbor exists.
        For invalid samples, matched_idx[i] is set to i (self) — caller masks them out.

        We use ``embeddings`` only for shape; subclasses produce their own features.
        """
        feats = self.matching_features(embeddings=embeddings, metadata=metadata)
        # PCA-style cap on feature dimensionality to make NN tractable on large data
        if feats.shape[1] > max_features_dim:
            from sklearn.decomposition import PCA
            feats = PCA(n_components=max_features_dim, random_state=0).fit_transform(feats)
        # Standardize
        feats = StandardScaler().fit_transform(feats)

        N = len(y)
        a = a.astype(np.int64); y = y.astype(np.int64)
        matched_idx = np.arange(N)   # default: self
        valid_mask = np.zeros(N, dtype=bool)

        # For each (y_val, a_val) cell, build a NN index over the OPPOSITE-A
        # samples sharing Y. We can do this efficiently in a per-stratum loop.
        unique_y = np.unique(y)
        unique_a = np.unique(a)
        if unique_a.size < 2:
            # Can't form counterfactuals if A is constant
            return matched_idx, valid_mask

        for y_val in unique_y:
            for a_val in unique_a:
                # Index for sources (samples with Y=y_val, A=a_val)
                src_mask = (y == y_val) & (a == a_val)
                # Index for targets (same Y, different A)
                tgt_mask = (y == y_val) & (a != a_val)
                if src_mask.sum() == 0 or tgt_mask.sum() == 0:
                    continue
                tgt_indices = np.where(tgt_mask)[0]
                src_indices = np.where(src_mask)[0]

                kk = min(k, tgt_indices.size)
                nn = NearestNeighbors(n_neighbors=kk, n_jobs=1)
                nn.fit(feats[tgt_indices])
                _, neigh = nn.kneighbors(feats[src_indices])
                # Average matched embedding index = pick the closest of the k
                # neighbors for each source.
                # We use the closest neighbor (top-1) to avoid averaging-induced
                # smoothing, but record k for diagnostics.
                for src_pos, src_global in enumerate(src_indices):
                    matched_idx[src_global] = tgt_indices[neigh[src_pos, 0]]
                    valid_mask[src_global] = True
        return matched_idx, valid_mask

    def score(
        self, *,
        embeddings: np.ndarray,
        pred_signal: np.ndarray,        # logits or scores, shape (N,) or (N, K)
        a: np.ndarray, y: np.ndarray,
        metadata: dict[str, np.ndarray] | None = None,
        k: int = 5,
    ) -> CounterfactualResult:
        """Compute the SAS-Counterfactual-Validated score using this matcher."""
        if pred_signal.ndim == 1:
            pred_signal = pred_signal.reshape(-1, 1)
        matched_idx, valid_mask = self.find_counterfactuals(
            embeddings=embeddings, a=a, y=y, metadata=metadata, k=k,
        )
        if valid_mask.sum() == 0:
            return CounterfactualResult(
                score=float("nan"), n_matched=0,
                per_y_score={}, per_y_n={}, method=self.method,
            )
        deltas = np.linalg.norm(
            pred_signal[matched_idx] - pred_signal, axis=1,
        )
        deltas_valid = deltas[valid_mask]
        # Normalize by overall pred std (so score is in comparable units)
        denom = float(pred_signal.std()) + 1e-8

        # Per-Y diagnostics
        per_y, per_y_n = {}, {}
        y_int = y.astype(np.int64)
        for y_val in np.unique(y_int):
            sel = valid_mask & (y_int == y_val)
            if sel.sum() < 5:
                continue
            per_y[int(y_val)] = float(deltas[sel].mean() / denom)
            per_y_n[int(y_val)] = int(sel.sum())

        return CounterfactualResult(
            score=float(deltas_valid.mean() / denom),
            n_matched=int(valid_mask.sum()),
            per_y_score=per_y, per_y_n=per_y_n, method=self.method,
        )


# ---------------------------------------------------------------------------
# Strategy 1: matching by metadata
# ---------------------------------------------------------------------------

class MatchingByMetadata(CounterfactualMatcher):
    """Match on a set of clinical-context metadata features.

    Examples for HAM10000: ``["age_bin", "sex", "localization_id"]``.
    The attribute being audited (e.g. dx_type) MUST NOT be in this list
    (otherwise we'd match on the very thing we're varying).
    """
    method = "metadata"

    def __init__(self, feature_names: list[str], audited_attribute: str | None = None):
        self.feature_names = feature_names
        self.audited_attribute = audited_attribute
        if audited_attribute is not None and audited_attribute in feature_names:
            raise ValueError(
                f"Audited attribute '{audited_attribute}' is in matching feature list. "
                "This creates a circular comparison — remove it from feature_names."
            )

    def matching_features(self, *, embeddings, metadata):
        if metadata is None:
            raise ValueError("MatchingByMetadata requires metadata dict.")
        cols = []
        for name in self.feature_names:
            if name not in metadata:
                raise KeyError(f"Metadata missing required field: {name}")
            cols.append(metadata[name].reshape(-1, 1).astype(np.float64))
        return np.concatenate(cols, axis=1)


# ---------------------------------------------------------------------------
# Strategy 2: matching by external (non-audited) encoder
# ---------------------------------------------------------------------------

class MatchingByExternalEncoder(CounterfactualMatcher):
    """Match in the embedding of a *different* foundation model.

    Caller supplies ``external_embeddings`` aligned to the same sample order as
    the audited ``embeddings``. The audit is for model X; the matching uses
    model Y's embeddings (e.g., audit BiomedCLIP using DINOv2's embeddings).
    """
    method = "external_encoder"

    def __init__(self, external_embeddings: np.ndarray):
        if external_embeddings.ndim != 2:
            raise ValueError("external_embeddings must be 2D (N, D)")
        self.external_embeddings = external_embeddings.astype(np.float64)

    def matching_features(self, *, embeddings, metadata):
        # Sanity: dim 0 should match audited embeddings
        if self.external_embeddings.shape[0] != embeddings.shape[0]:
            raise ValueError(
                f"External embeddings have {self.external_embeddings.shape[0]} rows but "
                f"audited embeddings have {embeddings.shape[0]}. Ordering must match."
            )
        return self.external_embeddings


# ---------------------------------------------------------------------------
# Strategy 3: propensity-score matching
# ---------------------------------------------------------------------------

class MatchingByPropensityScore(CounterfactualMatcher):
    """Match on the propensity score P(A=a* | features), where a* is one
    reference value of A. Standard causal-inference approach: samples with
    similar propensity but different A are pseudo-counterfactuals.

    Only sensibly defined for binary A. Caller should pass non-binary A
    after binarization (e.g., fst_binary not fst_full).
    """
    method = "propensity_score"

    def __init__(self, base_features: np.ndarray, reference_a: int = 1):
        if base_features.ndim != 2:
            raise ValueError("base_features must be 2D")
        self.base_features = base_features.astype(np.float64)
        self.reference_a = reference_a

    def matching_features(self, *, embeddings, metadata):
        # Compute propensity P(A=ref | features) using simple LR.
        # We need access to A here; the base class's find_counterfactuals
        # has it, so we expose it via a side channel.
        return self._propensity.reshape(-1, 1)

    def find_counterfactuals(self, *, embeddings, a, y, metadata=None, k=5,
                             max_features_dim=64):
        # Pre-compute propensity before delegating to base
        a_int = a.astype(np.int64)
        unique_a = np.unique(a_int)
        if unique_a.size != 2:
            raise ValueError(
                f"Propensity-score matching requires binary A; got {unique_a.size} levels"
            )
        # Convert A to binary {0, 1} where 1 is the reference
        a_bin = (a_int == self.reference_a).astype(np.int64)
        # Standardize features for LR stability
        sc = StandardScaler().fit_transform(self.base_features)
        clf = LogisticRegression(max_iter=2000, random_state=0)
        clf.fit(sc, a_bin)
        self._propensity = clf.predict_proba(sc)[:, 1]
        return super().find_counterfactuals(
            embeddings=embeddings, a=a, y=y, metadata=metadata, k=k,
            max_features_dim=max_features_dim,
        )
