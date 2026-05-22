"""Metrics: dependence measures + SAS + group/fairness baselines + counterfactual matching."""
from .dependence import hsic, distance_correlation, mutual_information
from .group_metrics import (
    overall_auroc, per_group_auroc, worst_group_auroc, subgroup_gap,
)
from .sas import sas_cmi, sas_chsic, sas_mi_calibrated, sas_counterfactual, SASResult
from .counterfactual import (
    CounterfactualMatcher, CounterfactualResult,
    MatchingByMetadata, MatchingByExternalEncoder, MatchingByPropensityScore,
)

__all__ = [
    "hsic", "distance_correlation", "mutual_information",
    "overall_auroc", "per_group_auroc", "worst_group_auroc", "subgroup_gap",
    "sas_cmi", "sas_chsic", "sas_mi_calibrated", "sas_counterfactual", "SASResult",
    "CounterfactualMatcher", "CounterfactualResult",
    "MatchingByMetadata", "MatchingByExternalEncoder", "MatchingByPropensityScore",
]
