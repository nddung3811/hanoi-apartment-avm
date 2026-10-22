"""One registered Round 2 objective-only treatment for log-price regression."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from avm.modeling.features.contracts import FeatureContract
from avm.modeling.models import build_historical_pipeline

BASE_OBJECTIVE = "regression"
TREATMENT_OBJECTIVE = "regression_l1"


def _parameter_diff(
    baseline: Mapping[str, Any], treatment: Mapping[str, Any]
) -> dict[str, tuple[Any, Any]]:
    if baseline.keys() != treatment.keys():
        raise ValueError("d1_model_parameter_key_set_changed")
    return {
        key: (baseline[key], treatment[key])
        for key in baseline
        if not _same_value(baseline[key], treatment[key])
    }


def _same_value(left: Any, right: Any) -> bool:
    if hasattr(left, "get_params") or hasattr(right, "get_params"):
        return False
    if isinstance(left, list | tuple) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            _same_value(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, float) and isinstance(right, float):
        return left == right or (math.isnan(left) and math.isnan(right))
    try:
        result = left == right
        return bool(result)
    except (TypeError, ValueError):
        return False


def _contains_component(value: Any) -> bool:
    if hasattr(value, "get_params"):
        return True
    if isinstance(value, list | tuple):
        return any(_contains_component(item) for item in value)
    return False


def _parameter_view(estimator: Any) -> dict[str, Any]:
    """Keep stable scalar settings, excluding nested estimator objects."""
    return {
        key: value
        for key, value in estimator.get_params(deep=True).items()
        if not _contains_component(value)
    }


def registered_l1_estimator(baseline_estimator: Any) -> Any:
    """Clone the pinned estimator and change its objective alone."""
    baseline_params = baseline_estimator.get_params(deep=True)
    if baseline_params.get("objective") != BASE_OBJECTIVE:
        raise ValueError("d1_baseline_objective_not_regression")
    treatment = clone(baseline_estimator)
    treatment.set_params(objective=TREATMENT_OBJECTIVE)
    diff = _parameter_diff(baseline_params, treatment.get_params(deep=True))
    if diff != {"objective": (BASE_OBJECTIVE, TREATMENT_OBJECTIVE)}:
        raise ValueError("d1_objective_parameter_diff_not_exactly_one")
    return treatment


def registered_l1_pipeline(
    contract: FeatureContract, anchor_payload: dict[str, Any]
) -> tuple[Pipeline, dict[str, tuple[Any, Any]]]:
    """Build the historical pipeline and register only the L1 objective change."""
    baseline = build_historical_pipeline(contract, anchor_payload)
    candidate = clone(baseline)
    if (
        baseline.named_steps["model"].get_params(deep=True).get("objective")
        != BASE_OBJECTIVE
    ):
        raise ValueError("d1_baseline_objective_not_regression")
    candidate.set_params(model__objective=TREATMENT_OBJECTIVE)
    model_diff = _parameter_diff(
        baseline.named_steps["model"].get_params(deep=True),
        candidate.named_steps["model"].get_params(deep=True),
    )
    preprocess_diff = _parameter_diff(
        _parameter_view(baseline.named_steps["preprocess"]),
        _parameter_view(candidate.named_steps["preprocess"]),
    )
    if preprocess_diff:
        raise ValueError("d1_preprocessor_parameter_change_detected")
    diff = {f"model__{key}": value for key, value in model_diff.items()}
    if diff != {"model__objective": (BASE_OBJECTIVE, TREATMENT_OBJECTIVE)}:
        raise ValueError("d1_pipeline_parameter_diff_not_exactly_one")
    return candidate, diff
