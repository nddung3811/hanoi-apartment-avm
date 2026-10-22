from __future__ import annotations

from lightgbm import LGBMRegressor

from avm.experiments.round2_l1log_objective import (
    registered_l1_estimator,
    registered_l1_pipeline,
)
from avm.modeling.features.contracts import FeatureContract


def _contract() -> FeatureContract:
    return FeatureContract(
        feature_set="objective-test",
        logical_order=("area_log", "district_missing", "city"),
        numeric_columns=("area_log",),
        categorical_columns=("city",),
        encoded_width=None,
    )


def _anchor_payload() -> dict[str, object]:
    return {
        "model": {
            "config_id": "T00",
            "n_estimators": 500,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "min_child_samples": 10,
            "reg_lambda": 1.0,
            "reg_alpha": 0.0,
            "subsample": 1.0,
            "subsample_freq": 0,
            "colsample_bytree": 1.0,
            "objective": "regression",
            "random_state": 42,
            "n_jobs": 1,
            "deterministic": True,
            "force_col_wise": True,
        }
    }


def test_registered_estimator_changes_only_objective() -> None:
    baseline = LGBMRegressor(
        n_estimators=500,
        num_leaves=31,
        learning_rate=0.05,
        min_child_samples=10,
        reg_lambda=1.0,
        reg_alpha=0.0,
        subsample=1.0,
        subsample_freq=0,
        colsample_bytree=1.0,
        objective="regression",
        random_state=42,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )

    treatment = registered_l1_estimator(baseline)

    assert baseline.objective == "regression"
    assert treatment.objective == "regression_l1"
    baseline_params = baseline.get_params(deep=True)
    treatment_params = treatment.get_params(deep=True)
    assert {
        key for key in baseline_params if baseline_params[key] != treatment_params[key]
    } == {"objective"}


def test_registered_pipeline_changes_only_model_objective() -> None:
    pipeline, diff = registered_l1_pipeline(_contract(), _anchor_payload())

    assert diff == {"model__objective": ("regression", "regression_l1")}
    assert pipeline.named_steps["model"].objective == "regression_l1"
