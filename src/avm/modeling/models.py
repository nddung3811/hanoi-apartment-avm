"""Exact locked LightGBM model construction and log-target prediction."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.pipeline import Pipeline

from avm.modeling.features.contracts import FeatureContract
from avm.modeling.preprocessing import build_historical_preprocessor


def model_config(anchor_payload: dict[str, Any]) -> dict[str, Any]:
    section = anchor_payload.get("model")
    if not isinstance(section, dict) or section.get("config_id") != "T00":
        raise ValueError("Historical model config must identify T00")
    return {
        "n_estimators": int(section["n_estimators"]),
        "num_leaves": int(section["num_leaves"]),
        "learning_rate": float(section["learning_rate"]),
        "min_child_samples": int(section["min_child_samples"]),
        "reg_lambda": float(section["reg_lambda"]),
        "reg_alpha": float(section["reg_alpha"]),
        "subsample": float(section["subsample"]),
        "subsample_freq": int(section["subsample_freq"]),
        "colsample_bytree": float(section["colsample_bytree"]),
        "objective": str(section["objective"]),
        "random_state": int(section["random_state"]),
        "n_jobs": int(section["n_jobs"]),
        "deterministic": bool(section["deterministic"]),
        "force_col_wise": bool(section["force_col_wise"]),
    }


def build_historical_pipeline(
    contract: FeatureContract, anchor_payload: dict[str, Any]
) -> Pipeline:
    estimator = LGBMRegressor(**model_config(anchor_payload), verbosity=-1)
    return Pipeline(
        [
            ("preprocess", build_historical_preprocessor(contract)),
            ("model", estimator),
        ]
    )


def positive_target(rows: Iterable[dict[str, Any]]) -> np.ndarray:
    values = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Target must be finite and positive")
    return values


def fit_predict_log_target(
    pipeline: Pipeline,
    fit_matrix: Any,
    query_matrix: Any,
    fit_rows: list[dict[str, Any]],
) -> np.ndarray:
    pipeline.fit(fit_matrix, np.log(positive_target(fit_rows)))
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = np.exp(pipeline.predict(query_matrix))
    if not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError("nonfinite_or_nonpositive_guarded_prediction")
    return np.asarray(prediction, dtype=float)
