"""MAPE-selected, versioned snapshot experiment protocol.

The existing snapshot A/B v2 runner remains the MAE-selected F0 replay path.
This module owns a separate v3 registry, feature allowlist, lock and report
schema so new selection rules cannot rewrite or silently reinterpret F0 locks.
"""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling import geo_features_v3 as geo_features_module
from avm.modeling import reference_features as reference_features_module
from avm.modeling import snapshot_ab as snapshot_ab_module
from avm.modeling import snapshot_cohort as snapshot_cohort_module
from avm.modeling import snapshot_features_v3 as snapshot_features_v3_module
from avm.modeling.snapshot_ab import _partition_data
from avm.modeling.snapshot_features_v3 import (
    PROTOCOL_FEATURE_SETS,
    SnapshotFeatureStateV3,
    _feature_columns,
    f2_reference_predictions,
    feature_set_manifest,
)

LOCK_SCHEMA_V3 = "avm-snapshot-protocol-v3-model-lock"
REPORT_SCHEMA_V3 = "avm-snapshot-protocol-v3-evaluation"
EXECUTION_FINGERPRINT_SCOPE_V3 = (
    "src/avm/modeling/snapshot_protocol_v3.py",
    "src/avm/modeling/snapshot_features_v3.py",
    "src/avm/modeling/reference_features.py",
    "src/avm/modeling/feature_f1_adapter.py",
    "src/avm/modeling/feature_f1.py",
    "src/avm/modeling/snapshot_ab.py",
    "src/avm/modeling/snapshot_cohort.py",
    "scripts/run_avm_feature_f1_integration.py",
    "scripts/run_avm_snapshot_protocol_v3.py",
    "src/avm/modeling/snapshot_shap_v3.py",
    "src/avm/modeling/geo_features_v3.py",
)
SELECTION_RULE_V3 = (
    "For each feature set and model family, choose the configuration minimizing "
    "the arithmetic mean of A and B MAPE on identical common validation IDs; "
    "ties use mean A/B MAE, then registry order. The test partition is not read "
    "for selection."
)
F2_SMOOTHING_SELECTION_RULE_V3 = (
    "Choose one shared smoothing strength from [0, 2, 8] by arithmetic mean "
    "of A and B common-validation MAPE; ties use mean A/B MAE, then grid order. "
    "Report full B validation and B-missing rows separately."
)
REFERENCE_FEATURE_PROTOCOL_V3 = {
    "representative_cluster_rule": (
        reference_features_module.REPRESENTATIVE_CLUSTER_RULE
    ),
    "support": "unique property_cluster_id count per verified project in each fit pool",
    "training_features": "deterministic five-fold OOF by property_cluster_id",
    "validation_features": "reference pool is current train partition only",
    "refit_training_features": (
        "deterministic five-fold OOF by cluster over train plus validation"
    ),
    "test_features": "reference pool is train plus validation only",
    "target_access": (
        "reference prices are read only from current fit pool; held-out target "
        "values never enter reference construction"
    ),
    "smoothing_grid": list(reference_features_module.SMOOTHING_GRID),
}
REFERENCE_SMOOTHING_GRID_V3 = tuple(reference_features_module.SMOOTHING_GRID)
TARGET_TRANSFORMS_V3 = {
    "ridge": "fit natural_log asking_price_vnd; inverse exp to VND",
    "hist_boost_log": "fit natural_log asking_price_vnd; inverse exp to VND",
    "hist_boost_inverse_target_weighted": (
        "fit natural_log asking_price_vnd; inverse exp to VND; fit sample_weight "
        "is inverse asking_price_vnd normalized to mean one within the current "
        "training rows only"
    ),
    "catboost_log": "fit natural_log asking_price_vnd; inverse exp to VND",
    "lightgbm_log": "fit natural_log asking_price_vnd; inverse exp to VND",
    "xgboost_log": "fit natural_log asking_price_vnd; inverse exp to VND",
}
WEIGHT_POLICY_V3 = {
    "family": "hist_boost_inverse_target_weighted",
    "raw_weight": "1 / asking_price_vnd",
    "normalization": "divide by arithmetic mean of raw weights in current fit rows",
    "refit": "recompute weights over train plus validation only",
    "holdout_metrics": "unweighted; sample weights are not passed to metric functions",
}
METRICS_SCHEMA_V3 = {
    "MAPE": (
        "mean(abs(prediction - actual) / actual) * 100; actual must be finite and > 0"
    ),
    "MdAPE": "median absolute percentage error, percent",
    "MAE": "mean absolute error, VND",
    "MdAE": "median absolute error, VND",
    "R2": "coefficient of determination; null for N < 2 or constant actuals",
    "N": "number of observations",
    "within_10_percent": "percent of observations with uncapped APE <= 10%",
    "within_20_percent": "percent of observations with uncapped APE <= 20%",
    "p90_APE": "90th percentile uncapped absolute percentage error, percent",
    "p95_APE": "95th percentile uncapped absolute percentage error, percent",
}
SHAP_METHOD_POLICY_V3 = {
    "ridge": "LinearExplainer with fixed interventional train background",
    "hist_boost_log": "TreeSHAP with fixed interventional train background",
    "hist_boost_inverse_target_weighted": (
        "TreeSHAP with fixed interventional train background"
    ),
    "catboost_log": (
        "CatBoost native TreeSHAP with fixed train background; Pool labels are "
        "zero placeholders required by the regressor explanation API and are not used"
    ),
    "lightgbm_log": "TreeSHAP with fixed interventional train background",
    "xgboost_log": (
        "Permutation SHAP with fixed train background; shap 0.52 cannot explain "
        "the XGBoost 3.4.1 serialized tree format with TreeExplainer"
    ),
    "area_times_reference_price": (
        "exact additive SHAP for log(area) plus log(reference price per m2)"
    ),
}
_BASE_MODEL_REGISTRY_V3: dict[str, tuple[dict[str, Any], ...]] = {
    "ridge": ({"alpha": 1.0}, {"alpha": 10.0}),
    "hist_boost_log": (
        {
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 10,
            "l2_regularization": 1.0,
        },
        {
            "max_iter": 200,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 10,
            "l2_regularization": 1.0,
        },
    ),
    "hist_boost_inverse_target_weighted": (
        {
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 10,
            "l2_regularization": 1.0,
        },
        {
            "max_iter": 200,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 10,
            "l2_regularization": 1.0,
        },
    ),
}
_CATBOOST_CONFIGS_V3 = tuple(
    {
        "iterations": 500,
        "depth": depth,
        "learning_rate": 0.05,
        "l2_leaf_reg": l2_leaf_reg,
    }
    for depth, l2_leaf_reg in ((4, 3.0), (4, 10.0), (6, 3.0), (6, 10.0))
)
_LIGHTGBM_CONFIGS_V3 = tuple(
    {
        "n_estimators": 500,
        "num_leaves": num_leaves,
        "learning_rate": 0.05,
        "min_child_samples": min_child_samples,
        "reg_lambda": 1.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
    }
    for num_leaves, min_child_samples in ((15, 10), (15, 25), (31, 10), (31, 25))
)
_XGBOOST_CONFIGS_V3 = tuple(
    {
        "n_estimators": 500,
        "max_depth": max_depth,
        "learning_rate": 0.05,
        "min_child_weight": min_child_weight,
        "reg_lambda": 1.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
    }
    for max_depth, min_child_weight in ((3, 1.0), (3, 5.0), (5, 1.0), (5, 5.0))
)


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _catboost_available() -> bool:
    return _package_version("catboost") is not None


def _lightgbm_available() -> bool:
    return _package_version("lightgbm") is not None


def _xgboost_available() -> bool:
    return _package_version("xgboost") is not None


def model_registry_v3(
    feature_set: str | None = None,
) -> dict[str, tuple[dict[str, Any], ...]]:
    """Return the fixed family grids, limiting new libraries to F2-ML."""

    registry = dict(_BASE_MODEL_REGISTRY_V3)
    if feature_set is None or feature_set in {
        "F2-ML",
        "F2-GEO-location",
        "F2-GEO-location-poi",
    }:
        if _catboost_available():
            registry["catboost_log"] = _CATBOOST_CONFIGS_V3
        if _lightgbm_available():
            registry["lightgbm_log"] = _LIGHTGBM_CONFIGS_V3
        if _xgboost_available():
            registry["xgboost_log"] = _XGBOOST_CONFIGS_V3
    return registry


def software_versions_v3() -> dict[str, str | None]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": _package_version("scipy"),
        "scikit_learn": _package_version("scikit-learn"),
        "joblib": _package_version("joblib"),
        "catboost": _package_version("catboost"),
        "lightgbm": _package_version("lightgbm"),
        "xgboost": _package_version("xgboost"),
        "shap": _package_version("shap"),
        "pandas": _package_version("pandas"),
        "matplotlib": _package_version("matplotlib"),
        "numba": _package_version("numba"),
        "llvmlite": _package_version("llvmlite"),
        "slicer": _package_version("slicer"),
        "tqdm": _package_version("tqdm"),
        "graphviz": _package_version("graphviz"),
        "plotly": _package_version("plotly"),
    }


def execution_code_fingerprint_v3() -> dict[str, Any]:
    module_path = Path(__file__).resolve()
    repo_root = module_path.parents[3]
    files = {
        EXECUTION_FINGERPRINT_SCOPE_V3[0]: module_path,
        EXECUTION_FINGERPRINT_SCOPE_V3[1]: Path(
            snapshot_features_v3_module.__file__
        ).resolve(),
        EXECUTION_FINGERPRINT_SCOPE_V3[2]: Path(
            reference_features_module.__file__
        ).resolve(),
        EXECUTION_FINGERPRINT_SCOPE_V3[3]: Path(snapshot_features_v3_module.__file__)
        .resolve()
        .parent
        / "feature_f1_adapter.py",
        EXECUTION_FINGERPRINT_SCOPE_V3[4]: Path(snapshot_features_v3_module.__file__)
        .resolve()
        .parent
        / "feature_f1.py",
        EXECUTION_FINGERPRINT_SCOPE_V3[5]: Path(snapshot_ab_module.__file__).resolve(),
        EXECUTION_FINGERPRINT_SCOPE_V3[6]: Path(
            snapshot_cohort_module.__file__
        ).resolve(),
        EXECUTION_FINGERPRINT_SCOPE_V3[7]: repo_root
        / EXECUTION_FINGERPRINT_SCOPE_V3[7],
        EXECUTION_FINGERPRINT_SCOPE_V3[8]: repo_root
        / EXECUTION_FINGERPRINT_SCOPE_V3[8],
        EXECUTION_FINGERPRINT_SCOPE_V3[9]: Path(snapshot_features_v3_module.__file__)
        .resolve()
        .parent
        / "snapshot_shap_v3.py",
        EXECUTION_FINGERPRINT_SCOPE_V3[10]: Path(
            geo_features_module.__file__
        ).resolve(),
    }
    file_hashes = {
        relative: hashlib.sha256(files[relative].read_bytes()).hexdigest()
        for relative in EXECUTION_FINGERPRINT_SCOPE_V3
    }
    payload = {
        "algorithm": "sha256",
        "byte_scope": "raw source file bytes",
        "files": file_hashes,
        "scope": list(EXECUTION_FINGERPRINT_SCOPE_V3),
    }
    return {**payload, "aggregate_sha256": canonical_sha256(payload)}


def _registry_payload_v3() -> dict[str, Any]:
    return {
        "protocol_version": 3,
        "feature_sets": feature_set_manifest(),
        "models_per_feature_set": {
            feature_set: {
                family: [dict(config) for config in configs]
                for family, configs in model_registry_v3(feature_set).items()
            }
            for feature_set in PROTOCOL_FEATURE_SETS
        },
        "selection_rule": SELECTION_RULE_V3,
        "target_transforms": TARGET_TRANSFORMS_V3,
        "weight_policy": WEIGHT_POLICY_V3,
        "metrics_schema": METRICS_SCHEMA_V3,
        "common_validation_and_test_policy": (
            "Use the locked A/B cohort unchanged. Every feature set retains all A/B "
            "IDs; missing expanded features are represented as missing values. "
            "A and B selection metrics use the same A validation IDs."
        ),
        "f2_smoothing_selection_rule": F2_SMOOTHING_SELECTION_RULE_V3,
        "f2_smoothing_grid": list(REFERENCE_SMOOTHING_GRID_V3),
        "reference_feature_protocol": REFERENCE_FEATURE_PROTOCOL_V3,
        "categorical_encoding_policy": {
            "catboost_log": (
                "raw nominal fields with explicit cat_features indexes; missing "
                "category represented by UNKNOWN"
            ),
            "lightgbm_log": (
                "train-fitted OneHotEncoder; handle_unknown=ignore; missing "
                "category imputed as UNKNOWN"
            ),
            "xgboost_log": (
                "train-fitted OneHotEncoder; handle_unknown=ignore; missing "
                "category imputed as UNKNOWN"
            ),
        },
        "shap_method_policy": SHAP_METHOD_POLICY_V3,
    }


def registry_sha256_v3() -> str:
    return canonical_sha256(_registry_payload_v3())


def protocol_manifest_v3() -> dict[str, Any]:
    return {
        "schema_version": "avm-snapshot-protocol-v3-preregistration",
        "status": "preregistered_code_only_no_selection_or_evaluation_run",
        "registry_sha256": registry_sha256_v3(),
        "execution_code_fingerprint": execution_code_fingerprint_v3(),
        "registry": _registry_payload_v3(),
        "model_availability": {
            package: {
                "available": available,
                "version": _package_version(package),
                "dependency": "pip install -e .[ml-boost]",
                "effect": (
                    f"{family} is preregistered for F2-ML only"
                    if available
                    else (f"{family} is excluded from F2-ML; Ridge and HGB proceed")
                ),
            }
            for package, family, available in (
                ("catboost", "catboost_log", _catboost_available()),
                ("lightgbm", "lightgbm_log", _lightgbm_available()),
                ("xgboost", "xgboost_log", _xgboost_available()),
            )
        },
        "software_versions": software_versions_v3(),
    }


def metrics_v3(rows: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    if len(rows) != len(predictions):
        raise ValueError("Metric rows and predictions must have equal lengths")
    if not rows:
        return {
            "N": 0,
            "sample_size_status": "descriptive_only",
            "mape_pct": None,
            "mdape_pct": None,
            "mae_vnd": None,
            "mdae_vnd": None,
            "r2": None,
            "within_10_percent": None,
            "within_20_percent": None,
            "p90_ape_pct": None,
            "p95_ape_pct": None,
        }
    truth = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
    estimated = np.asarray(predictions, dtype=float)
    if not np.isfinite(truth).all() or (truth <= 0).any():
        raise ValueError("Metric target asking_price_vnd must be finite and positive")
    if not np.isfinite(estimated).all():
        raise ValueError("Metric predictions must be finite")
    absolute_error = np.abs(estimated - truth)
    ape_pct = absolute_error / truth * 100.0
    total = float(np.sum((truth - np.mean(truth)) ** 2))
    r2 = None
    if len(rows) >= 2 and total > 0:
        r2 = float(1.0 - np.sum((estimated - truth) ** 2) / total)
    return {
        "N": len(rows),
        "sample_size_status": "descriptive_only" if len(rows) < 30 else "reportable",
        "mape_pct": float(np.mean(ape_pct)),
        "mdape_pct": float(np.median(ape_pct)),
        "mae_vnd": float(np.mean(absolute_error)),
        "mdae_vnd": float(np.median(absolute_error)),
        "r2": r2,
        "within_10_percent": float(np.mean(ape_pct <= 10.0) * 100.0),
        "within_20_percent": float(np.mean(ape_pct <= 20.0) * 100.0),
        "p90_ape_pct": float(np.quantile(ape_pct, 0.90)),
        "p95_ape_pct": float(np.quantile(ape_pct, 0.95)),
    }


def inverse_target_sample_weights_v3(
    train_rows: list[dict[str, Any]],
) -> np.ndarray:
    if not train_rows:
        raise ValueError("Cannot normalize sample weights for empty training rows")
    target = np.asarray(
        [float(row["asking_price_vnd"]) for row in train_rows], dtype=float
    )
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Weight targets asking_price_vnd must be finite and positive")
    raw = 1.0 / target
    normalized = raw / float(np.mean(raw))
    if not np.isfinite(normalized).all():
        raise ValueError("Normalized sample weights must be finite")
    return normalized


def _target_v3(rows: list[dict[str, Any]]) -> np.ndarray:
    target = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Target asking_price_vnd must be finite and positive")
    return target


def _pipeline_v3(
    family: str, config: dict[str, Any], *, seed: int, feature_set: str
) -> Any:
    numeric_columns, categorical_columns = _feature_columns(feature_set)
    if family == "catboost_log":
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ValueError(
                "CatBoost model was locked but dependency is unavailable; "
                "install .[ml-boost] and repeat selection"
            ) from exc
        categorical_indices = list(
            range(
                len(numeric_columns) + 1,
                len(numeric_columns) + 1 + len(categorical_columns),
            )
        )
        model = CatBoostRegressor(
            iterations=int(config["iterations"]),
            depth=int(config["depth"]),
            learning_rate=float(config["learning_rate"]),
            l2_leaf_reg=float(config["l2_leaf_reg"]),
            loss_function="RMSE",
            random_seed=seed,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        return CatBoostPipelineV3(model, categorical_indices)
    numeric_indices = list(range(len(numeric_columns)))
    categorical_indices = list(
        range(
            len(numeric_columns) + 1,
            len(numeric_columns) + 1 + len(categorical_columns),
        )
    )
    numeric = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, numeric_indices),
            (
                "numeric_missing",
                MissingIndicator(features="all"),
                numeric_indices,
            ),
            (
                "district_missing",
                "passthrough",
                [len(numeric_columns)],
            ),
            ("categorical", categorical, categorical_indices),
        ],
        sparse_threshold=0,
    )
    if family == "ridge":
        estimator: Any = Ridge(alpha=float(config["alpha"]))
    elif family in {"hist_boost_log", "hist_boost_inverse_target_weighted"}:
        estimator = HistGradientBoostingRegressor(
            max_iter=int(config["max_iter"]),
            max_leaf_nodes=int(config["max_leaf_nodes"]),
            min_samples_leaf=int(config["min_samples_leaf"]),
            l2_regularization=float(config["l2_regularization"]),
            random_state=seed,
        )
    elif family == "lightgbm_log":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ValueError(
                "LightGBM model was locked but dependency is unavailable; "
                "install .[ml-boost] and repeat selection"
            ) from exc
        estimator = LGBMRegressor(
            n_estimators=int(config["n_estimators"]),
            num_leaves=int(config["num_leaves"]),
            learning_rate=float(config["learning_rate"]),
            min_child_samples=int(config["min_child_samples"]),
            reg_lambda=float(config["reg_lambda"]),
            subsample=float(config["subsample"]),
            colsample_bytree=float(config["colsample_bytree"]),
            objective="regression",
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    elif family == "xgboost_log":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ValueError(
                "XGBoost model was locked but dependency is unavailable; "
                "install .[ml-boost] and repeat selection"
            ) from exc
        estimator = XGBRegressor(
            **config,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    else:
        raise ValueError(f"Unknown protocol v3 model family: {family}")
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


class CatBoostPipelineV3:
    """CatBoost adapter that passes nominal columns as declared categories."""

    def __init__(self, model: Any, categorical_feature_indices: list[int]) -> None:
        self.model = model
        self.categorical_feature_indices = list(categorical_feature_indices)

    def fit(
        self,
        matrix: np.ndarray,
        target: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
    ) -> CatBoostPipelineV3:
        fit_kwargs: dict[str, Any] = {"cat_features": self.categorical_feature_indices}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        self.model.fit(matrix, target, **fit_kwargs)
        return self

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(matrix), dtype=float)


class FittedSnapshotModelV3:
    def __init__(
        self,
        family: str,
        feature_set: str,
        config: dict[str, Any],
        feature_state: SnapshotFeatureStateV3,
        pipeline: Any,
    ) -> None:
        self.family = family
        self.feature_set = feature_set
        self.config = dict(config)
        self.feature_state = feature_state
        self.pipeline = pipeline

    def predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        if not rows:
            return np.asarray([], dtype=float)
        matrix = self.feature_state.matrix(rows)
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(self.pipeline.predict(matrix))


def fit_snapshot_model_v3(
    family: str,
    feature_set: str,
    train_rows: list[dict[str, Any]],
    *,
    seed: int,
    config: dict[str, Any],
    reference_smoothing_strength: float = 0.0,
) -> FittedSnapshotModelV3:
    registry = model_registry_v3(feature_set)
    if family not in registry or config not in registry[family]:
        raise ValueError(f"Unknown or unregistered protocol v3 model: {family}")
    if not train_rows:
        raise ValueError("Training rows must be nonempty")
    target = _target_v3(train_rows)
    feature_state = SnapshotFeatureStateV3.fit(
        train_rows,
        feature_set,
        smoothing_strength=reference_smoothing_strength,
        seed=seed,
    )
    matrix = feature_state.matrix(train_rows, training_features=True)
    pipeline = _pipeline_v3(family, config, seed=seed, feature_set=feature_set)
    fit_kwargs: dict[str, Any] = {}
    if family == "hist_boost_inverse_target_weighted":
        # This fit partition is the sole source of the weights and their scale.
        fit_kwargs["model__sample_weight"] = inverse_target_sample_weights_v3(
            train_rows
        )
    if isinstance(pipeline, CatBoostPipelineV3):
        pipeline.fit(matrix, np.log(target))
    else:
        pipeline.fit(matrix, np.log(target), **fit_kwargs)
    return FittedSnapshotModelV3(family, feature_set, config, feature_state, pipeline)


def _ids_sha256_v3(ids: list[str]) -> str:
    return canonical_sha256(ids)


def _variant_ids_v3(
    ids_by_part: dict[str, dict[str, list[str]]], variant: str, partition: str
) -> list[str]:
    return ids_by_part[partition]["a_ids" if variant == "A_complete" else "b_ids"]


def _mean_scores(scores: dict[str, dict[str, Any]], metric: str) -> float:
    return float(
        (scores["A_complete"][metric] + scores["B_missing_allowed"][metric]) / 2.0
    )


def _candidate_order_v3(candidate: dict[str, Any]) -> tuple[float, float, int]:
    return (
        candidate["mean_validation_mape_pct"],
        candidate["mean_validation_mae_vnd"],
        candidate["registry_order"],
    )


def _metrics_for_available_predictions_v3(
    rows: list[dict[str, Any]], predictions: np.ndarray
) -> dict[str, Any]:
    available = np.isfinite(predictions)
    scored_rows = [row for row, keep in zip(rows, available, strict=True) if keep]
    return metrics_v3(scored_rows, predictions[available])


def _select_f2_reference_baselines_v3(
    by_id: dict[str, dict[str, Any]],
    ids_by_part: dict[str, dict[str, list[str]]],
) -> dict[str, Any]:
    """Select one F2 reference smoothing strength on common A/B validation."""

    common_validation_ids = ids_by_part["validation"]["a_ids"]
    full_validation_b_ids = ids_by_part["validation"]["b_ids"]
    missing_validation_b_ids = sorted(
        set(full_validation_b_ids) - set(common_validation_ids)
    )
    common_validation = [by_id[item] for item in common_validation_ids]
    full_validation_b = [by_id[item] for item in full_validation_b_ids]
    missing_validation_b = [by_id[item] for item in missing_validation_b_ids]
    pools = {
        "A_reference": [by_id[item] for item in ids_by_part["train"]["a_ids"]],
        "B_reference": [by_id[item] for item in ids_by_part["train"]["b_ids"]],
    }
    candidates = []
    for grid_order, strength in enumerate(REFERENCE_SMOOTHING_GRID_V3):
        metrics_by_pool = {}
        for pool_name, train_rows in pools.items():
            predictions, _levels = f2_reference_predictions(
                train_rows, common_validation, smoothing_strength=strength
            )
            metrics_by_pool[pool_name] = _metrics_for_available_predictions_v3(
                common_validation, predictions
            )
        mean_mape = float(
            (
                metrics_by_pool["A_reference"]["mape_pct"]
                + metrics_by_pool["B_reference"]["mape_pct"]
            )
            / 2.0
        )
        mean_mae = float(
            (
                metrics_by_pool["A_reference"]["mae_vnd"]
                + metrics_by_pool["B_reference"]["mae_vnd"]
            )
            / 2.0
        )
        candidates.append(
            {
                "grid_order": grid_order,
                "smoothing_strength": float(strength),
                "validation_A": metrics_by_pool["A_reference"],
                "validation_B_common": metrics_by_pool["B_reference"],
                "mean_validation_mape_pct": mean_mape,
                "mean_validation_mae_vnd": mean_mae,
            }
        )
    winner = min(
        candidates,
        key=lambda candidate: (
            candidate["mean_validation_mape_pct"],
            candidate["mean_validation_mae_vnd"],
            candidate["grid_order"],
        ),
    )
    selected_strength = winner["smoothing_strength"]
    results: dict[str, Any] = {
        "selection_rule": F2_SMOOTHING_SELECTION_RULE_V3,
        "grid": list(REFERENCE_SMOOTHING_GRID_V3),
        "selected_smoothing_strength": selected_strength,
        "selected_mean_validation_mape_pct": winner["mean_validation_mape_pct"],
        "selected_mean_validation_mae_vnd": winner["mean_validation_mae_vnd"],
        "selected_grid_order": winner["grid_order"],
        "candidate_results": candidates,
        "common_validation_ids": common_validation_ids,
        "common_validation_ids_sha256": _ids_sha256_v3(common_validation_ids),
        "validation_B_all_rows_ids": full_validation_b_ids,
        "validation_B_all_rows_ids_sha256": _ids_sha256_v3(full_validation_b_ids),
        "validation_B_missing_ids": missing_validation_b_ids,
        "validation_B_missing_ids_sha256": _ids_sha256_v3(missing_validation_b_ids),
        "reference_pools": {},
    }
    for pool_name, train_rows in pools.items():
        common_predictions, common_levels = f2_reference_predictions(
            train_rows,
            common_validation,
            smoothing_strength=selected_strength,
        )
        record: dict[str, Any] = {
            "training_rows": len(train_rows),
            "selected_smoothing_strength": selected_strength,
            "common_validation": _metrics_for_available_predictions_v3(
                common_validation, common_predictions
            ),
            "common_validation_fallback_level_counts": {
                level: common_levels.count(level)
                for level in sorted(set(common_levels))
            },
        }
        if pool_name == "B_reference":
            full_predictions, full_levels = f2_reference_predictions(
                train_rows,
                full_validation_b,
                smoothing_strength=selected_strength,
            )
            missing_predictions, missing_levels = f2_reference_predictions(
                train_rows,
                missing_validation_b,
                smoothing_strength=selected_strength,
            )
            record["validation_B_all_rows"] = _metrics_for_available_predictions_v3(
                full_validation_b, full_predictions
            )
            record["validation_B_all_rows_ids_sha256"] = _ids_sha256_v3(
                full_validation_b_ids
            )
            record["validation_B_all_rows_fallback_level_counts"] = {
                level: full_levels.count(level) for level in sorted(set(full_levels))
            }
            record["validation_B_missing"] = _metrics_for_available_predictions_v3(
                missing_validation_b, missing_predictions
            )
            record["validation_B_missing_fallback_level_counts"] = {
                level: missing_levels.count(level)
                for level in sorted(set(missing_levels))
            }
        results["reference_pools"][pool_name] = record
    return results


def _fit_support_audit_v3(
    by_id: dict[str, dict[str, Any]],
    ids_by_part: dict[str, dict[str, list[str]]],
) -> dict[str, Any]:
    audit: dict[str, Any] = {}
    scopes = {
        "A_train": ids_by_part["train"]["a_ids"],
        "B_train": ids_by_part["train"]["b_ids"],
        "A_train_plus_validation": (
            ids_by_part["train"]["a_ids"] + ids_by_part["validation"]["a_ids"]
        ),
        "B_train_plus_validation": (
            ids_by_part["train"]["b_ids"] + ids_by_part["validation"]["b_ids"]
        ),
    }
    for scope, ids in scopes.items():
        rows = [by_id[observation_id] for observation_id in ids]
        clusters_by_project: dict[str, set[str]] = {}
        all_clusters = set()
        for row in rows:
            cluster = str(row["property_cluster_id"])
            all_clusters.add(cluster)
            project_id = snapshot_features_v3_module._trusted_project_id(row)
            if project_id:
                clusters_by_project.setdefault(project_id, set()).add(cluster)
        pairs = sorted(
            (project_id, sorted(cluster_ids))
            for project_id, cluster_ids in clusters_by_project.items()
        )
        audit[scope] = {
            "fit_rows": len(rows),
            "unique_property_clusters": len(all_clusters),
            "verified_projects": len(clusters_by_project),
            "unique_project_cluster_pairs": sum(
                len(cluster_ids) for cluster_ids in clusters_by_project.values()
            ),
            "project_cluster_support_sha256": canonical_sha256(pairs),
        }
    return audit


def _reference_oof_audit_v3(
    by_id: dict[str, dict[str, Any]],
    ids_by_part: dict[str, dict[str, list[str]]],
    *,
    seed: int,
) -> dict[str, Any]:
    audit = {}
    scopes = {
        "A_train": ids_by_part["train"]["a_ids"],
        "B_train": ids_by_part["train"]["b_ids"],
        "A_train_plus_validation": (
            ids_by_part["train"]["a_ids"] + ids_by_part["validation"]["a_ids"]
        ),
        "B_train_plus_validation": (
            ids_by_part["train"]["b_ids"] + ids_by_part["validation"]["b_ids"]
        ),
    }
    for scope, ids in scopes.items():
        scope_rows = snapshot_features_v3_module.reference_rows_for_model(
            [by_id[item] for item in ids]
        )
        folds = reference_features_module.oof_fold_audit(
            scope_rows,
            n_splits=snapshot_features_v3_module.REFERENCE_OOF_FOLDS,
            seed=seed,
        )
        audit[scope] = {
            "rows": len(scope_rows),
            "requested_folds": snapshot_features_v3_module.REFERENCE_OOF_FOLDS,
            "cluster_overlap_count": sum(
                int(fold["cluster_overlap_count"]) for fold in folds
            ),
            "folds": folds,
        }
    return audit


def select_snapshot_protocol_v3(
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    *,
    input_sha256: str,
    cohort_sha256: str,
    feature_overlay_sha256: str,
    feature_overlay_manifest_sha256: str,
    feature_overlay_audit: dict[str, Any],
    adapter_input_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    fit_validation_ids = {
        observation_id
        for partition in ("train", "validation")
        for observation_id in cohort["partitions"][partition]["b_ids"]
    }
    selection_rows = [
        (
            {key: value for key, value in row.items() if key != "asking_price_vnd"}
            if row.get("observation_id") not in fit_validation_ids
            else row
        )
        for row in rows
    ]
    by_id, ids_by_part = _partition_data(selection_rows, cohort, input_sha256)
    seed = cohort.get("seed")
    if not isinstance(seed, int):
        raise ValueError("Cohort seed must be an integer")
    validation_ids = ids_by_part["validation"]["a_ids"]
    validation_b_ids = ids_by_part["validation"]["b_ids"]
    validation_b_missing_ids = sorted(set(validation_b_ids) - set(validation_ids))
    if not validation_ids:
        raise ValueError("Common validation IDs must be nonempty")
    if not ids_by_part["train"]["a_ids"] or not ids_by_part["train"]["b_ids"]:
        raise ValueError("A and B training partitions must be nonempty")
    validation_rows = [by_id[observation_id] for observation_id in validation_ids]
    f2_reference_baseline = _select_f2_reference_baselines_v3(by_id, ids_by_part)
    reference_smoothing = f2_reference_baseline["selected_smoothing_strength"]
    selected: dict[str, Any] = {}
    overall_candidates: list[dict[str, Any]] = [
        {
            "registry_order": 0,
            "feature_set": "F2-reference-only",
            "model_family": "area_times_reference_price",
            "selected_config": {
                "smoothing_strength": f2_reference_baseline[
                    "selected_smoothing_strength"
                ]
            },
            "mean_validation_mape_pct": f2_reference_baseline[
                "selected_mean_validation_mape_pct"
            ],
            "mean_validation_mae_vnd": f2_reference_baseline[
                "selected_mean_validation_mae_vnd"
            ],
            "validation_A": f2_reference_baseline["reference_pools"]["A_reference"][
                "common_validation"
            ],
            "validation_B": f2_reference_baseline["reference_pools"]["B_reference"][
                "common_validation"
            ],
        }
    ]
    train_rows_by_variant = {
        variant: [
            by_id[item] for item in _variant_ids_v3(ids_by_part, variant, "train")
        ]
        for variant in ("A_complete", "B_missing_allowed")
    }
    overall_registry_order = 1
    for feature_set in PROTOCOL_FEATURE_SETS:
        selected[feature_set] = {}
        registry = model_registry_v3(feature_set)
        for family, configs in registry.items():
            candidates = []
            for registry_order, config in enumerate(configs):
                validation_scores = {}
                for variant, train_rows in train_rows_by_variant.items():
                    fitted = fit_snapshot_model_v3(
                        family,
                        feature_set,
                        train_rows,
                        seed=seed,
                        config=dict(config),
                        reference_smoothing_strength=(
                            reference_smoothing
                            if feature_set
                            in {"F2-ML", "F2-GEO-location", "F2-GEO-location-poi"}
                            else 0.0
                        ),
                    )
                    validation_scores[variant] = metrics_v3(
                        validation_rows, fitted.predict(validation_rows)
                    )
                mean_mape = _mean_scores(validation_scores, "mape_pct")
                mean_mae = _mean_scores(validation_scores, "mae_vnd")
                candidates.append(
                    {
                        "registry_order": registry_order,
                        "config": dict(config),
                        "validation_A": validation_scores["A_complete"],
                        "validation_B": validation_scores["B_missing_allowed"],
                        "mean_validation_mape_pct": mean_mape,
                        "mean_validation_mae_vnd": mean_mae,
                    }
                )
            winner = min(candidates, key=_candidate_order_v3)
            selected_fit_b = fit_snapshot_model_v3(
                family,
                feature_set,
                train_rows_by_variant["B_missing_allowed"],
                seed=seed,
                config=dict(winner["config"]),
                reference_smoothing_strength=(
                    reference_smoothing
                    if feature_set
                    in {"F2-ML", "F2-GEO-location", "F2-GEO-location-poi"}
                    else 0.0
                ),
            )
            full_b_rows = [by_id[item] for item in validation_b_ids]
            missing_b_rows = [by_id[item] for item in validation_b_missing_ids]
            selected[feature_set][family] = {
                "selected_config": dict(winner["config"]),
                "selected_registry_order": winner["registry_order"],
                "selected_mean_validation_mape_pct": winner["mean_validation_mape_pct"],
                "selected_mean_validation_mae_vnd": winner["mean_validation_mae_vnd"],
                "selected_validation_A_common": winner["validation_A"],
                "selected_validation_B_common": winner["validation_B"],
                "validation_B_all_rows": metrics_v3(
                    full_b_rows, selected_fit_b.predict(full_b_rows)
                ),
                "validation_B_missing": metrics_v3(
                    missing_b_rows, selected_fit_b.predict(missing_b_rows)
                ),
                "candidate_results": candidates,
            }
            overall_candidates.append(
                {
                    "registry_order": overall_registry_order,
                    "feature_set": feature_set,
                    "model_family": family,
                    "selected_config": dict(winner["config"]),
                    "selected_registry_order": winner["registry_order"],
                    "mean_validation_mape_pct": winner["mean_validation_mape_pct"],
                    "mean_validation_mae_vnd": winner["mean_validation_mae_vnd"],
                    "validation_A": winner["validation_A"],
                    "validation_B": winner["validation_B"],
                }
            )
            overall_registry_order += 1
    overall_winner = min(
        overall_candidates,
        key=lambda candidate: (
            candidate["mean_validation_mape_pct"],
            candidate["mean_validation_mae_vnd"],
            candidate["registry_order"],
        ),
    )
    overall_winner = {
        **overall_winner,
        "evaluation_variant": "B_missing_allowed",
        "evaluation_fit_scope": "train_plus_validation",
        "selection_input_scope": "common_validation_A_and_B_same_ids",
    }
    return {
        "schema_version": LOCK_SCHEMA_V3,
        "protocol_version": 3,
        "input_sha256": input_sha256,
        "base_modeling_view_sha256": input_sha256,
        "feature_overlay_sha256": feature_overlay_sha256,
        "feature_overlay_manifest_sha256": feature_overlay_manifest_sha256,
        "cohort_sha256": cohort_sha256,
        "adapter_input_hashes": dict(adapter_input_hashes or {}),
        "execution_code_fingerprint": execution_code_fingerprint_v3(),
        "seed": seed,
        "feature_sets": feature_set_manifest(),
        "registry_sha256": registry_sha256_v3(),
        "registry": _registry_payload_v3()["models_per_feature_set"],
        "selection_rule": SELECTION_RULE_V3,
        "target_transforms": TARGET_TRANSFORMS_V3,
        "weight_policy": WEIGHT_POLICY_V3,
        "metrics_schema": METRICS_SCHEMA_V3,
        "validation_ids": validation_ids,
        "validation_ids_sha256": _ids_sha256_v3(validation_ids),
        "validation_B_all_rows_ids_sha256": _ids_sha256_v3(validation_b_ids),
        "validation_B_all_rows_count": len(validation_b_ids),
        "validation_B_missing_ids": validation_b_missing_ids,
        "validation_B_missing_ids_sha256": _ids_sha256_v3(validation_b_missing_ids),
        "validation_B_missing_count": len(validation_b_missing_ids),
        "f2_reference_baseline": f2_reference_baseline,
        "project_support_by_fit_scope": _fit_support_audit_v3(by_id, ids_by_part),
        "reference_feature_protocol": REFERENCE_FEATURE_PROTOCOL_V3,
        "reference_oof_fold_audit": _reference_oof_audit_v3(
            by_id, ids_by_part, seed=seed
        ),
        "feature_overlay_audit": feature_overlay_audit,
        "overall_selection_rule": (
            "Choose one overall candidate by mean A/B common-validation MAPE; "
            "ties use mean A/B MAE, then preregistered overall registry order. "
            "Reference-only uses its already selected shared smoothing strength."
        ),
        "overall_candidates": overall_candidates,
        "overall_winner": overall_winner,
        "test_scope": (
            "all targets outside train and validation stripped; no test metrics"
        ),
        "software_versions": software_versions_v3(),
        "models": selected,
    }


def validate_snapshot_protocol_lock_v3(
    lock: dict[str, Any],
    *,
    expected_lock_sha256: str,
    input_sha256: str,
    cohort_sha256: str,
    feature_overlay_sha256: str,
    feature_overlay_manifest_sha256: str,
    feature_overlay_audit: dict[str, Any],
    cohort: dict[str, Any],
    adapter_input_hashes: dict[str, str] | None = None,
) -> None:
    if canonical_sha256(lock) != expected_lock_sha256:
        raise ValueError("Protocol v3 model lock SHA-256 mismatch")
    if lock.get("schema_version") != LOCK_SCHEMA_V3:
        raise ValueError("Unsupported protocol v3 model lock schema")
    if lock.get("execution_code_fingerprint") != execution_code_fingerprint_v3():
        raise ValueError("Protocol v3 execution code fingerprint mismatch")
    expected_values = {
        "input_sha256": input_sha256,
        "base_modeling_view_sha256": input_sha256,
        "feature_overlay_sha256": feature_overlay_sha256,
        "feature_overlay_manifest_sha256": feature_overlay_manifest_sha256,
        "cohort_sha256": cohort_sha256,
        "registry_sha256": registry_sha256_v3(),
    }
    for key, expected in expected_values.items():
        if lock.get(key) != expected:
            raise ValueError(f"Protocol v3 model lock {key} mismatch")
    if lock.get("protocol_version") != 3:
        raise ValueError("Protocol v3 model lock version mismatch")
    if lock.get("seed") != cohort.get("seed"):
        raise ValueError("Protocol v3 model lock seed mismatch")
    if lock.get("feature_sets") != feature_set_manifest():
        raise ValueError("Protocol v3 model lock feature allowlist mismatch")
    if lock.get("reference_feature_protocol") != REFERENCE_FEATURE_PROTOCOL_V3:
        raise ValueError("Protocol v3 reference feature protocol mismatch")
    reference_oof_audit = lock.get("reference_oof_fold_audit")
    expected_oof_scopes = {
        "A_train": len(cohort["partitions"]["train"]["a_ids"]),
        "B_train": len(cohort["partitions"]["train"]["b_ids"]),
        "A_train_plus_validation": len(cohort["partitions"]["train"]["a_ids"])
        + len(cohort["partitions"]["validation"]["a_ids"]),
        "B_train_plus_validation": len(cohort["partitions"]["train"]["b_ids"])
        + len(cohort["partitions"]["validation"]["b_ids"]),
    }
    if not isinstance(reference_oof_audit, dict) or set(reference_oof_audit) != set(
        expected_oof_scopes
    ):
        raise ValueError("Protocol v3 reference OOF audit scopes mismatch")
    for scope, expected_rows in expected_oof_scopes.items():
        record = reference_oof_audit[scope]
        folds = record.get("folds") if isinstance(record, dict) else None
        if (
            not isinstance(record, dict)
            or record.get("rows") != expected_rows
            or record.get("requested_folds") != 5
            or not isinstance(folds, list)
            or len(folds) != 5
            or record.get("cluster_overlap_count") != 0
            or any(fold.get("cluster_overlap_count") != 0 for fold in folds)
        ):
            raise ValueError(f"Protocol v3 reference OOF audit failed: {scope}")
    if lock.get("feature_overlay_audit") != feature_overlay_audit:
        raise ValueError("Protocol v3 model lock feature overlay audit mismatch")
    if lock.get("adapter_input_hashes") != dict(adapter_input_hashes or {}):
        raise ValueError("Protocol v3 model lock adapter input hashes mismatch")
    if lock.get("selection_rule") != SELECTION_RULE_V3:
        raise ValueError("Protocol v3 model lock selection rule mismatch")
    if lock.get("target_transforms") != TARGET_TRANSFORMS_V3:
        raise ValueError("Protocol v3 model lock target transforms mismatch")
    if lock.get("weight_policy") != WEIGHT_POLICY_V3:
        raise ValueError("Protocol v3 model lock weight policy mismatch")
    if lock.get("metrics_schema") != METRICS_SCHEMA_V3:
        raise ValueError("Protocol v3 model lock metrics schema mismatch")
    if lock.get("f2_reference_baseline", {}).get("selection_rule") != (
        F2_SMOOTHING_SELECTION_RULE_V3
    ):
        raise ValueError("Protocol v3 model lock F2 smoothing rule mismatch")
    if lock.get("f2_reference_baseline", {}).get("grid") != list(
        REFERENCE_SMOOTHING_GRID_V3
    ):
        raise ValueError("Protocol v3 model lock F2 smoothing grid mismatch")
    baseline = lock["f2_reference_baseline"]
    baseline_candidates = baseline.get("candidate_results", [])
    if not baseline_candidates:
        raise ValueError("Protocol v3 F2 smoothing candidates are missing")
    selected_baseline = min(
        baseline_candidates,
        key=lambda candidate: (
            candidate["mean_validation_mape_pct"],
            candidate["mean_validation_mae_vnd"],
            candidate["grid_order"],
        ),
    )
    if baseline.get("selected_smoothing_strength") != selected_baseline.get(
        "smoothing_strength"
    ):
        raise ValueError("Protocol v3 F2 smoothing selection rule mismatch")
    if any(
        record.get("selected_smoothing_strength")
        != baseline.get("selected_smoothing_strength")
        for record in baseline.get("reference_pools", {}).values()
    ):
        raise ValueError("Protocol v3 F2 A/B smoothing strengths are not shared")
    if lock.get("software_versions") != software_versions_v3():
        raise ValueError("Protocol v3 model lock software versions mismatch")
    validation_ids = cohort["partitions"]["validation"]["a_ids"]
    validation_b_ids = cohort["partitions"]["validation"]["b_ids"]
    validation_b_missing = sorted(set(validation_b_ids) - set(validation_ids))
    if lock.get("validation_ids") != validation_ids:
        raise ValueError("Protocol v3 model lock validation IDs mismatch")
    if lock.get("validation_ids_sha256") != _ids_sha256_v3(validation_ids):
        raise ValueError("Protocol v3 model lock validation ID hash mismatch")
    if lock.get("validation_B_all_rows_count") != len(validation_b_ids) or lock.get(
        "validation_B_all_rows_ids_sha256"
    ) != _ids_sha256_v3(validation_b_ids):
        raise ValueError("Protocol v3 model lock full B validation IDs mismatch")
    if lock.get("validation_B_missing_ids") != validation_b_missing or lock.get(
        "validation_B_missing_count"
    ) != len(validation_b_missing):
        raise ValueError("Protocol v3 model lock B-missing validation IDs mismatch")
    if lock.get("validation_B_missing_ids_sha256") != _ids_sha256_v3(
        validation_b_missing
    ):
        raise ValueError("Protocol v3 model lock B-missing validation hash mismatch")
    registry = {
        feature_set: model_registry_v3(feature_set)
        for feature_set in PROTOCOL_FEATURE_SETS
    }
    if lock.get("registry") != {
        feature_set: {
            family: [dict(config) for config in configs]
            for family, configs in families.items()
        }
        for feature_set, families in registry.items()
    }:
        raise ValueError("Protocol v3 model lock configuration registry mismatch")
    models = lock.get("models")
    if not isinstance(models, dict) or set(models) != set(PROTOCOL_FEATURE_SETS):
        raise ValueError("Protocol v3 model lock feature sets mismatch")
    for feature_set in PROTOCOL_FEATURE_SETS:
        selections = models[feature_set]
        families = registry[feature_set]
        if not isinstance(selections, dict) or set(selections) != set(families):
            raise ValueError(f"Protocol v3 model families mismatch: {feature_set}")
        for family, configs in families.items():
            selection = selections[family]
            config = selection.get("selected_config")
            order = selection.get("selected_registry_order")
            if config not in configs:
                raise ValueError(
                    "Protocol v3 selected configuration is invalid: "
                    f"{feature_set}/{family}"
                )
            if not isinstance(order, int) or order < 0 or order >= len(configs):
                raise ValueError(
                    f"Protocol v3 registry order is invalid: {feature_set}/{family}"
                )
            if configs[order] != config:
                raise ValueError(
                    f"Protocol v3 configuration order mismatch: {feature_set}/{family}"
                )
            candidate_results = selection.get("candidate_results")
            if not isinstance(candidate_results, list) or not candidate_results:
                raise ValueError(
                    f"Protocol v3 candidate results missing: {feature_set}/{family}"
                )
            winner = min(candidate_results, key=_candidate_order_v3)
            if winner.get("config") != config or winner.get("registry_order") != order:
                raise ValueError(
                    f"Protocol v3 model selection rule mismatch: {feature_set}/{family}"
                )

    baseline = lock["f2_reference_baseline"]
    expected_overall = [
        {
            "registry_order": 0,
            "feature_set": "F2-reference-only",
            "model_family": "area_times_reference_price",
            "selected_config": {
                "smoothing_strength": baseline["selected_smoothing_strength"]
            },
            "mean_validation_mape_pct": baseline["selected_mean_validation_mape_pct"],
            "mean_validation_mae_vnd": baseline["selected_mean_validation_mae_vnd"],
            "validation_A": baseline["reference_pools"]["A_reference"][
                "common_validation"
            ],
            "validation_B": baseline["reference_pools"]["B_reference"][
                "common_validation"
            ],
        }
    ]
    overall_order = 1
    for feature_set in PROTOCOL_FEATURE_SETS:
        for family, selection in models[feature_set].items():
            expected_overall.append(
                {
                    "registry_order": overall_order,
                    "feature_set": feature_set,
                    "model_family": family,
                    "selected_config": selection["selected_config"],
                    "selected_registry_order": selection["selected_registry_order"],
                    "mean_validation_mape_pct": selection[
                        "selected_mean_validation_mape_pct"
                    ],
                    "mean_validation_mae_vnd": selection[
                        "selected_mean_validation_mae_vnd"
                    ],
                    "validation_A": selection["selected_validation_A_common"],
                    "validation_B": selection["selected_validation_B_common"],
                }
            )
            overall_order += 1
    if lock.get("overall_candidates") != expected_overall:
        raise ValueError("Protocol v3 overall candidate registry mismatch")
    if lock.get("overall_selection_rule") != (
        "Choose one overall candidate by mean A/B common-validation MAPE; "
        "ties use mean A/B MAE, then preregistered overall registry order. "
        "Reference-only uses its already selected shared smoothing strength."
    ):
        raise ValueError("Protocol v3 overall selection rule mismatch")
    expected_winner = min(
        expected_overall,
        key=lambda candidate: (
            candidate["mean_validation_mape_pct"],
            candidate["mean_validation_mae_vnd"],
            candidate["registry_order"],
        ),
    )
    expected_winner = {
        **expected_winner,
        "evaluation_variant": "B_missing_allowed",
        "evaluation_fit_scope": "train_plus_validation",
        "selection_input_scope": "common_validation_A_and_B_same_ids",
    }
    if lock.get("overall_winner") != expected_winner:
        raise ValueError("Protocol v3 overall winner does not match validation rule")


def evaluate_snapshot_protocol_v3(
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    lock: dict[str, Any],
    *,
    expected_lock_sha256: str,
    input_sha256: str,
    cohort_sha256: str,
    feature_overlay_sha256: str,
    feature_overlay_manifest_sha256: str,
    feature_overlay_audit: dict[str, Any],
    adapter_input_hashes: dict[str, str] | None = None,
    return_artifacts: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    by_id, ids_by_part = _partition_data(rows, cohort, input_sha256)
    validate_snapshot_protocol_lock_v3(
        lock,
        expected_lock_sha256=expected_lock_sha256,
        input_sha256=input_sha256,
        cohort_sha256=cohort_sha256,
        feature_overlay_sha256=feature_overlay_sha256,
        feature_overlay_manifest_sha256=feature_overlay_manifest_sha256,
        feature_overlay_audit=feature_overlay_audit,
        cohort=cohort,
        adapter_input_hashes=adapter_input_hashes,
    )
    seed = lock["seed"]
    common_test_ids = cohort["common_test_ids"]
    missing_test_ids = cohort["b_missing_feature_test_ids"]
    common_test = [by_id[item] for item in common_test_ids]
    missing_test = [by_id[item] for item in missing_test_ids]
    model_results: dict[str, Any] = {}
    fitted_models: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    supplementary_baselines: dict[str, Any] = {}
    supplementary_predictions: dict[str, Any] = {}
    for feature_set in PROTOCOL_FEATURE_SETS:
        model_results[feature_set] = {}
        fitted_models[feature_set] = {}
        predictions[feature_set] = {}
        for family, selection in lock["models"][feature_set].items():
            config = dict(selection["selected_config"])
            model_results[feature_set][family] = {}
            fitted_models[feature_set][family] = {}
            predictions[feature_set][family] = {}
            for variant in ("A_complete", "B_missing_allowed"):
                train_ids = _variant_ids_v3(ids_by_part, variant, "train")
                validation_ids = _variant_ids_v3(ids_by_part, variant, "validation")
                fit_rows = [by_id[item] for item in train_ids + validation_ids]
                reference_smoothing_strength = 0.0
                if feature_set in {
                    "F2-ML", "F2-GEO-location", "F2-GEO-location-poi"
                }:
                    pool = "A_reference" if variant == "A_complete" else "B_reference"
                    reference_smoothing_strength = lock["f2_reference_baseline"][
                        "reference_pools"
                    ][pool]["selected_smoothing_strength"]
                fitted = fit_snapshot_model_v3(
                    family,
                    feature_set,
                    fit_rows,
                    seed=seed,
                    config=config,
                    reference_smoothing_strength=reference_smoothing_strength,
                )
                common_predictions = fitted.predict(common_test)
                variant_report: dict[str, Any] = {
                    "fit_rows_train_plus_validation": len(fit_rows),
                    "common_test": metrics_v3(common_test, common_predictions),
                }
                prediction_slices = {"common_test": common_predictions}
                if variant == "B_missing_allowed":
                    missing_predictions = fitted.predict(missing_test)
                    variant_report["missing_feature_test"] = metrics_v3(
                        missing_test, missing_predictions
                    )
                    prediction_slices["missing_feature_test"] = missing_predictions
                    full_test_b = [
                        by_id[item] for item in cohort["partitions"]["test"]["b_ids"]
                    ]
                    full_predictions = fitted.predict(full_test_b)
                    variant_report["test_B_all_rows"] = metrics_v3(
                        full_test_b, full_predictions
                    )
                    variant_report["test_B_all_rows_ids_sha256"] = _ids_sha256_v3(
                        cohort["partitions"]["test"]["b_ids"]
                    )
                    prediction_slices["test_B_all_rows"] = full_predictions
                model_results[feature_set][family][variant] = variant_report
                fitted_models[feature_set][family][variant] = fitted
                predictions[feature_set][family][variant] = prediction_slices
    full_test_b = [by_id[item] for item in cohort["partitions"]["test"]["b_ids"]]
    for variant, pool_name in (
        ("A_complete", "A_reference"),
        ("B_missing_allowed", "B_reference"),
    ):
        train_ids = _variant_ids_v3(ids_by_part, variant, "train")
        validation_ids = _variant_ids_v3(ids_by_part, variant, "validation")
        fit_rows = [by_id[item] for item in train_ids + validation_ids]
        strength = lock["f2_reference_baseline"]["reference_pools"][pool_name][
            "selected_smoothing_strength"
        ]
        common_predictions, common_levels = f2_reference_predictions(
            fit_rows, common_test, smoothing_strength=strength
        )
        baseline_report: dict[str, Any] = {
            "common_test": _metrics_for_available_predictions_v3(
                common_test, common_predictions
            ),
            "common_test_fallback_level_counts": {
                level: common_levels.count(level)
                for level in sorted(set(common_levels))
            },
            "selected_smoothing_strength": strength,
            "scope": "supplementary_baseline_not_selected_as_a_model",
        }
        prediction_slices: dict[str, np.ndarray] = {"common_test": common_predictions}
        if variant == "B_missing_allowed":
            full_predictions, full_levels = f2_reference_predictions(
                fit_rows, full_test_b, smoothing_strength=strength
            )
            missing_predictions, missing_levels = f2_reference_predictions(
                fit_rows, missing_test, smoothing_strength=strength
            )
            baseline_report["test_B_all_rows"] = _metrics_for_available_predictions_v3(
                full_test_b, full_predictions
            )
            baseline_report["test_B_all_rows_ids_sha256"] = _ids_sha256_v3(
                cohort["partitions"]["test"]["b_ids"]
            )
            baseline_report["test_B_all_rows_fallback_level_counts"] = {
                level: full_levels.count(level) for level in sorted(set(full_levels))
            }
            baseline_report["missing_feature_test"] = (
                _metrics_for_available_predictions_v3(missing_test, missing_predictions)
            )
            prediction_slices["missing_feature_test"] = missing_predictions
            prediction_slices["test_B_all_rows"] = full_predictions
        key = f"F2_reference_area_price_{variant}"
        supplementary_baselines[key] = baseline_report
        supplementary_predictions[key] = prediction_slices
    report = {
        "schema_version": REPORT_SCHEMA_V3,
        "protocol_version": 3,
        "input_sha256": input_sha256,
        "base_modeling_view_sha256": input_sha256,
        "feature_overlay_sha256": feature_overlay_sha256,
        "feature_overlay_manifest_sha256": feature_overlay_manifest_sha256,
        "cohort_sha256": cohort_sha256,
        "model_lock_sha256": expected_lock_sha256,
        "model_lock_sha256_kind": "canonical_json",
        "seed": seed,
        "selection_rule": SELECTION_RULE_V3,
        "f2_smoothing_selection_rule": F2_SMOOTHING_SELECTION_RULE_V3,
        "feature_sets": feature_set_manifest(),
        "target": {
            "field": "asking_price_vnd",
            "unit": "VND",
            "meaning": "total asking price",
        },
        "metrics_schema": METRICS_SCHEMA_V3,
        "weight_policy": WEIGHT_POLICY_V3,
        "common_validation_ids_sha256": lock["validation_ids_sha256"],
        "f2_reference_baseline_validation": lock["f2_reference_baseline"],
        "overall_selection_rule": lock["overall_selection_rule"],
        "overall_winner": lock["overall_winner"],
        "feature_overlay_audit": feature_overlay_audit,
        "common_test_rows": len(common_test),
        "common_test_ids_sha256": _ids_sha256_v3(common_test_ids),
        "missing_feature_test_rows": len(missing_test),
        "missing_feature_test_ids_sha256": _ids_sha256_v3(missing_test_ids),
        "evaluation_scope": "diagnostic_previously_viewed_during_development",
        "execution_code_fingerprint": execution_code_fingerprint_v3(),
        "supplementary_baselines": supplementary_baselines,
        "models": model_results,
        "software_versions": software_versions_v3(),
    }
    if return_artifacts:
        return report, {
            "_lock": lock,
            "models": fitted_models,
            "predictions": predictions,
            "supplementary_predictions": supplementary_predictions,
        }
    return report
