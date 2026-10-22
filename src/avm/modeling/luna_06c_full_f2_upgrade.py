"""Private TASK 06c helpers for full-F2 reproduction and block ablation.

This module is deliberately separate from the locked protocol-v3 pipeline.  It
reuses the locked feature-state/reference implementation for U0 and only adds
candidate columns in a local variant pipeline.  It never loads or evaluates
the exposed test target.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling import (
    feature_f1_adapter,
    geo_features_v3,
    reference_features,
    snapshot_features_v3,
)


F2_FEATURE_SET = "F2-GEO-location-poi"
ADDITIONAL_GEO19_FIELDS = (
    "commercial_land_share_3km",
    "distance_cultural_poi_m",
    "distance_hospital_m",
    "distance_industrial_zone_m",
    "distance_mall_m",
    "distance_operational_urban_rail_m",
    "distance_park_m",
    "distance_railway_station_m",
    "distance_school_m",
    "distance_tourist_attraction_m",
    "distance_university_m",
    "employment_poi_density_3km",
    "green_share_1km",
    "hotels_3km",
    "industrial_land_share_3km",
    "tourist_attractions_3km",
    "universities_3km",
    "urban_rail_available",
    "water_share_1km",
)
ADMIN_NUMERIC_FIELDS = ("admin_candidate_count_log1p",)
ADMIN_CATEGORICAL_FIELDS = (
    "admin_current_province_code",
    "admin_current_ward_code",
    "admin_mapping_confidence",
    "admin_mapping_status",
)
ANCHOR_CONFIG = {
    "n_estimators": 500,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 10,
    "reg_lambda": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
}
ANCHOR_TOLERANCE = {
    "mape_pct_abs": 1e-8,
    "mdape_pct_abs": 1e-8,
    "mae_vnd_abs": 1e-2,
    "p90_ape_pct_abs": 1e-8,
    "p95_ape_pct_abs": 1e-8,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_number(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _admin_evidence_backed(record: dict[str, Any]) -> bool:
    evidence = record.get("mapping_evidence")
    return bool(
        record.get("mapping_status") == "RESOLVED_CANDIDATE"
        and record.get("candidate_adoption_is_not_approval") is True
        and record.get("approval_status") == "proposed"
        and record.get("ambiguity_flag") is not True
        and record.get("conflict_flag") is not True
        and record.get("missing_flag") is not True
        and record.get("candidate_count") == 1
        and isinstance(evidence, list)
        and len(evidence) > 0
        and bool(record.get("current_province_code"))
        and bool(record.get("current_ward_code"))
    )


def attach_admin_candidate(
    rows: list[dict[str, Any]], admin_payload: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach only evidence-backed candidate codes; leave all else missing."""

    records = admin_payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Admin candidate payload must contain records")
    by_id: dict[str, dict[str, Any]] = {}
    for item in records:
        observation_id = item.get("observation_id")
        if not isinstance(observation_id, str) or observation_id in by_id:
            raise ValueError("Admin candidate observation IDs must be unique")
        by_id[observation_id] = item
    output: list[dict[str, Any]] = []
    accepted = 0
    missing_reasons: dict[str, int] = {}
    for row in rows:
        observation_id = str(row["observation_id"])
        item = by_id.get(observation_id)
        accepted_item = item if item is not None and _admin_evidence_backed(item) else None
        if accepted_item is not None:
            accepted += 1
            values = {
                "admin_current_province_code": str(accepted_item["current_province_code"]),
                "admin_current_ward_code": str(accepted_item["current_ward_code"]),
                "admin_mapping_confidence": str(accepted_item["mapping_confidence"]),
                "admin_mapping_status": str(accepted_item["mapping_status"]),
                "admin_candidate_count_log1p": math.log1p(
                    float(accepted_item["candidate_count"])
                ),
            }
        else:
            reason = (
                "no_admin_record"
                if item is None
                else str(item.get("missing_reason") or "unresolved_or_conflict")
            )
            missing_reasons[reason] = missing_reasons.get(reason, 0) + 1
            values = {
                "admin_current_province_code": None,
                "admin_current_ward_code": None,
                "admin_mapping_confidence": None,
                "admin_mapping_status": None,
                "admin_candidate_count_log1p": None,
            }
        copied = dict(row)
        copied["_luna_admin"] = values
        output.append(copied)
    return output, {
        "join_key": "observation_id",
        "input_records": len(records),
        "joined_rows": len(output),
        "evidence_backed_resolved_rows": accepted,
        "missing_or_deferred_rows": len(output) - accepted,
        "missing_reason_counts": dict(sorted(missing_reasons.items())),
        "approval_status_preserved": admin_payload.get("approval_status") == "proposed",
        "candidate_adoption_is_not_approval": admin_payload.get(
            "candidate_adoption_is_not_approval"
        )
        is True,
    }


def _bundle_additions(row: dict[str, Any], bundle: str) -> tuple[list[float], list[str]]:
    if bundle == "U0_GEO19":
        geo_values = row.get("_geo_extra_values") or row.get("_geo_values") or {}
        return ([_optional_number(geo_values.get(name)) for name in ADDITIONAL_GEO19_FIELDS], [])
    if bundle == "U0_ADMIN":
        admin = row.get("_luna_admin") or {}
        return (
            [_optional_number(admin.get(name)) for name in ADMIN_NUMERIC_FIELDS],
            [
                "UNKNOWN" if admin.get(name) is None else str(admin.get(name))
                for name in ADMIN_CATEGORICAL_FIELDS
            ],
        )
    raise ValueError(f"Unsupported add-one bundle: {bundle}")


class VariantFeatureState:
    """F2 raw matrix plus one declared candidate block."""

    def __init__(self, base_state: Any, bundle: str) -> None:
        self.base_state = base_state
        self.bundle = bundle
        base_numeric, base_categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
        extra_numeric = (
            list(ADDITIONAL_GEO19_FIELDS)
            if bundle == "U0_GEO19"
            else list(ADMIN_NUMERIC_FIELDS)
        )
        extra_categorical = list(ADMIN_CATEGORICAL_FIELDS) if bundle == "U0_ADMIN" else []
        self.numeric_columns = tuple(list(base_numeric) + extra_numeric)
        self.categorical_columns = tuple(list(base_categorical) + extra_categorical)

    @classmethod
    def fit(cls, rows: list[dict[str, Any]], bundle: str) -> "VariantFeatureState":
        return cls(
            snapshot_features_v3.SnapshotFeatureStateV3.fit(
                rows, F2_FEATURE_SET, smoothing_strength=0.0, seed=42
            ),
            bundle,
        )

    def matrix(self, rows: list[dict[str, Any]], *, training_features: bool) -> np.ndarray:
        base = self.base_state.matrix(rows, training_features=training_features)
        base_numeric, base_categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
        n_numeric = len(base_numeric)
        base_numeric_matrix = base[:, :n_numeric]
        district_missing = base[:, n_numeric : n_numeric + 1]
        base_categorical_matrix = base[:, n_numeric + 1 :]
        extra_numeric: list[list[float]] = []
        extra_categorical: list[list[str]] = []
        for row in rows:
            numbers, categories = _bundle_additions(row, self.bundle)
            extra_numeric.append(numbers)
            extra_categorical.append(categories)
        return np.concatenate(
            [
                base_numeric_matrix,
                np.asarray(extra_numeric, dtype=float),
                district_missing,
                base_categorical_matrix,
                np.asarray(extra_categorical, dtype=object).reshape(
                    len(rows), len(self.categorical_columns) - len(base_categorical)
                ),
            ],
            axis=1,
        )


def _variant_pipeline(n_numeric: int, n_categorical: int, *, seed: int) -> Pipeline:
    from lightgbm import LGBMRegressor

    numeric_indices = list(range(n_numeric))
    categorical_indices = list(range(n_numeric + 1, n_numeric + 1 + n_categorical))
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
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
            ("numeric_missing", MissingIndicator(features="all"), numeric_indices),
            ("district_missing", "passthrough", [n_numeric]),
            ("categorical", categorical, categorical_indices),
        ],
        sparse_threshold=0,
    )
    estimator = LGBMRegressor(
        n_estimators=500,
        num_leaves=31,
        learning_rate=0.05,
        min_child_samples=10,
        reg_lambda=1.0,
        subsample=1.0,
        colsample_bytree=1.0,
        objective="regression",
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


class FittedVariantModel:
    def __init__(self, state: VariantFeatureState, pipeline: Pipeline) -> None:
        self.state = state
        self.pipeline = pipeline

    def predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        matrix = self.state.matrix(rows, training_features=False)
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(self.pipeline.predict(matrix))


def fit_variant_model(rows: list[dict[str, Any]], bundle: str) -> FittedVariantModel:
    if not rows:
        raise ValueError("Cannot fit a variant model on empty rows")
    state = VariantFeatureState.fit(rows, bundle)
    matrix = state.matrix(rows, training_features=True)
    pipeline = _variant_pipeline(
        len(state.numeric_columns), len(state.categorical_columns), seed=42
    )
    target = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Variant fit target must be finite and positive")
    pipeline.fit(matrix, np.log(target))
    return FittedVariantModel(state, pipeline)


def reference_support(
    fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    index = reference_features.ReferenceIndex(
        snapshot_features_v3.reference_rows_for_model(fit_rows),
        smoothing_strength=0.0,
    )
    return {
        str(item["observation_id"]): item
        for item in index.transform(snapshot_features_v3.reference_rows_for_model(query_rows))
    }


def metric_dict(rows: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    truth = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
    estimated = np.asarray(predictions, dtype=float)
    if len(truth) != len(estimated) or not np.isfinite(truth).all() or (truth <= 0).any():
        raise ValueError("Metrics require aligned positive targets")
    if not np.isfinite(estimated).all():
        raise ValueError("Metrics require finite predictions")
    absolute_error = np.abs(estimated - truth)
    ape_pct = absolute_error / truth * 100.0
    total = float(np.sum((truth - np.mean(truth)) ** 2))
    return {
        "N": int(len(rows)),
        "MAPE_pct": float(np.mean(ape_pct)),
        "MdAPE_pct": float(np.median(ape_pct)),
        "MAE_vnd": float(np.mean(absolute_error)),
        "MdAE_vnd": float(np.median(absolute_error)),
        "R2": float(1.0 - np.sum((estimated - truth) ** 2) / total)
        if len(rows) >= 2 and total > 0
        else None,
        "within_10_pct": float(np.mean(ape_pct <= 10.0) * 100.0),
        "within_20_pct": float(np.mean(ape_pct <= 20.0) * 100.0),
        "p90_APE_pct": float(np.quantile(ape_pct, 0.90)),
        "p95_APE_pct": float(np.quantile(ape_pct, 0.95)),
        "p99_APE_pct": float(np.quantile(ape_pct, 0.99)),
        "max_APE_pct": float(np.max(ape_pct)),
    }


def prediction_records(
    rows: list[dict[str, Any]], predictions: np.ndarray, *, variant: str,
    fold: int | None, reference_fit_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    result = []
    support = reference_support(reference_fit_rows, rows)
    for row, prediction in zip(rows, predictions, strict=True):
        ref = support.get(str(row["observation_id"]), {})
        geo_status = (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status")
        result.append(
            {
                "observation_id": row["observation_id"],
                "source_listing_id": row.get("source_listing_id"),
                "property_cluster_id": row.get("property_cluster_id"),
                "partition": row.get("partition"),
                "variant": variant,
                "fold": fold,
                "asking_price_vnd": float(row["asking_price_vnd"]),
                "prediction_vnd": float(prediction),
                "city": row.get("city"),
                "geo_scope": "GEO_present" if geo_status == "listing_valid" else "GEO_missing",
                "reference_fallback_level": ref.get("fallback_level"),
                "reference_support_clusters": int(ref.get("support_cluster_count", 0)),
            }
        )
    return result


def grouped_metrics(
    rows: list[dict[str, Any]], predictions: np.ndarray, *, group_field: str
) -> dict[str, Any]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if group_field == "geo_scope":
            key = "GEO_present" if (row.get("_geo_coordinate") or {}).get(
                "coordinate_resolution_status"
            ) == "listing_valid" else "GEO_missing"
        elif group_field == "support":
            ref = row.get("_luna_reference_support", 0)
            key = "support_ge5" if float(ref) >= 5 else "support_lt5"
        else:
            key = str(row.get(group_field) or "UNKNOWN")
        groups.setdefault(key, []).append(index)
    result = {}
    for key, indices in sorted(groups.items()):
        result[key] = metric_dict([rows[i] for i in indices], predictions[indices])
    return result


def cluster_bootstrap(
    rows: list[dict[str, Any]], base_predictions: np.ndarray, candidate_predictions: np.ndarray,
    *, seed: int = 42, n_bootstrap: int = 500
) -> dict[str, Any]:
    clusters: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        clusters.setdefault(str(row["property_cluster_id"]), []).append(index)
    cluster_keys = sorted(clusters)
    rng = np.random.default_rng(seed)
    deltas_mape: list[float] = []
    deltas_mae: list[float] = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(cluster_keys, size=len(cluster_keys), replace=True)
        indices = [index for cluster in sampled for index in clusters[cluster]]
        truth = np.asarray([float(rows[i]["asking_price_vnd"]) for i in indices])
        base = base_predictions[indices]
        candidate = candidate_predictions[indices]
        deltas_mape.append(
            float(np.mean(np.abs(candidate - truth) / truth * 100.0)
                  - np.mean(np.abs(base - truth) / truth * 100.0))
        )
        deltas_mae.append(
            float(np.mean(np.abs(candidate - truth)) - np.mean(np.abs(base - truth)))
        )
    base_metrics = metric_dict(rows, base_predictions)
    candidate_metrics = metric_dict(rows, candidate_predictions)
    return {
        "N": len(rows),
        "clusters": len(cluster_keys),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "pairing": "same property_cluster resample for U0 and candidate",
        "candidate_metrics": candidate_metrics,
        "base_metrics": base_metrics,
        "observed_delta": {
            "MAPE_pct": candidate_metrics["MAPE_pct"] - base_metrics["MAPE_pct"],
            "MAE_vnd": candidate_metrics["MAE_vnd"] - base_metrics["MAE_vnd"],
        },
        "delta_ci_95": {
            "MAPE_pct": [float(np.quantile(deltas_mape, 0.025)), float(np.quantile(deltas_mape, 0.975))],
            "MAE_vnd": [float(np.quantile(deltas_mae, 0.025)), float(np.quantile(deltas_mae, 0.975))],
        },
    }


def anchor_parity(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    comparisons = {}
    passed = True
    for metric, tolerance_key in (
        ("MAPE_pct", "mape_pct_abs"),
        ("MdAPE_pct", "mdape_pct_abs"),
        ("MAE_vnd", "mae_vnd_abs"),
        ("p90_APE_pct", "p90_ape_pct_abs"),
        ("p95_APE_pct", "p95_ape_pct_abs"),
    ):
        observed = float(actual[metric])
        locked = float(expected[metric])
        delta = observed - locked
        within = abs(delta) <= ANCHOR_TOLERANCE[tolerance_key]
        passed = passed and within
        comparisons[metric] = {
            "observed": observed,
            "locked": locked,
            "delta": delta,
            "tolerance": ANCHOR_TOLERANCE[tolerance_key],
            "within_tolerance": within,
        }
    return {"status": "PASS" if passed else "FAIL", "comparisons": comparisons}
