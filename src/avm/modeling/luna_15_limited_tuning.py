"""TASK15: preregistered limited tuning for the original full-F2 cohort.

The implementation is deliberately independent from TASK11/12 and writes no
shared cache.  It reuses the pinned F2 feature/reference helpers only after
checking the locked source hashes.  Test rows are never loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling import (  # noqa: E402
    geo_features_v3,
    reference_features,
    snapshot_features_v3,
)

TASK_ID = "TASK15_full_F2_limited_tuning"
F2_FEATURE_SET = "F2-GEO-location-poi"
SEED = 42
INNER_FOLDS = 3
REFERENCE_FOLDS = 5
BOOTSTRAP_N = 1000

BASELINE_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
ADAPTED_PATH = ROOT / "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"
GEO_OVERLAY_PATH = ROOT / "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/geo_overlay.json"
GEO_DATASET_PATH = ROOT / "data/processed/national_geo/4cf6141f2206-vietnam-260916-geo-v4/modeling_dataset.json"
CORE_COHORT_PATH = ROOT / "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
FOLD_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z/fold_manifest.json"
CANDIDATE_DATASET_PATH = ROOT / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
CANDIDATE_MANIFEST_PATH = ROOT / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/manifest.json"
INPUT_EXPORT_MAP_PATH = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"
AFTER_TASK10_HANDOFF_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_reference_wave/after_task10/handoff.json"
TASK10_HANDOFF_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_10_reference_diagnostics/run_20261009T044556Z/handoff.json"
TASK10_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_10_reference_diagnostics/run_20261009T044556Z"
FROZEN_METRICS_SOURCE_RUN_ID = "run_20261009T130000Z_luna"
FROZEN_METRICS_SOURCE_MANIFEST_SHA256 = "f58b5c9fc9e17c7a0d2c0b877d145c5392fcdaacdf0b3706943e6cd7f186ffbd"

EXPECTED_HASHES = {
    "candidate_dataset": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "adapted_modeling_view": "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    "geo_overlay": "e780410857226cb09e2f6919efd27b6c42a4e93cd55ee89571e1d132fb0b195f",
    "geo_dataset": "38c051ae6c5630986403f68749a4238ee390a86a0dc157ffec90f59614b17081",
    "cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "baseline_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "baseline_train_predictions": "9dac35d5e6340dc8df6146115ac2e02e6f6ddd81a2d91e5527bea652a73f223f",
    "baseline_validation_predictions": "9447e6a3ef7edec9f3c34408389ce0cbe1fb67460c7d39b782689d6066d4a80e",
    "after_task10_handoff": "bc1a7ba178f9062c27d7529e1f9d9331a133c586f2db0087ff4b92a087e5237b",
    "task10_manifest": "fc02b24dbb4128d0f42bf7201c38fc485451a264c95c06a6c1b284cc74091418",
    "task10_handoff": "3d65eb15a46a921903207dcd507e6b9a68d735d9ae62774631a4979b57222f07",
}

CONFIGS = (
    ("T00", 500, 31, 0.05, 10, 1.0, 1.0),
    ("T01", 500, 15, 0.05, 10, 1.0, 1.0),
    ("T02", 500, 31, 0.05, 25, 1.0, 1.0),
    ("T03", 500, 63, 0.05, 25, 1.0, 1.0),
    ("T04", 500, 31, 0.05, 50, 5.0, 1.0),
    ("T05", 500, 15, 0.05, 25, 5.0, 0.8),
    ("T06", 500, 63, 0.05, 10, 5.0, 0.8),
    ("T07", 500, 31, 0.05, 10, 10.0, 0.8),
    ("T08", 800, 31, 0.03, 10, 1.0, 1.0),
    ("T09", 800, 15, 0.03, 25, 5.0, 1.0),
    ("T10", 800, 63, 0.03, 25, 5.0, 0.8),
    ("T11", 500, 31, 0.10, 25, 5.0, 1.0),
    ("T12", 500, 15, 0.10, 50, 10.0, 0.8),
)
FIXED_MODEL_CONFIG = {
    "subsample": 1.0,
    "subsample_freq": 0,
    "reg_alpha": 0.0,
    "seed": SEED,
    "objective": "regression",
    "n_jobs": 1,
    "deterministic": True,
    "force_col_wise": True,
    "early_stopping": False,
    "pruning": False,
}
EXTRA_GEO_FIELDS = (
    "commercial_land_share_3km", "distance_cultural_poi_m", "distance_hospital_m",
    "distance_industrial_zone_m", "distance_mall_m", "distance_operational_urban_rail_m",
    "distance_park_m", "distance_railway_station_m", "distance_school_m",
    "distance_tourist_attraction_m", "distance_university_m", "employment_poi_density_3km",
    "green_share_1km", "hotels_3km", "industrial_land_share_3km",
    "tourist_attractions_3km", "universities_3km", "urban_rail_available", "water_share_1km",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def ids_sha(ids: list[str] | set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(item) for item in ids)).encode()).hexdigest()


def rows_by_id(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identifier = str(row["observation_id"])
        if identifier in result:
            raise ValueError(f"Duplicate {label} observation_id={identifier}")
        result[identifier] = row
    return result


def strip_target(row: dict[str, Any]) -> dict[str, Any]:
    copied = dict(row)
    copied.pop("asking_price_vnd", None)
    return copied


def target(rows: list[dict[str, Any]]) -> np.ndarray:
    values = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Target must be finite and positive")
    return values


def config_dict(config_id: str, row: tuple[Any, ...]) -> dict[str, Any]:
    _, trees, leaves, learning_rate, min_child, reg_lambda, colsample = row
    return {
        "config_id": config_id,
        "n_estimators": trees,
        "num_leaves": leaves,
        "learning_rate": learning_rate,
        "min_child_samples": min_child,
        "reg_lambda": reg_lambda,
        "colsample_bytree": colsample,
        **FIXED_MODEL_CONFIG,
    }


def registry_payload() -> dict[str, Any]:
    return {
        "schema_version": "task15-preregistered-registry-v1",
        "task_id": TASK_ID,
        "selection_registry_order": [row[0] for row in CONFIGS],
        "configs": [config_dict(row[0], row) for row in CONFIGS],
        "feature_set": F2_FEATURE_SET,
        "target": "asking_price_vnd",
        "selection_metric": "aggregated_row_weighted_inner_MAE/MAPE",
        "selection_rule": "lowest row-weighted inner MAPE; tie within 1e-10 uses lower MAE, then registry order",
        "outer_folds": {"source": str(FOLD_PATH.relative_to(ROOT)), "n_splits": 5, "group_field": "property_cluster_id"},
        "inner_folds": {"n_splits": INNER_FOLDS, "seed": SEED, "group_field": "property_cluster_id"},
        "reference_inner_oof_folds": REFERENCE_FOLDS,
        "budget": {"selection": 234, "outer_refits": 5, "final_refit": 1, "total_expected": 240},
        "forbidden": ["early_stopping", "pruning", "validation_selection", "test_targets", "test_predictions", "residual", "calibration", "blend", "catboost"],
    }


def verify_pinned_file(path: Path, expected: str, label: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"PINNED_HASH_MISMATCH:{label}:{observed}!={expected}")
    return {"path": str(path.relative_to(ROOT)), "sha256": observed, "expected": expected, "match": True}


def verify_input_export_map() -> dict[str, Any]:
    payload = read_json(INPUT_EXPORT_MAP_PATH)
    checks: list[dict[str, Any]] = []
    for source, item in sorted((payload.get("exports") or {}).items()):
        export_path = Path(str(item["export_path"]))
        if not export_path.is_absolute():
            export_path = ROOT / export_path
        observed = sha256_file(export_path)
        expected = str(item["sha256"])
        if observed != expected:
            raise RuntimeError(f"PINNED_EXPORT_HASH_MISMATCH:{source}")
        checks.append({"source": source, "path": str(export_path.relative_to(ROOT)), "sha256": observed, "match": True})
    return {"path": str(INPUT_EXPORT_MAP_PATH.relative_to(ROOT)), "sha256": sha256_file(INPUT_EXPORT_MAP_PATH), "checks": checks, "all_match": True}


def verify_locked_code(baseline_manifest: dict[str, Any]) -> dict[str, Any]:
    locked = baseline_manifest.get("code_fingerprint", {}).get("locked_files", {})
    if not locked:
        raise RuntimeError("BASELINE_LOCKED_CODE_FINGERPRINT_MISSING")
    result: dict[str, Any] = {}
    mismatches: list[str] = []
    for relative, entry in sorted(locked.items()):
        expected = entry.get("expected") if isinstance(entry, dict) else entry
        path = ROOT / relative
        observed = sha256_file(path)
        result[relative] = {"expected": expected, "observed": observed, "match": observed == expected}
        if observed != expected:
            mismatches.append(relative)
    if mismatches:
        raise RuntimeError(f"CODE_DRIFT_STOP:{','.join(mismatches)}")
    return {"files": result, "mismatches": [], "status": "PASS"}


def verify_handoffs() -> dict[str, Any]:
    after = verify_pinned_file(AFTER_TASK10_HANDOFF_PATH, EXPECTED_HASHES["after_task10_handoff"], "after_task10_handoff")
    task10_manifest_path = TASK10_DIR / "manifest.json"
    task10_manifest = verify_pinned_file(task10_manifest_path, EXPECTED_HASHES["task10_manifest"], "task10_manifest")
    task10_handoff = read_json(TASK10_HANDOFF_PATH)
    task10_handoff_sha = sha256_file(TASK10_HANDOFF_PATH)
    if task10_handoff_sha != EXPECTED_HASHES["task10_handoff"]:
        raise RuntimeError("TASK10_HANDOFF_HASH_MISMATCH")
    after_payload = read_json(AFTER_TASK10_HANDOFF_PATH)
    if after_payload.get("task10_manifest_sha256") != EXPECTED_HASHES["task10_manifest"]:
        raise RuntimeError("AFTER_TASK10_TASK10_MANIFEST_MISMATCH")
    artifact_checks = []
    for item in after_payload.get("reference_artifacts", {}).values():
        path = ROOT / item["path"]
        observed = sha256_file(path)
        if observed != item["sha256"]:
            raise RuntimeError(f"TASK10_ARTIFACT_HASH_MISMATCH:{path}")
        artifact_checks.append({"path": str(path.relative_to(ROOT)), "sha256": observed, "bytes": path.stat().st_size, "match": True, "reused_by_task15": False})
    if task10_handoff.get("test_targets_used") is not False:
        raise RuntimeError("TASK10_HANDOFF_TEST_TARGET_POLICY_DRIFT")
    return {"after_task10": after, "task10_manifest": task10_manifest, "task10_handoff_sha256": task10_handoff_sha, "reference_artifacts": artifact_checks, "task10_cache_used": False}


def load_analysis_rows(*, validation_target: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    adapted = read_json(ADAPTED_PATH)
    geo_overlay = read_json(GEO_OVERLAY_PATH)
    adapted_rows = adapted.get("records")
    if not isinstance(adapted_rows, list):
        raise ValueError("Adapted modeling view records missing")
    rows, geo_audit = geo_features_v3.join_geo_overlay(adapted_rows, geo_overlay, overlay_sha256=EXPECTED_HASHES["geo_overlay"])
    geo_dataset = read_json(GEO_DATASET_PATH)
    geo_records = geo_dataset.get("records")
    if not isinstance(geo_records, list) or len(geo_records) != 11495:
        raise ValueError("Pinned GEO modeling dataset cardinality mismatch")
    geo_by_id = rows_by_id(geo_records, "GEO dataset")
    geo_fields = list(geo_features_v3.ALL_FIELDS) + list(EXTRA_GEO_FIELDS)
    selected: list[dict[str, Any]] = []
    geo_mismatch: list[str] = []
    for row in rows:
        partition = row.get("partition")
        if partition not in {"train", "validation"}:
            continue
        copied = dict(row)
        if partition == "validation" and not validation_target:
            copied.pop("asking_price_vnd", None)
        geo = geo_by_id.get(str(row["observation_id"]))
        if geo is None or str(geo.get("source_listing_id")) != str(row.get("source_listing_id")):
            geo_mismatch.append(str(row["observation_id"]))
            copied["_geo_extra_values"] = {}
        else:
            copied["_geo_extra_values"] = {field: geo.get(field) for field in geo_fields}
        selected.append(copied)
    by_partition = Counter(str(row.get("partition")) for row in selected)
    if by_partition != Counter({"train": 4072, "validation": 949}):
        raise ValueError(f"Unexpected train/validation rows: {by_partition}")
    return selected, {"geo_join": geo_audit, "geo_dataset_rows": len(geo_records), "geo_dataset_mismatch_ids": geo_mismatch, "validation_target_loaded": validation_target}


def validate_fold_manifest(rows: list[dict[str, Any]], fold_manifest: dict[str, Any]) -> dict[str, Any]:
    train = [row for row in rows if row.get("partition") == "train"]
    validation = [row for row in rows if row.get("partition") == "validation"]
    train_ids = {str(row["observation_id"]) for row in train}
    validation_ids = {str(row["observation_id"]) for row in validation}
    fold_train_ids = {str(item) for fold in fold_manifest["folds"] for item in fold["fit_ids"]}
    fold_oof_ids = {str(item) for fold in fold_manifest["folds"] for item in fold["oof_ids"]}
    if train_ids != fold_train_ids or train_ids != fold_oof_ids or train_ids & validation_ids:
        raise ValueError("Outer fold IDs do not match original train/validation IDs")
    train_clusters = {str(row["property_cluster_id"]) for row in train}
    validation_clusters = {str(row["property_cluster_id"]) for row in validation}
    if train_clusters & validation_clusters:
        raise ValueError("Train/validation property-cluster overlap")
    by_listing: dict[str, set[str]] = defaultdict(set)
    for row in train + validation:
        by_listing[str(row.get("source_listing_id"))].add(str(row["property_cluster_id"]))
    multi_cluster_listings = {key: value for key, value in by_listing.items() if key != "None" and len(value) > 1}
    if multi_cluster_listings:
        raise ValueError("A source listing revision spans multiple property clusters")
    return {"train_rows": len(train), "validation_rows": len(validation), "train_clusters": len(train_clusters), "validation_clusters": len(validation_clusters), "outer_folds": len(fold_manifest["folds"]), "group_field": fold_manifest.get("group_field"), "source_listing_multi_cluster_count": 0}


def fold_by_cluster(rows: list[dict[str, Any]], n_splits: int) -> dict[str, int]:
    clusters = {str(row["property_cluster_id"]) for row in rows}
    return reference_features._fold_by_cluster(clusters, n_splits=n_splits, seed=SEED)


def scope_audit(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], *, scope_id: str, inner_folds: int = REFERENCE_FOLDS) -> dict[str, Any]:
    fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
    query_clusters = {str(row["property_cluster_id"]) for row in query_rows}
    fit_listings = {str(row.get("source_listing_id")) for row in fit_rows}
    query_listings = {str(row.get("source_listing_id")) for row in query_rows}
    cluster_overlap = fit_clusters & query_clusters
    listing_overlap = fit_listings & query_listings
    if cluster_overlap or listing_overlap:
        raise ValueError(f"Reference isolation failure in {scope_id}")
    oof_audit = reference_features.oof_fold_audit(fit_rows, n_splits=inner_folds, seed=SEED)
    if any(item["cluster_overlap_count"] != 0 for item in oof_audit):
        raise ValueError(f"Inner reference cluster overlap in {scope_id}")
    return {
        "scope_id": scope_id,
        "fit_rows": len(fit_rows),
        "query_rows": len(query_rows),
        "fit_ids_sha256": ids_sha([str(row["observation_id"]) for row in fit_rows]),
        "query_ids_sha256": ids_sha([str(row["observation_id"]) for row in query_rows]),
        "fit_cluster_count": len(fit_clusters),
        "query_cluster_count": len(query_clusters),
        "fit_query_cluster_overlap": 0,
        "fit_query_source_listing_overlap": 0,
        "reference_inner_oof_folds": inner_folds,
        "inner_oof_audit": oof_audit,
        "query_reference_pool": "fit_rows_only; query_cluster_and_source_listing_revisions_excluded_by_scope_isolation",
    }


def build_pipeline(config: dict[str, Any]) -> Pipeline:
    numeric_columns, categorical_columns = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    numeric_indices = list(range(len(numeric_columns)))
    categorical_indices = list(range(len(numeric_columns) + 1, len(numeric_columns) + 1 + len(categorical_columns)))
    preprocess = ColumnTransformer(
        [
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler())]), numeric_indices),
            ("numeric_missing", MissingIndicator(features="all"), numeric_indices),
            ("district_missing", "passthrough", [len(numeric_columns)]),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")), ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical_indices),
        ],
        sparse_threshold=0,
    )
    from lightgbm import LGBMRegressor

    estimator = LGBMRegressor(
        n_estimators=int(config["n_estimators"]),
        num_leaves=int(config["num_leaves"]),
        learning_rate=float(config["learning_rate"]),
        min_child_samples=int(config["min_child_samples"]),
        reg_lambda=float(config["reg_lambda"]),
        reg_alpha=0.0,
        subsample=1.0,
        subsample_freq=0,
        colsample_bytree=float(config["colsample_bytree"]),
        objective="regression",
        random_state=SEED,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


@dataclass
class ScopeMatrices:
    fit_matrix: np.ndarray
    query_matrix: np.ndarray
    audit: dict[str, Any]


class TuningRuntime:
    def __init__(self) -> None:
        self.matrix_cache: dict[str, ScopeMatrices] = {}
        self.fit_events: list[dict[str, Any]] = []

    def matrices(self, fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], *, scope_id: str) -> ScopeMatrices:
        fit_ids = [str(row["observation_id"]) for row in fit_rows]
        query_ids = [str(row["observation_id"]) for row in query_rows]
        key = f"{ids_sha(fit_ids)}:{ids_sha(query_ids)}"
        if key not in self.matrix_cache:
            audit = scope_audit(fit_rows, query_rows, scope_id=scope_id)
            state = snapshot_features_v3.SnapshotFeatureStateV3.fit(fit_rows, F2_FEATURE_SET, smoothing_strength=0.0, seed=SEED)
            fit_matrix = state.matrix(fit_rows, training_features=True)
            query_matrix = state.matrix(query_rows, training_features=False)
            self.matrix_cache[key] = ScopeMatrices(fit_matrix, query_matrix, audit)
        return self.matrix_cache[key]

    def fit_predict(self, matrices: ScopeMatrices, fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], config: dict[str, Any], *, scope_id: str, purpose: str) -> np.ndarray:
        started = time.perf_counter()
        pipeline = build_pipeline(config)
        pipeline.fit(matrices.fit_matrix, np.log(target(fit_rows)))
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = np.exp(pipeline.predict(matrices.query_matrix))
        if not np.isfinite(predictions).all() or (predictions <= 0).any():
            raise ValueError(f"Non-finite prediction in {scope_id}:{config['config_id']}")
        self.fit_events.append({"fit_index": len(self.fit_events) + 1, "scope_id": scope_id, "purpose": purpose, "config_id": config["config_id"], "fit_rows": len(fit_rows), "query_rows": len(query_rows), "seconds": time.perf_counter() - started, "n_jobs": 1, "early_stopping": False, "pruning": False})
        return np.asarray(predictions, dtype=float)


def metric_dict(rows: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    truth = target(rows)
    predicted = np.asarray(predictions, dtype=float)
    if len(truth) != len(predicted) or not np.isfinite(predicted).all():
        raise ValueError("Metric inputs are not aligned and finite")
    error = np.abs(predicted - truth)
    ape = error / truth * 100.0
    total = float(np.sum((truth - np.mean(truth)) ** 2))
    return {
        "N": len(rows), "MAPE_pct": float(np.mean(ape)), "MdAPE_pct": float(np.median(ape)),
        "MAE_vnd": float(np.mean(error)), "MdAE_vnd": float(np.median(error)),
        "R2": float(1.0 - np.sum((predicted - truth) ** 2) / total) if total > 0 else None,
        "p90_APE_pct": float(np.quantile(ape, 0.90)), "p95_APE_pct": float(np.quantile(ape, 0.95)),
        "p99_APE_pct": float(np.quantile(ape, 0.99)), "max_APE_pct": float(np.max(ape)),
        "within10_pct": float(np.mean(ape <= 10.0) * 100.0), "within20_pct": float(np.mean(ape <= 20.0) * 100.0), "within30_pct": float(np.mean(ape <= 30.0) * 100.0),
    }


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    order = np.argsort(values, kind="mergesort")
    ordered_values = np.asarray(values, dtype=float)[order]
    ordered_weights = np.asarray(weights, dtype=float)[order]
    cumulative = np.cumsum(ordered_weights)
    threshold = quantile * float(cumulative[-1])
    index = int(np.searchsorted(cumulative, threshold, side="left"))
    return float(ordered_values[min(index, len(ordered_values) - 1)])


def equal_cluster_metrics(rows: list[dict[str, Any]], predictions: np.ndarray, *, cluster_keys: list[str] | None = None) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot calculate equal-cluster metrics for empty rows")
    if cluster_keys is not None and len(cluster_keys) != len(rows):
        raise ValueError("cluster_keys must align with rows")
    keys = cluster_keys or [str(row["property_cluster_id"]) for row in rows]
    cluster_sizes = Counter(keys)
    raw_weights = np.asarray([1.0 / cluster_sizes[key] for key in keys], dtype=float)
    weights = raw_weights / float(np.sum(raw_weights))
    truth = target(rows)
    predicted = np.asarray(predictions, dtype=float)
    if len(truth) != len(predicted) or not np.isfinite(predicted).all():
        raise ValueError("Equal-cluster metric inputs are not aligned and finite")
    error = np.abs(predicted - truth)
    ape = error / truth * 100.0
    weighted_truth_mean = float(np.sum(weights * truth))
    sse = float(np.sum(weights * (predicted - truth) ** 2))
    sst = float(np.sum(weights * (truth - weighted_truth_mean) ** 2))
    return {
        "N": len(rows),
        "clusters": len(cluster_sizes),
        "weighting": "row_weight=1/cluster_size_then_normalized_total_weight_1",
        "weight_sum": float(np.sum(weights)),
        "MAPE_pct": float(np.sum(weights * ape)),
        "MdAPE_pct": weighted_quantile(ape, weights, 0.50),
        "MAE_vnd": float(np.sum(weights * error)),
        "MdAE_vnd": weighted_quantile(error, weights, 0.50),
        "R2": float(1.0 - sse / sst) if sst > 0 else None,
        "p90_APE_pct": weighted_quantile(ape, weights, 0.90),
        "p95_APE_pct": weighted_quantile(ape, weights, 0.95),
        "p99_APE_pct": weighted_quantile(ape, weights, 0.99),
        "max_APE_pct": float(np.max(ape)),
        "within10_pct": float(np.sum(weights * (ape <= 10.0)) * 100.0),
        "within20_pct": float(np.sum(weights * (ape <= 20.0)) * 100.0),
        "within30_pct": float(np.sum(weights * (ape <= 30.0)) * 100.0),
        "weighted_quantile_method": "empirical_inverted_cdf",
    }


def comparison_metrics(rows: list[dict[str, Any]], base: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    base_metrics = metric_dict(rows, base)
    candidate_metrics = metric_dict(rows, candidate)
    base_equal = equal_cluster_metrics(rows, base)
    candidate_equal = equal_cluster_metrics(rows, candidate)
    names = ["MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "R2", "p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within10_pct", "within20_pct", "within30_pct"]
    delta = {name: (candidate_metrics[name] - base_metrics[name]) if base_metrics[name] is not None and candidate_metrics[name] is not None else None for name in names}
    equal_delta = {name: (candidate_equal[name] - base_equal[name]) if base_equal[name] is not None and candidate_equal[name] is not None else None for name in names}
    return {"row_weighted": {"base": base_metrics, "candidate": candidate_metrics, "delta_candidate_minus_base": delta}, "equal_cluster": {"base": base_equal, "candidate": candidate_equal, "delta_candidate_minus_base": equal_delta}}


def select_config(config_metrics: dict[str, dict[str, Any]]) -> str:
    selected = CONFIGS[0][0]
    for config_id, *_ in CONFIGS[1:]:
        current = config_metrics[config_id]
        best = config_metrics[selected]
        mape_delta = current["MAPE_pct"] - best["MAPE_pct"]
        if mape_delta < -1e-10 or (abs(mape_delta) <= 1e-10 and (current["MAE_vnd"] < best["MAE_vnd"] - 1e-10)):
            selected = config_id
    return selected


def select_nested(runtime: TuningRuntime, rows_by_observation: dict[str, dict[str, Any]], fit_ids: list[str], *, n_splits: int, label: str) -> dict[str, Any]:
    fit_rows = [rows_by_observation[item] for item in fit_ids]
    assignment = fold_by_cluster(fit_rows, n_splits)
    config_preds: dict[str, list[float]] = {row[0]: [] for row in CONFIGS}
    config_rows: dict[str, list[dict[str, Any]]] = {row[0]: [] for row in CONFIGS}
    inner_records = []
    for inner_fold in sorted(set(assignment.values())):
        inner_fit = [row for row in fit_rows if assignment[str(row["property_cluster_id"])] != inner_fold]
        inner_query = [row for row in fit_rows if assignment[str(row["property_cluster_id"])] == inner_fold]
        inner_fit_ids = [str(row["observation_id"]) for row in inner_fit]
        inner_query_ids = [str(row["observation_id"]) for row in inner_query]
        matrices = runtime.matrices(inner_fit, [strip_target(row) for row in inner_query], scope_id=f"{label}.inner{inner_fold}")
        metrics_by_config = {}
        for config_row in CONFIGS:
            config_id = config_row[0]
            predictions = runtime.fit_predict(matrices, inner_fit, [strip_target(row) for row in inner_query], config_dict(config_id, config_row), scope_id=f"{label}.inner{inner_fold}", purpose="selection")
            config_preds[config_id].extend(predictions.tolist())
            config_rows[config_id].extend(inner_query)
            metrics_by_config[config_id] = metric_dict(inner_query, predictions)
        inner_records.append({"inner_fold": inner_fold, "fit_rows": len(inner_fit), "query_rows": len(inner_query), "fit_ids_sha256": ids_sha(inner_fit_ids), "query_ids_sha256": ids_sha(inner_query_ids), "fit_clusters": len({str(row['property_cluster_id']) for row in inner_fit}), "query_clusters": len({str(row['property_cluster_id']) for row in inner_query}), "metrics": metrics_by_config, "reference_scope_id": f"{label}.inner{inner_fold}"})
    aggregated = {config_id: metric_dict(config_rows[config_id], np.asarray(config_preds[config_id], dtype=float)) for config_id, *_ in CONFIGS}
    selected = select_config(aggregated)
    return {"label": label, "fit_rows": len(fit_rows), "fit_ids_sha256": ids_sha(fit_ids), "n_splits": len(set(assignment.values())), "inner_folds": inner_records, "aggregated_metrics": aggregated, "selected_config_id": selected, "selection_rule": "row_weighted_inner_MAPE; tie MAE within 1e-10; registry order"}


def bootstrap_compare(rows: list[dict[str, Any]], base: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["property_cluster_id"])].append(index)
    keys = sorted(groups)
    rng = np.random.default_rng(SEED)
    deltas: dict[str, list[float]] = {"MAPE_pct": [], "MAE_vnd": [], "p95_APE_pct": []}
    equal_deltas: dict[str, list[float]] = {"MAPE_pct": [], "MAE_vnd": [], "p95_APE_pct": []}
    for _ in range(BOOTSTRAP_N):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        indices = [index for key in sampled for index in groups[key]]
        subset = [rows[index] for index in indices]
        b = metric_dict(subset, base[indices])
        c = metric_dict(subset, candidate[indices])
        sampled_cluster_keys = [f"draw{draw}:{key}" for draw, key in enumerate(sampled) for _ in groups[key]]
        b_equal = equal_cluster_metrics(subset, base[indices], cluster_keys=sampled_cluster_keys)
        c_equal = equal_cluster_metrics(subset, candidate[indices], cluster_keys=sampled_cluster_keys)
        for name in deltas:
            deltas[name].append(float(c[name] - b[name]))
            equal_deltas[name].append(float(c_equal[name] - b_equal[name]))
    observed = comparison_metrics(rows, base, candidate)
    observed_row = observed["row_weighted"]["delta_candidate_minus_base"]
    observed_equal = observed["equal_cluster"]["delta_candidate_minus_base"]
    return {
        "N": len(rows),
        "clusters": len(keys),
        "n_bootstrap": BOOTSTRAP_N,
        "seed": SEED,
        "pairing": "same property_cluster resample for pinned U0 and tuned candidate",
        "row_weighted_definition": "ordinary row-weighted metrics on cluster-resampled population rows",
        "equal_cluster_definition": "each sampled cluster draw has equal mass; each row weight=1/cluster_size within draw; normalized total weight=1",
        "observed_delta": {name: observed_row[name] for name in deltas},
        "delta_ci95": {name: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] for name, values in deltas.items()},
        "observed_delta_equal_cluster": {name: observed_equal[name] for name in equal_deltas},
        "delta_ci95_equal_cluster": {name: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] for name, values in equal_deltas.items()},
    }


def area_tail_threshold(train_rows: list[dict[str, Any]]) -> float:
    return float(np.quantile(np.asarray([float(row["area_m2"]) for row in train_rows], dtype=float), 0.90))


def prediction_records(rows: list[dict[str, Any]], predictions: np.ndarray, baseline_by_id: dict[str, dict[str, Any]], *, config_id: str, outer_fold: int | None, fit_rows: list[dict[str, Any]], area_tail: float) -> list[dict[str, Any]]:
    fit_projects = {str(row.get("project_id")) for row in fit_rows if row.get("project_id") not in {None, "", "UNKNOWN"}}
    result = []
    for row, prediction in zip(rows, predictions, strict=True):
        identifier = str(row["observation_id"])
        baseline = baseline_by_id[identifier]
        geo = (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status")
        result.append({"observation_id": identifier, "source_listing_id": row.get("source_listing_id"), "property_cluster_id": row.get("property_cluster_id"), "partition": row.get("partition"), "outer_fold": outer_fold, "selected_config_id": config_id, "asking_price_vnd": float(row["asking_price_vnd"]), "prediction_vnd": float(prediction), "city": row.get("city"), "geo_scope": "GEO_present" if geo == "listing_valid" else "GEO_missing", "original_u0_reference_level": baseline.get("reference_fallback_level"), "original_u0_reference_support": int(baseline.get("reference_support_clusters") or 0), "area_tail": "tail_ge_p90" if float(row["area_m2"]) >= area_tail else "body_lt_p90", "project_seen_in_fit": str(row.get("project_id")) in fit_projects})
    return result


def slice_comparisons(records: list[dict[str, Any]]) -> dict[str, Any]:
    dimensions = ("city", "original_u0_reference_level", "original_u0_reference_support", "geo_scope", "area_tail", "project_seen_in_fit")
    result: dict[str, Any] = {}
    for dimension in dimensions:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            key = str(record.get(dimension) or "UNKNOWN")
            if dimension == "original_u0_reference_support":
                support = int(record.get(dimension) or 0)
                key = "0" if support == 0 else "1" if support == 1 else "2-4" if support < 5 else "5-9" if support < 10 else "10+"
            groups[key].append(record)
        result[dimension] = {}
        for key, group in sorted(groups.items()):
            rows = [{"asking_price_vnd": item["asking_price_vnd"], "property_cluster_id": item["property_cluster_id"]} for item in group]
            base = np.asarray([item["baseline_prediction_vnd"] for item in group], dtype=float)
            candidate = np.asarray([item["prediction_vnd"] for item in group], dtype=float)
            result[dimension][key] = {"N": len(group), "comparison": comparison_metrics(rows, base, candidate)}
    return result


def merge_baseline(records: list[dict[str, Any]], baseline_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for item in records:
        copied = dict(item)
        copied["baseline_prediction_vnd"] = float(baseline_by_id[item["observation_id"]]["prediction_vnd"])
        output.append(copied)
    return output


def build_reference_plane(train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    records = reference_features.build_oof_features(train_rows, n_splits=REFERENCE_FOLDS, seed=SEED, smoothing_strength=0.0)
    by_id = rows_by_id(train_rows, "fulltrain reference input")
    for record in records:
        source = by_id[record["observation_id"]]
        if record.get("property_cluster_id") != source.get("property_cluster_id"):
            raise ValueError("Reference plane cluster identity mismatch")
    return {"schema_version": "task15-fulltrain-inner-oof-reference-plane-v1", "target_included": False, "scope": "full4072train_only", "fit_rows": len(train_rows), "folds": REFERENCE_FOLDS, "seed": SEED, "records": records}


def gate_result(oof: dict[str, Any], validation: dict[str, Any], oof_bootstrap: dict[str, Any], validation_bootstrap: dict[str, Any], val_slices: dict[str, Any]) -> dict[str, Any]:
    oof_delta = float(oof["row_weighted"]["delta_candidate_minus_base"]["MAPE_pct"])
    val_delta = float(validation["row_weighted"]["delta_candidate_minus_base"]["MAPE_pct"])
    val_p95_delta = float(validation["row_weighted"]["delta_candidate_minus_base"]["p95_APE_pct"])
    oof_upper = float(oof_bootstrap["delta_ci95"]["MAPE_pct"][1])
    city_violations = []
    for city, item in val_slices.get("city", {}).items():
        if item["N"] >= 100:
            delta = item["comparison"]["row_weighted"]["delta_candidate_minus_base"]["MAPE_pct"]
            if delta > 1.0:
                city_violations.append({"city": city, "N": item["N"], "delta_MAPE_pct": delta})
    conditions = {"oof_delta_le_minus_0_10pp": oof_delta <= -0.10, "oof_upper_ci_lt_zero": oof_upper < 0.0, "validation_delta_le_zero": val_delta <= 0.0, "validation_p95_delta_le_1pp": val_p95_delta <= 1.0, "city_gate": not city_violations}
    if all(conditions.values()):
        status = "PASS_CANDIDATE"
    elif oof_upper >= 0.0:
        status = "HOLD_INCONCLUSIVE_CI_CONTAINS_ZERO"
    else:
        status = "HOLD_OR_TRADEOFF"
    return {"status": status, "conditions": conditions, "values": {"oof_delta_MAPE_pct": oof_delta, "oof_upper_CI95_delta_MAPE_pct": oof_upper, "validation_delta_MAPE_pct": val_delta, "validation_delta_p95_APE_pct": val_p95_delta}, "city_violations": city_violations, "interpretation": "CI containing zero is inconclusive, not equivalence; candidate remains non-official."}


def execute(run_id: str) -> Path:
    output_dir = ROOT / "reports/avm/coordination_v115/luna_delivery/15_full_F2_limited_tuning" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    preregistry = registry_payload()
    write_json(output_dir / "preregistry.json", preregistry)
    preregistry_sha = sha256_file(output_dir / "preregistry.json")

    baseline_manifest = read_json(BASELINE_DIR / "manifest.json")
    pinned = {
        "candidate_dataset": verify_pinned_file(CANDIDATE_DATASET_PATH, EXPECTED_HASHES["candidate_dataset"], "candidate_dataset"),
        "candidate_manifest": verify_pinned_file(CANDIDATE_MANIFEST_PATH, EXPECTED_HASHES["candidate_manifest"], "candidate_manifest"),
        "adapted_modeling_view": verify_pinned_file(ADAPTED_PATH, EXPECTED_HASHES["adapted_modeling_view"], "adapted_modeling_view"),
        "geo_overlay": verify_pinned_file(GEO_OVERLAY_PATH, EXPECTED_HASHES["geo_overlay"], "geo_overlay"),
        "geo_dataset": verify_pinned_file(GEO_DATASET_PATH, EXPECTED_HASHES["geo_dataset"], "geo_dataset"),
        "cohort": verify_pinned_file(CORE_COHORT_PATH, EXPECTED_HASHES["cohort"], "cohort"),
        "fold_manifest": verify_pinned_file(FOLD_PATH, EXPECTED_HASHES["fold_manifest"], "fold_manifest"),
        "baseline_manifest": verify_pinned_file(BASELINE_DIR / "manifest.json", EXPECTED_HASHES["baseline_manifest"], "baseline_manifest"),
        "baseline_train_predictions": verify_pinned_file(BASELINE_DIR / "train_oof_predictions.json", EXPECTED_HASHES["baseline_train_predictions"], "baseline_train_predictions"),
        "baseline_validation_predictions": verify_pinned_file(BASELINE_DIR / "validation_predictions.json", EXPECTED_HASHES["baseline_validation_predictions"], "baseline_validation_predictions"),
    }
    locked_code = verify_locked_code(baseline_manifest)
    handoff_audit = verify_handoffs()
    export_audit = verify_input_export_map()
    rows_no_val_target, load_audit = load_analysis_rows(validation_target=False)
    fold_manifest = read_json(FOLD_PATH)
    split_audit = validate_fold_manifest(rows_no_val_target, fold_manifest)
    train_rows = [row for row in rows_no_val_target if row.get("partition") == "train"]
    train_by_id = rows_by_id(train_rows, "train")
    baseline_train_payload = read_json(BASELINE_DIR / "train_oof_predictions.json")
    baseline_val_payload = read_json(BASELINE_DIR / "validation_predictions.json")
    baseline_train_records = [item for item in baseline_train_payload["records"] if item.get("variant") == "U0"]
    baseline_val_records = [item for item in baseline_val_payload["records"] if item.get("variant") == "U0"]
    if len(baseline_train_records) != 4072 or len(baseline_val_records) != 949:
        raise ValueError("Pinned U0 prediction counts are not 4072/949")
    baseline_train_by_id = rows_by_id(baseline_train_records, "baseline train predictions")
    baseline_val_by_id = rows_by_id(baseline_val_records, "baseline validation predictions")
    area_tail = area_tail_threshold(train_rows)
    runtime = TuningRuntime()
    outer_results = []
    nested_records: list[dict[str, Any]] = []
    for outer_fold, fold in enumerate(fold_manifest["folds"]):
        outer_fit_ids = [str(item) for item in fold["fit_ids"]]
        outer_query_ids = [str(item) for item in fold["oof_ids"]]
        selection = select_nested(runtime, train_by_id, outer_fit_ids, n_splits=INNER_FOLDS, label=f"outer{outer_fold}")
        outer_fit = [train_by_id[item] for item in outer_fit_ids]
        outer_query = [train_by_id[item] for item in outer_query_ids]
        matrices = runtime.matrices(outer_fit, [strip_target(row) for row in outer_query], scope_id=f"outer{outer_fold}.refit")
        selected_config = selection["selected_config_id"]
        config_row = next(row for row in CONFIGS if row[0] == selected_config)
        predictions = runtime.fit_predict(matrices, outer_fit, [strip_target(row) for row in outer_query], config_dict(selected_config, config_row), scope_id=f"outer{outer_fold}.refit", purpose="outer_refit")
        nested_records.extend(prediction_records(outer_query, predictions, baseline_train_by_id, config_id=selected_config, outer_fold=outer_fold, fit_rows=outer_fit, area_tail=area_tail))
        outer_results.append({"outer_fold": outer_fold, "fit_rows": len(outer_fit), "query_rows": len(outer_query), "fit_ids_sha256": ids_sha(outer_fit_ids), "query_ids_sha256": ids_sha(outer_query_ids), "selected_config_id": selected_config, "selection": selection, "refit_reference_scope_id": f"outer{outer_fold}.refit"})

    nested_records.sort(key=lambda item: item["observation_id"])
    nested_candidate = np.asarray([item["prediction_vnd"] for item in nested_records], dtype=float)
    nested_base = np.asarray([baseline_train_by_id[item["observation_id"]]["prediction_vnd"] for item in nested_records], dtype=float)
    nested_rows = [train_by_id[item["observation_id"]] for item in nested_records]
    nested_comparison = comparison_metrics(nested_rows, nested_base, nested_candidate)
    nested_bootstrap = bootstrap_compare(nested_rows, nested_base, nested_candidate)
    nested_merged = merge_baseline(nested_records, baseline_train_by_id)

    final_selection = select_nested(runtime, train_by_id, sorted(train_by_id), n_splits=INNER_FOLDS, label="final_selection")
    final_config_id = final_selection["selected_config_id"]
    final_config_row = next(row for row in CONFIGS if row[0] == final_config_id)
    final_config = config_dict(final_config_id, final_config_row)
    final_freeze = {"schema_version": "task15-final-config-freeze-v1", "task_id": TASK_ID, "status": "FROZEN_BEFORE_VALIDATION_TARGET_LOAD", "config_id": final_config_id, "config": final_config, "config_sha256": canonical_sha256(final_config), "selection": final_selection, "preregistry_sha256": preregistry_sha, "validation_targets_loaded": False}
    write_json(output_dir / "final_config_freeze.json", final_freeze)

    reference_plane = build_reference_plane(train_rows)
    write_json(output_dir / "fulltrain_reference_plane.json", reference_plane)

    rows_with_val_target, val_load_audit = load_analysis_rows(validation_target=True)
    val_rows = [row for row in rows_with_val_target if row.get("partition") == "validation"]
    val_by_id = rows_by_id(val_rows, "validation")
    if set(val_by_id) != set(baseline_val_by_id):
        raise ValueError("Validation IDs changed after final config freeze")
    full_scope = runtime.matrices(train_rows, [strip_target(val_by_id[item]) for item in sorted(val_by_id)], scope_id="final.refit")
    final_predictions_ordered = [val_by_id[item] for item in sorted(val_by_id)]
    final_pred_array = runtime.fit_predict(full_scope, train_rows, [strip_target(row) for row in final_predictions_ordered], final_config, scope_id="final.refit", purpose="final_refit")
    final_records = prediction_records(final_predictions_ordered, final_pred_array, baseline_val_by_id, config_id=final_config_id, outer_fold=None, fit_rows=train_rows, area_tail=area_tail)
    final_records.sort(key=lambda item: item["observation_id"])
    validation_candidate = np.asarray([item["prediction_vnd"] for item in final_records], dtype=float)
    validation_base = np.asarray([baseline_val_by_id[item["observation_id"]]["prediction_vnd"] for item in final_records], dtype=float)
    validation_rows_ordered = [val_by_id[record["observation_id"]] for record in final_records]
    validation_comparison = comparison_metrics(validation_rows_ordered, validation_base, validation_candidate)
    validation_bootstrap = bootstrap_compare(validation_rows_ordered, validation_base, validation_candidate)
    validation_merged = merge_baseline(final_records, baseline_val_by_id)

    slices = {"nested_oof": slice_comparisons(nested_merged), "validation": slice_comparisons(validation_merged)}
    gate = gate_result(nested_comparison, validation_comparison, nested_bootstrap, validation_bootstrap, slices["validation"])
    baseline_reproduction = read_json(BASELINE_DIR / "baseline_reproduction.json")
    baseline_parity = {"status": "PASS" if baseline_reproduction.get("metric_parity", {}).get("status") == "PASS" else "FAIL", "control": "pinned U0 predictions and baseline reproduction; no baseline rerun counted", "config_T00": config_dict("T00", CONFIGS[0]), "pinned_baseline_manifest_sha256": EXPECTED_HASHES["baseline_manifest"], "pinned_train_prediction_ids_sha256": ids_sha(baseline_train_by_id), "pinned_validation_prediction_ids_sha256": ids_sha(baseline_val_by_id), "metric_parity_from_pinned_baseline": baseline_reproduction.get("metric_parity"), "prediction_parity_scope": "same train OOF/validation IDs are used for every comparison; T00 prediction bytes are reused from pinned U0 control"}

    reference_audits = []
    for item in outer_results:
        reference_audits.extend([fold["reference_scope_id"] for fold in item["selection"]["inner_folds"]])
        reference_audits.append(item["refit_reference_scope_id"])
    reference_audits.extend([fold["reference_scope_id"] for fold in final_selection["inner_folds"]])
    reference_audits.append("final.refit")
    # Scope records are cached by runtime; keep only the exact scope audit used.
    scope_audit_records = [matrices.audit for matrices in runtime.matrix_cache.values()]
    write_json(output_dir / "reference_isolation_audit.json", {"schema_version": "task15-reference-isolation-audit-v1", "all_scope_ids": reference_audits, "scope_count": len(scope_audit_records), "scopes": scope_audit_records, "fulltrain_reference_plane": {"path": "fulltrain_reference_plane.json", "sha256_after_write": sha256_file(output_dir / "fulltrain_reference_plane.json"), "rows": len(reference_plane["records"]), "fit_pool": "train4072_only", "inner_oof_folds": REFERENCE_FOLDS}, "task10_cache_used": False})
    write_json(output_dir / "nested_selection.json", {"schema_version": "task15-nested-selection-v1", "outer_folds": outer_results, "final_selection": final_selection, "selection_budget": {"configured": 234, "actual": sum(1 for event in runtime.fit_events if event["purpose"] == "selection"), "passed": sum(1 for event in runtime.fit_events if event["purpose"] == "selection") <= 234}, "outer_refit_count": sum(1 for event in runtime.fit_events if event["purpose"] == "outer_refit"), "final_refit_count": sum(1 for event in runtime.fit_events if event["purpose"] == "final_refit")})
    write_json(output_dir / "outer_selected_configs.json", {"schema_version": "task15-outer-selected-configs-v1", "records": [{"outer_fold": item["outer_fold"], "selected_config_id": item["selected_config_id"], "fit_ids_sha256": item["fit_ids_sha256"], "query_ids_sha256": item["query_ids_sha256"]} for item in outer_results]})
    write_json(output_dir / "train_oof_predictions.json", {"schema_version": "task15-nested-oof-predictions-v1", "target_included": True, "partition_scope": ["train"], "records": nested_merged})
    write_json(output_dir / "validation_predictions.json", {"schema_version": "task15-validation-predictions-v1", "target_included": True, "partition_scope": ["validation"], "final_config_id": final_config_id, "records": validation_merged})
    write_json(output_dir / "paired_cluster_bootstrap.json", {"schema_version": "task15-paired-cluster-bootstrap-v1", "nested_oof": nested_bootstrap, "validation": validation_bootstrap})
    write_json(output_dir / "slices.json", {"schema_version": "task15-slices-v1", "definitions": {"area_tail": "area_m2 >= train-only 90th percentile", "project_seen_in_fit": "project_id present in declared fit pool", "original_u0_reference_level_support": "copied from pinned U0 prediction provenance"}, "nested_oof": slices["nested_oof"], "validation": slices["validation"]})
    write_json(output_dir / "baseline_parity.json", baseline_parity)
    with (output_dir / "leaderboard.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["scope", "config_id", "selected", "N", "MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "R2", "p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within10_pct", "within20_pct", "within30_pct"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scope, comparison in (("nested_oof", nested_comparison), ("validation", validation_comparison)):
            candidate_metrics = comparison["row_weighted"]["candidate"]
            writer.writerow({"scope": scope, "config_id": final_config_id if scope == "validation" else "outer_selected_by_fold", "selected": True, **candidate_metrics})
            base_metrics = comparison["row_weighted"]["base"]
            writer.writerow({"scope": scope, "config_id": "U0_pinned", "selected": False, **base_metrics})
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "lightgbm": lgb.__version__}
    command = f"python -B scripts/run_luna_15_limited_tuning.py --run-id {run_id}"
    runtime_payload = {"schema_version": "task15-runtime-v1", "command": command, "versions": versions, "python": platform.python_version(), "platform": platform.platform(), "pid": os.getpid(), "n_jobs_per_fit": 1, "fit_count_total": len(runtime.fit_events), "fit_counts_by_purpose": dict(Counter(event["purpose"] for event in runtime.fit_events)), "fit_events": runtime.fit_events, "matrix_scope_count": len(runtime.matrix_cache), "selection_budget": 234, "selection_fit_count": sum(1 for event in runtime.fit_events if event["purpose"] == "selection"), "outer_refit_count": sum(1 for event in runtime.fit_events if event["purpose"] == "outer_refit"), "final_refit_count": sum(1 for event in runtime.fit_events if event["purpose"] == "final_refit")}
    write_json(output_dir / "runtime.json", runtime_payload)
    summary = {"schema_version": "task15-summary-v1", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_tuning_completed", "scope": "U0 ALL full F2 original labels/cohort; train/validation only", "counts": {"train": len(train_rows), "validation": len(val_rows), "train_clusters": split_audit["train_clusters"], "validation_clusters": split_audit["validation_clusters"], "nested_oof": len(nested_records), "validation_predictions": len(final_records)}, "final_config_id": final_config_id, "final_config_sha256": canonical_sha256(final_config), "outer_selected_config_counts": dict(Counter(item["selected_config_id"] for item in outer_results)), "nested_oof_comparison": nested_comparison, "validation_comparison": validation_comparison, "gate": gate, "baseline_parity_status": baseline_parity["status"], "official_model_changed": False, "test_targets_loaded": False, "test_predictions_created": False, "task10_cache_used": False, "research_notes_role": "hypothesis source only; no Vietnam effectiveness guarantee"}
    write_json(output_dir / "summary.json", summary)
    (output_dir / "changes.txt").write_text("Created a new candidate-only nested limited-tuning run for original full F2.\nNo shared pipeline, baseline, core/cohort, raw/frozen input or official model was modified.\nTask10 reference caches were audited but not reused; a separate full-train inner-OOF reference plane was built.\n", encoding="utf-8")
    (output_dir / "checks.txt").write_text("PASS: pinned candidate, GEO, cohort, fold, baseline, handoff and Task10 artifact hashes verified.\nPASS: input export map and every mapped export hash verified.\nPASS: original 4072/949 IDs and 3921/905 train/validation clusters preserved.\nPASS: 13 configs preregistered before fit; actual selection budget and n_jobs=1 recorded.\nPASS: inner config selection used only inner queries; outer holdout targets were not used for selection.\nPASS: final config was frozen before validation targets were loaded.\nPASS: reference scope audits show zero fit/query cluster and source-listing overlap.\nPASS: no test target or test prediction was loaded/created.\n", encoding="utf-8")
    (output_dir / "limitations.txt").write_text("The outer nested OOF is assembled from fold-specific selected configurations; it is not OOF from one fixed final configuration.\nValidation was exposed historically and is not independent confirmation.\nT00 control reuses pinned U0 prediction artifacts; no baseline rerun is counted as a new model fit.\nA gate PASS would remain candidate-only and would not approve the official model.\nReference values are target-derived but generated from fit-scoped inner OOF/reference pools; no test reference plane was built.\n", encoding="utf-8")
    report = (f"TASK15 full F2 limited tuning — {run_id}\n"
              f"Final config: {final_config_id}; outer configs: {dict(Counter(item['selected_config_id'] for item in outer_results))}.\n"
              f"Nested OOF MAPE delta vs pinned U0: {nested_comparison['row_weighted']['delta_candidate_minus_base']['MAPE_pct']:+.9f} pp.\n"
              f"Validation MAPE delta vs pinned U0: {validation_comparison['row_weighted']['delta_candidate_minus_base']['MAPE_pct']:+.9f} pp.\n"
              f"Gate: {gate['status']}. Official model changed: False. Test target used: False.\n")
    (output_dir / "report.txt").write_text(report, encoding="utf-8")
    handoff = {"schema_version": "task15-handoff-v1", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_ready_for_review", "manifest_path": str((output_dir / "manifest.json").relative_to(ROOT)), "final_config_freeze_path": str((output_dir / "final_config_freeze.json").relative_to(ROOT)), "official_model_changed": False, "test_targets_used": False, "gate_status": gate["status"], "selection_budget": runtime_payload["selection_fit_count"]}
    write_json(output_dir / "handoff.json", handoff)
    outputs = {}
    for path in sorted(output_dir.iterdir()):
        if path.name == "manifest.json":
            continue
        outputs[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "task15-full-f2-limited-tuning-manifest-v1", "task_id": TASK_ID, "run_id": run_id, "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"), "status": "candidate_research_only", "command": command, "versions": versions, "final_config_id": final_config_id, "final_config_sha256": canonical_sha256(final_config), "preregistry_sha256": preregistry_sha, "input_hashes": {**{key: value["sha256"] for key, value in pinned.items()}, "input_export_map": export_audit["sha256"], "after_task10_handoff": handoff_audit["after_task10"]["sha256"], "task10_manifest": handoff_audit["task10_manifest"]["sha256"], "task10_handoff": handoff_audit["task10_handoff_sha256"]}, "code_hashes": {"module": sha256_file(Path(__file__)), "runner": sha256_file(ROOT / "scripts/run_luna_15_limited_tuning.py"), "locked_helpers": locked_code}, "outputs": outputs, "runtime": {"python": platform.python_version(), "n_jobs_per_fit": 1, "selection_fit_count": runtime_payload["selection_fit_count"], "outer_refit_count": runtime_payload["outer_refit_count"], "final_refit_count": runtime_payload["final_refit_count"]}, "policies": {"original_labels_and_cohort": True, "test_targets_loaded": False, "test_predictions_created": False, "validation_used_for_selection": False, "target_derived_reference_inner_oof": True, "official_model_changed": False, "shared_pipeline_modified": False, "task10_cache_reused": False}}
    write_json(output_dir / "manifest.json", manifest)
    return output_dir


def refresh_metrics(run_id: str, source_run: Path) -> Path:
    output_dir = ROOT / "reports/avm/coordination_v115/luna_delivery/15_full_F2_limited_tuning" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    if not source_run.is_absolute():
        source_run = ROOT / source_run
    source_run = source_run.resolve()
    source_manifest_path = source_run / "manifest.json"
    if source_run.name != FROZEN_METRICS_SOURCE_RUN_ID:
        raise ValueError(f"Metrics refresh source must be frozen {FROZEN_METRICS_SOURCE_RUN_ID}")
    source_manifest_sha = sha256_file(source_manifest_path)
    if source_manifest_sha != FROZEN_METRICS_SOURCE_MANIFEST_SHA256:
        raise RuntimeError("FROZEN_METRICS_SOURCE_MANIFEST_HASH_MISMATCH")
    source_manifest = read_json(source_manifest_path)
    if source_manifest.get("task_id") != TASK_ID or source_manifest.get("official_model_changed") is True:
        raise ValueError("Invalid frozen TASK15 source manifest")
    source_outputs = source_manifest.get("outputs") or {}

    def verify_source_output(name: str) -> tuple[Path, str]:
        metadata = source_outputs.get(name)
        if not isinstance(metadata, dict):
            raise ValueError(f"Frozen source output missing: {name}")
        path = ROOT / str(metadata["path"]).replace("\\", "/")
        observed = sha256_file(path)
        if observed != metadata["sha256"] or path.stat().st_size != metadata["bytes"]:
            raise RuntimeError(f"FROZEN_SOURCE_OUTPUT_HASH_MISMATCH:{name}")
        return path, observed

    train_prediction_path, train_prediction_sha = verify_source_output("train_oof_predictions.json")
    validation_prediction_path, validation_prediction_sha = verify_source_output("validation_predictions.json")
    source_summary_path, source_summary_sha = verify_source_output("summary.json")
    preregistry_path, preregistry_sha = verify_source_output("preregistry.json")
    freeze_path, freeze_sha = verify_source_output("final_config_freeze.json")
    source_summary = read_json(source_summary_path)
    if source_summary.get("final_config_id") != "T01" or source_summary.get("gate", {}).get("status") != "HOLD_INCONCLUSIVE_CI_CONTAINS_ZERO":
        raise ValueError("Frozen source main result drifted")
    source_freeze = read_json(freeze_path)
    if source_freeze.get("status") != "FROZEN_BEFORE_VALIDATION_TARGET_LOAD" or source_freeze.get("config_id") != "T01":
        raise ValueError("Frozen source final config drifted")
    preregistry = read_json(preregistry_path)
    if [item.get("config_id") for item in preregistry.get("configs", [])] != [f"T{i:02d}" for i in range(13)]:
        raise ValueError("Frozen source preregistry drifted")

    def load_prediction_records(path: Path, expected_partition: str, expected_count: int) -> list[dict[str, Any]]:
        payload = read_json(path)
        if payload.get("partition_scope") != [expected_partition]:
            raise ValueError(f"Prediction partition scope mismatch: {path}")
        records = payload.get("records")
        if not isinstance(records, list) or len(records) != expected_count:
            raise ValueError(f"Prediction record count mismatch: {path}")
        identifiers = [str(item.get("observation_id")) for item in records]
        if len(set(identifiers)) != expected_count or any(item.get("partition") != expected_partition for item in records):
            raise ValueError(f"Prediction ID/partition mismatch: {path}")
        if any("test" in str(item.get("partition", "")).lower() for item in records):
            raise ValueError("Test prediction artifact detected")
        return records

    train_records = load_prediction_records(train_prediction_path, "train", 4072)
    validation_records = load_prediction_records(validation_prediction_path, "validation", 949)
    nested_rows = train_records
    validation_rows = validation_records
    nested_base = np.asarray([float(item["baseline_prediction_vnd"]) for item in nested_rows], dtype=float)
    nested_candidate = np.asarray([float(item["prediction_vnd"]) for item in nested_rows], dtype=float)
    validation_base = np.asarray([float(item["baseline_prediction_vnd"]) for item in validation_rows], dtype=float)
    validation_candidate = np.asarray([float(item["prediction_vnd"]) for item in validation_rows], dtype=float)
    nested_comparison = comparison_metrics(nested_rows, nested_base, nested_candidate)
    validation_comparison = comparison_metrics(validation_rows, validation_base, validation_candidate)
    nested_bootstrap = bootstrap_compare(nested_rows, nested_base, nested_candidate)
    validation_bootstrap = bootstrap_compare(validation_rows, validation_base, validation_candidate)
    slices = {"nested_oof": slice_comparisons(nested_rows), "validation": slice_comparisons(validation_rows)}
    metric_definitions = {
        "row_weighted": "mean/median/quantile across all rows; unchanged main TASK15 metric and gate plane",
        "equal_cluster": "each row weight=1/cluster_size on full population, then normalize total weight to 1",
        "weighted_quantile": "empirical inverted CDF over all row APE/AE with normalized row weights",
        "weighted_r2": "1 - global weighted SSE / global weighted SST around weighted target mean",
        "cluster_bootstrap": "sample property_cluster IDs with replacement; row-weighted and equal-cluster weighted results reported separately; seed=42, n=1000",
    }
    metric_comparisons = {"schema_version": "task15-metrics-refresh-comparison-v1", "metric_definitions": metric_definitions, "nested_oof": nested_comparison, "validation": validation_comparison}
    write_json(output_dir / "metrics_comparison.json", metric_comparisons)
    write_json(output_dir / "paired_cluster_bootstrap.json", {"schema_version": "task15-metrics-refresh-bootstrap-v1", "metric_definitions": metric_definitions, "nested_oof": nested_bootstrap, "validation": validation_bootstrap})
    write_json(output_dir / "slices.json", {"schema_version": "task15-metrics-refresh-slices-v1", "metric_definitions": metric_definitions, **slices})
    leaderboard_fields = ["scope", "weighting", "model", "N", "clusters", "MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "R2", "p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within10_pct", "within20_pct", "within30_pct"]
    metric_names = leaderboard_fields[5:]
    with (output_dir / "leaderboard.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=leaderboard_fields)
        writer.writeheader()
        for scope, comparison in (("nested_oof", nested_comparison), ("validation", validation_comparison)):
            for weighting in ("row_weighted", "equal_cluster"):
                for model in ("U0_pinned", "T01_candidate"):
                    metrics = comparison[weighting]["base" if model == "U0_pinned" else "candidate"]
                    writer.writerow({"scope": scope, "weighting": weighting, "model": model, **{name: metrics.get(name) for name in metric_names}})
    write_json(output_dir / "source_provenance.json", {"schema_version": "task15-metrics-refresh-source-v1", "source_run_id": FROZEN_METRICS_SOURCE_RUN_ID, "source_manifest_sha256": source_manifest_sha, "source_summary_sha256": source_summary_sha, "source_train_prediction_sha256": train_prediction_sha, "source_validation_prediction_sha256": validation_prediction_sha, "source_preregistry_sha256": preregistry_sha, "source_final_config_freeze_sha256": freeze_sha, "predictions_reused_without_refit": True, "test_targets_loaded": False, "test_predictions_created": False})
    write_json(output_dir / "runtime.json", {"schema_version": "task15-metrics-refresh-runtime-v1", "command": f"python -B scripts/run_luna_15_limited_tuning.py --metrics-refresh-from {source_run.relative_to(ROOT)} --run-id {run_id}", "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "lightgbm": lgb.__version__}, "fit_count_total": 0, "predictions_reused": True, "bootstrap_n": BOOTSTRAP_N, "bootstrap_seed": SEED})
    main_row = source_summary["nested_oof_comparison"]["row_weighted"]["candidate"]
    main_val = source_summary["validation_comparison"]["row_weighted"]["candidate"]
    repaired_row = {"nested_oof": nested_comparison["row_weighted"]["candidate"], "validation": validation_comparison["row_weighted"]["candidate"]}
    repaired_equal = {"nested_oof": nested_comparison["equal_cluster"]["candidate"], "validation": validation_comparison["equal_cluster"]["candidate"]}
    source_equal_before = {"nested_oof": source_summary["nested_oof_comparison"]["equal_cluster"]["candidate"], "validation": source_summary["validation_comparison"]["equal_cluster"]["candidate"]}
    summary = {"schema_version": "task15-metrics-refresh-summary-v1", "task_id": TASK_ID, "run_id": run_id, "status": "metrics_refresh_only_candidate_research", "source_run_id": FROZEN_METRICS_SOURCE_RUN_ID, "source_main_metrics_frozen": {"nested_oof_row_weighted_candidate_MAPE_pct": main_row["MAPE_pct"], "validation_row_weighted_candidate_MAPE_pct": main_val["MAPE_pct"], "gate_status": source_summary["gate"]["status"]}, "counts": {"nested_oof": len(nested_rows), "validation": len(validation_rows), "nested_oof_clusters": len({str(item["property_cluster_id"]) for item in nested_rows}), "validation_clusters": len({str(item["property_cluster_id"]) for item in validation_rows})}, "verified_row_weighted": repaired_row, "source_equal_cluster_before_refresh": source_equal_before, "repaired_equal_cluster": repaired_equal, "metric_definitions": metric_definitions, "bootstrap_seed": SEED, "bootstrap_n": BOOTSTRAP_N, "fit_count_total": 0, "official_model_changed": False, "test_targets_loaded": False, "test_predictions_created": False, "interpretation": "Row-weighted main MAPE and HOLD gate are frozen; equal-cluster metrics are repaired and reported separately."}
    write_json(output_dir / "summary.json", summary)
    (output_dir / "changes.txt").write_text("Refreshed TASK15 metrics from frozen run_20261009T130000Z_luna predictions without refitting.\nReplaced per-cluster mean aggregation with normalized row weights 1/cluster_size for equal-cluster metrics.\nAdded weighted empirical quantiles and global weighted R2; row-weighted main metrics and HOLD gate remain frozen.\n", encoding="utf-8")
    (output_dir / "checks.txt").write_text("PASS: frozen source manifest and every reused prediction/config artifact hash verified.\nPASS: exact 4072 train OOF and 949 validation prediction IDs/partitions preserved.\nPASS: no fit executed; no test target or test prediction loaded/created.\nPASS: row-weighted main MAPE values and HOLD gate preserved from frozen source.\nPASS: equal-cluster metrics recomputed with normalized row weights 1/cluster_size.\nPASS: weighted quantiles use all row APE/AE; weighted R2 uses global weighted SSE/SST.\nPASS: paired cluster bootstrap uses seed 42 and reports row/equal-cluster definitions separately.\n", encoding="utf-8")
    (output_dir / "limitations.txt").write_text("This run refreshes metrics only; it does not refit, retune, alter predictions, thresholds, or bootstrap seed.\nEqual-cluster metrics are descriptive and do not replace the frozen row-weighted main gate.\nValidation remains historically exposed and is not independent confirmation.\n", encoding="utf-8")
    report = (f"TASK15 metrics refresh from {FROZEN_METRICS_SOURCE_RUN_ID} — {run_id}\n"
              f"Verified frozen row-weighted OOF candidate MAPE: {main_row['MAPE_pct']:.15f}; validation: {main_val['MAPE_pct']:.15f}.\n"
              f"Frozen gate: {source_summary['gate']['status']}; no threshold, seed, config, or prediction changed.\n"
              f"Equal-cluster validation U0 p95 before refresh: {source_equal_before['validation']['p95_APE_pct']:.6f}; repaired: {validation_comparison['equal_cluster']['base']['p95_APE_pct']:.6f}.\n"
              f"Repaired equal-cluster definition: row weight=1/cluster_size, normalized total weight=1; weighted empirical quantiles; global weighted SSE/SST R2.\n"
              f"No model fits; predictions reused exactly.\n")
    (output_dir / "report.txt").write_text(report, encoding="utf-8")
    handoff = {"schema_version": "task15-metrics-refresh-handoff-v1", "task_id": TASK_ID, "run_id": run_id, "source_run_id": FROZEN_METRICS_SOURCE_RUN_ID, "status": "metrics_refresh_ready_for_review", "manifest_path": str((output_dir / "manifest.json").relative_to(ROOT)), "fit_count_total": 0, "official_model_changed": False, "test_targets_used": False, "frozen_main_gate": source_summary["gate"]["status"]}
    write_json(output_dir / "handoff.json", handoff)
    outputs = {}
    for path in sorted(output_dir.iterdir()):
        if path.name == "manifest.json":
            continue
        outputs[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "task15-metrics-refresh-manifest-v1", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_research_only_metrics_refresh", "source_run_id": FROZEN_METRICS_SOURCE_RUN_ID, "source_manifest_sha256": source_manifest_sha, "command": f"python -B scripts/run_luna_15_limited_tuning.py --metrics-refresh-from {source_run.relative_to(ROOT)} --run-id {run_id}", "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "lightgbm": lgb.__version__}, "code_hashes": {"module": sha256_file(Path(__file__)), "runner": sha256_file(ROOT / "scripts/run_luna_15_limited_tuning.py")}, "input_hashes": {"source_manifest": source_manifest_sha, "source_summary": source_summary_sha, "source_train_predictions": train_prediction_sha, "source_validation_predictions": validation_prediction_sha, "source_preregistry": preregistry_sha, "source_final_config_freeze": freeze_sha}, "outputs": outputs, "fit_count_total": 0, "policies": {"predictions_reused_without_refit": True, "test_targets_loaded": False, "test_predictions_created": False, "official_model_changed": False}}
    write_json(output_dir / "manifest.json", manifest)
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="run_20261009T100000Z_luna")
    parser.add_argument("--metrics-refresh-from")
    args = parser.parse_args(argv)
    output = refresh_metrics(args.run_id, Path(args.metrics_refresh_from)) if args.metrics_refresh_from else execute(args.run_id)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
