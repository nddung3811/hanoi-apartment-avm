"""TASK23: CatBoost recovered F2 candidate against the pinned LightGBM control."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling import luna_15_limited_tuning as task15  # noqa: E402
from avm.modeling import reference_features, snapshot_features_v3  # noqa: E402

TASK_ID = "TASK23_CATBOOST_RECOVERED_F2"
SEED = 42
REFERENCE_FOLDS = 5
BOOTSTRAP_N = 1000
F2_FEATURE_SET = "F2-GEO-location-poi"

DISTRICT_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/21_district_feature_version/run_20261009T223331Z_luna"
DISTRICT_OBSERVATIONS = DISTRICT_DIR / "observations.json"
DISTRICT_MANIFEST = DISTRICT_DIR / "manifest.json"
DISTRICT_HANDOFF = DISTRICT_DIR / "handoff.json"
CONTROL_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK21_recovered_F2_evaluation/run_20261010T_project_plus_district_v20_r3"
CONTROL_MANIFEST = CONTROL_DIR / "manifest.json"
FOLD_MANIFEST = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z/fold_manifest.json"
U0_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
INPUT_EXPORT_MAP = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"

EXPECTED = {
    "district_observations": "d0afe3e1f451dca73e0eb6375256376da3165286f0d68563ca57582ab5b99ef6",
    "district_manifest": "08411b5a71ec94b671f531e525843e980cf1bd422ad4a417a223430f5bbe32be",
    "district_handoff": "09877d48b80a2e89c1828e9904d079c03da826b73c63d4ae49a45e2999c2f4d2",
    "control_manifest": "8cd499fca310f3dbd93b4bc06c7971d200851964adda46826d747fa37f3f929c",
    "fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "u0_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "input_export_map": "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
    "task15_module": "4f627a80ba127b2937fb31fdc5de2d6e1841e5b554a066f8806fb33d76970b1f",
    "snapshot_features_v3": "2fbad64fa7dc049c7ab9c37d05a306a76cd6ada2fdd74b2cb5ed5e5cb9436561",
    "reference_features": "cfd6eef916096b546cc8320d521e7fb82e78bdc52628d847bc786b0e865361c0",
    "geo_features_v3": "e9af4b2fc5c5019271c80f7567078f682b6333afd511e9ea4ef4e9ea2d3dfa69",
    "u0_train_predictions": "9dac35d5e6340dc8df6146115ac2e02e6f6ddd81a2d91e5527bea652a73f223f",
    "u0_validation_predictions": "9447e6a3ef7edec9f3c34408389ce0cbe1fb67460c7d39b782689d6066d4a80e",
}

CATBOOST_CONFIG = {
    "iterations": 500,
    "depth": 6,
    "learning_rate": 0.05,
    "l2_leaf_reg": 3.0,
    "loss_function": "RMSE",
    "random_seed": SEED,
    "thread_count": 1,
    "task_type": "CPU",
    "boosting_type": "Ordered",
    "bootstrap_type": "No",
    "random_strength": 0.0,
    "allow_writing_files": False,
    "use_best_model": False,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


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
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path: Path, expected: str, label: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"PINNED_HASH_MISMATCH:{label}:{observed}!={expected}")
    return {"path": str(path.relative_to(ROOT)), "sha256": observed, "expected": expected, "match": True}


def ids_sha(ids: list[str] | set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(item) for item in ids)).encode()).hexdigest()


def rows_by_id(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        identifier = str(row.get("observation_id") or "")
        if not identifier or identifier in output:
            raise ValueError(f"Duplicate/missing {label} observation_id: {identifier}")
        output[identifier] = row
    return output


def resolve_manifest_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def verify_output_map(manifest: dict[str, Any], label: str) -> dict[str, Any]:
    checked: dict[str, Any] = {}
    for name, item in sorted((manifest.get("outputs") or {}).items()):
        if isinstance(item, dict):
            path = resolve_manifest_path(str(item["path"]))
            expected = str(item["sha256"])
        else:
            path = manifest.get("run_id") and (DISTRICT_DIR if label == "district" else CONTROL_DIR) / name
            expected = str(item)
        checked[name] = verify(path, expected, f"{label}:{name}")
    return checked


def verify_district_inputs() -> dict[str, Any]:
    manifest = read_json(DISTRICT_MANIFEST)
    handoff = read_json(DISTRICT_HANDOFF)
    if manifest.get("run_id") != "run_20261009T223331Z_luna" or handoff.get("run_id") != manifest.get("run_id"):
        raise ValueError("District input run identity mismatch")
    checks = {
        "observations": verify(DISTRICT_OBSERVATIONS, EXPECTED["district_observations"], "district_observations"),
        "manifest": verify(DISTRICT_MANIFEST, EXPECTED["district_manifest"], "district_manifest"),
        "handoff": verify(DISTRICT_HANDOFF, EXPECTED["district_handoff"], "district_handoff"),
    }
    if manifest.get("outputs", {}).get("observations.json") != EXPECTED["district_observations"]:
        raise ValueError("District manifest observations hash mismatch")
    if handoff.get("observations_sha256") != EXPECTED["district_observations"] or handoff.get("manifest_sha256") != EXPECTED["district_manifest"]:
        raise ValueError("District handoff hash lineage mismatch")
    checks["outputs"] = verify_output_map(manifest, "district")
    handoff_outputs = {}
    for name, expected in sorted((handoff.get("output_hashes") or {}).items()):
        if name in {"observations.json", "manifest.json"} or name.startswith("code_snapshot/"):
            path = DISTRICT_DIR / name
        else:
            path = DISTRICT_DIR / name
        handoff_outputs[name] = verify(path, str(expected), f"district_handoff:{name}")
    checks["handoff_outputs"] = handoff_outputs
    for key, item in (manifest.get("code_hashes") or {}).items():
        source = ROOT / str(item["source_path"])
        snapshot = DISTRICT_DIR / str(item["snapshot_path"])
        verify(source, str(item["source_sha256"]), f"district_code_source:{key}")
        verify(snapshot, str(item["snapshot_sha256"]), f"district_code_snapshot:{key}")
    return {"checks": checks, "manifest": manifest, "handoff": handoff}


def verify_control_inputs() -> dict[str, Any]:
    manifest = read_json(CONTROL_MANIFEST)
    checks = {
        "manifest": verify(CONTROL_MANIFEST, EXPECTED["control_manifest"], "control_manifest"),
        "fold_manifest": verify(FOLD_MANIFEST, EXPECTED["fold_manifest"], "fold_manifest"),
        "u0_manifest": verify(U0_DIR / "manifest.json", EXPECTED["u0_manifest"], "u0_manifest"),
        "input_export_map": verify(INPUT_EXPORT_MAP, EXPECTED["input_export_map"], "input_export_map"),
        "task15_module": verify(ROOT / "src/avm/modeling/luna_15_limited_tuning.py", EXPECTED["task15_module"], "task15_module"),
        "snapshot_features_v3": verify(ROOT / "src/avm/modeling/snapshot_features_v3.py", EXPECTED["snapshot_features_v3"], "snapshot_features_v3"),
        "reference_features": verify(ROOT / "src/avm/modeling/reference_features.py", EXPECTED["reference_features"], "reference_features"),
        "geo_features_v3": verify(ROOT / "src/avm/modeling/geo_features_v3.py", EXPECTED["geo_features_v3"], "geo_features_v3"),
        "u0_train_predictions": verify(U0_DIR / "train_oof_predictions.json", EXPECTED["u0_train_predictions"], "u0_train_predictions"),
        "u0_validation_predictions": verify(U0_DIR / "validation_predictions.json", EXPECTED["u0_validation_predictions"], "u0_validation_predictions"),
    }
    checks["control_outputs"] = verify_output_map(manifest, "control")
    export_map = read_json(INPUT_EXPORT_MAP)
    checks["mapped_exports"] = {}
    for name, item in sorted((export_map.get("exports") or {}).items()):
        checks["mapped_exports"][name] = verify(resolve_manifest_path(str(item["export_path"])), str(item["sha256"]), f"export:{name}")
    return {"checks": checks, "manifest": manifest}


def strip_target(row: dict[str, Any]) -> dict[str, Any]:
    copied = dict(row)
    copied.pop("asking_price_vnd", None)
    return copied


def load_rows(district_manifest: dict[str, Any], control_manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    district_payload = read_json(DISTRICT_OBSERVATIONS)
    district_rows = district_payload.get("records")
    if not isinstance(district_rows, list) or len(district_rows) != 5021 or district_payload.get("dataset_scope") != "train_validation_only":
        raise ValueError("District observations are not the pinned train+validation dataset")
    district_by_id = rows_by_id(district_rows, "district")
    control_train = read_json(CONTROL_DIR / "train_oof_predictions.json").get("records")
    control_val = read_json(CONTROL_DIR / "validation_predictions.json").get("records")
    control_by_id = rows_by_id([*control_train, *control_val], "control prediction")
    u0_train = read_json(U0_DIR / "train_oof_predictions.json").get("records")
    u0_val = read_json(U0_DIR / "validation_predictions.json").get("records")
    u0_by_id = rows_by_id([item for item in [*u0_train, *u0_val] if item.get("variant") == "U0"], "U0 prediction")
    base_rows, base_audit = task15.load_analysis_rows(validation_target=True)
    base_by_id = rows_by_id(base_rows, "base")
    if set(base_by_id) != set(district_by_id) or set(base_by_id) != set(control_by_id) or set(base_by_id) != set(u0_by_id):
        raise ValueError("Base, district, control and U0 IDs do not match")
    merged: list[dict[str, Any]] = []
    corrected_counts: dict[str, int] = defaultdict(int)
    source_project_count = 0
    for identifier, base in base_by_id.items():
        source = district_by_id[identifier]
        control = control_by_id[identifier]
        row = dict(base)
        source_f1_values = source.get("f1_values") if isinstance(source.get("f1_values"), dict) else {}
        row["district"] = source.get("district")
        row["district_missing"] = not bool(str(source.get("district") or "").strip())
        corrected = source.get("district_epoch_status") == "legacy_source_label_epoch_unverified"
        row["_task23_district_corrected"] = bool(corrected)
        row["_task23_district_epoch_status"] = source.get("district_epoch_status")
        row["_task23_source_project_used"] = bool((source.get("f1_values") or {}).get("project_id"))
        if row["_task23_source_project_used"]:
            source_project_count += 1
        if corrected:
            corrected_counts[str(row.get("partition"))] += 1
        project_id = source_f1_values.get("project_id") or control.get("project_id_used")
        row["_task23_project_id"] = project_id
        if str(project_id or "") != str(control.get("project_id_used") or ""):
            raise ValueError(f"Project source plane mismatch against control: {identifier}")
        if str(row.get("district") or "") != str(control.get("district_used") or ""):
            raise ValueError(f"District feature mismatch against control: {identifier}")
        if float(row["asking_price_vnd"]) != float(control["asking_price_vnd"]):
            raise ValueError(f"Target mismatch against control: {identifier}")
        merged.append(row)
    if corrected_counts != {"train": 108, "validation": 22}:
        raise ValueError(f"District corrected counts mismatch: {dict(corrected_counts)}")
    if source_project_count != 4859:
        raise ValueError(f"Unexpected source project coverage: {source_project_count}")
    train_rows = [row for row in merged if row.get("partition") == "train"]
    validation_rows = [row for row in merged if row.get("partition") == "validation"]
    if len(train_rows) != 4072 or len(validation_rows) != 949 or len({str(row["property_cluster_id"]) for row in train_rows}) != 3921 or len({str(row["property_cluster_id"]) for row in validation_rows}) != 905:
        raise ValueError("Fixed train/validation row or cluster counts changed")
    return train_rows, validation_rows, base_audit, control_by_id, u0_by_id, district_by_id, {"source_project_count": source_project_count, "district_corrected_train": corrected_counts["train"], "district_corrected_validation": corrected_counts["validation"]}


def validate_folds(train_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]], fold: dict[str, Any]) -> dict[str, Any]:
    train_ids = {str(row["observation_id"]) for row in train_rows}
    validation_ids = {str(row["observation_id"]) for row in validation_rows}
    manifest_train = {str(item) for item in fold["folds"][0]["fit_ids"]}
    manifest_oof = {str(item) for item in fold["folds"][0]["oof_ids"]}
    all_fit = {str(item) for info in fold["folds"] for item in info["fit_ids"]}
    all_oof = {str(item) for info in fold["folds"] for item in info["oof_ids"]}
    if train_ids != all_fit or train_ids != all_oof or train_ids & validation_ids or manifest_train & manifest_oof:
        raise ValueError("Fold train/OOF or validation IDs mismatch")
    if {str(row["property_cluster_id"]) for row in train_rows} & {str(row["property_cluster_id"]) for row in validation_rows}:
        raise ValueError("Train/validation cluster overlap")
    return {"train_rows": len(train_rows), "validation_rows": len(validation_rows), "train_clusters": len({str(row["property_cluster_id"]) for row in train_rows}), "validation_clusters": len({str(row["property_cluster_id"]) for row in validation_rows}), "outer_folds": len(fold["folds"]), "fold_manifest_sha256": EXPECTED["fold_manifest"]}


def _task23_reference_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        reference_row = dict(row)
        reference_row["project_id"] = row.get("_task23_project_id")
        try:
            reference_row["area_basis"] = snapshot_features_v3._trusted_value(row, "area_basis")
        except ValueError:
            reference_row["area_basis"] = None
        output.append(reference_row)
    return output


def _override_project_plane(raw: np.ndarray, rows: list[dict[str, Any]], references: list[dict[str, Any]], fit_rows: list[dict[str, Any]]) -> np.ndarray:
    output = np.asarray(raw, dtype=object).copy()
    numeric_names, categorical_names = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    numeric_index = {name: index for index, name in enumerate(numeric_names)}
    categorical_start = len(numeric_names) + 1
    categorical_index = {name: categorical_start + index for index, name in enumerate(categorical_names)}
    support_by_project: dict[str, set[str]] = defaultdict(set)
    for row in fit_rows:
        project = row.get("_task23_project_id")
        if project:
            support_by_project[str(project)].add(str(row["property_cluster_id"]))
    for index, (row, reference) in enumerate(zip(rows, references, strict=True)):
        project = row.get("_task23_project_id")
        project_key = str(project) if project else ""
        support = len(support_by_project.get(project_key, set()))
        output[index, numeric_index["project_cluster_count_log1p"]] = math.log1p(support)
        output[index, categorical_index["project_id"]] = project_key if support >= 5 else ("RARE_PROJECT" if project_key else "UNKNOWN")
        ref_values = {
            "reference_ppsqm_log": math.log(float(reference["reference_ppsqm"])) if reference.get("reference_ppsqm") else math.nan,
            "reference_support_clusters_log1p": reference.get("log1p_support_cluster_count"),
            "reference_fallback_level": reference.get("fallback_level") or "UNKNOWN",
            "area_times_reference_price_log": math.log(float(reference["baseline_total_price_vnd"])) if reference.get("baseline_total_price_vnd") else math.nan,
        }
        for name, value in ref_values.items():
            target_index = numeric_index[name] if name in numeric_index else categorical_index[name]
            output[index, target_index] = value
    return output


def _reference_scope(scope_id: str, fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], *, inner_oof: bool) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    fit_reference_rows = _task23_reference_rows(fit_rows)
    state = snapshot_features_v3.SnapshotFeatureStateV3.fit(fit_rows, F2_FEATURE_SET, smoothing_strength=0.0, seed=SEED)
    if inner_oof:
        references = reference_features.build_oof_features(fit_reference_rows, n_splits=REFERENCE_FOLDS, seed=SEED, smoothing_strength=0.0)
        raw_fit = _override_project_plane(state.matrix(fit_rows, training_features=True), fit_rows, references, fit_rows)
        raw_query = raw_fit
        query_for_audit = fit_rows
        reference_mode = "inner_oof_fit_pool_only"
    else:
        query_rows_no_target = [strip_target(row) for row in query_rows]
        references = reference_features.ReferenceIndex(fit_reference_rows, smoothing_strength=0.0).transform(_task23_reference_rows(query_rows_no_target))
        raw_fit = state.matrix(fit_rows, training_features=True)
        raw_query = _override_project_plane(state.matrix(query_rows_no_target, training_features=False), query_rows_no_target, references, fit_rows)
        query_for_audit = query_rows
        reference_mode = "fit_pool_only_query_apply"
    if len(references) != len(query_for_audit):
        raise ValueError(f"Reference count mismatch in {scope_id}")
    for item in references:
        if "asking_price_vnd" in item:
            raise ValueError(f"Reference plane contains query target in {scope_id}")
    fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
    query_clusters = {str(row["property_cluster_id"]) for row in query_for_audit}
    fit_listings = {str(row.get("source_listing_id")) for row in fit_rows}
    query_listings = {str(row.get("source_listing_id")) for row in query_for_audit}
    if not inner_oof and (fit_clusters & query_clusters or fit_listings & query_listings):
        raise ValueError(f"Outer reference scope overlap in {scope_id}")
    inner_audit = reference_features.oof_fold_audit(fit_rows, n_splits=REFERENCE_FOLDS, seed=SEED)
    if any(item.get("cluster_overlap_count") != 0 or item.get("source_listing_overlap_count", 0) != 0 for item in inner_audit):
        raise ValueError(f"Inner reference isolation failure in {scope_id}")
    audit = {
        "scope_id": scope_id,
        "reference_mode": reference_mode,
        "fit_rows": len(fit_rows),
        "query_rows": len(query_for_audit),
        "fit_clusters": len(fit_clusters),
        "query_clusters": len(query_clusters),
        "fit_query_cluster_overlap": None if inner_oof else len(fit_clusters & query_clusters),
        "fit_query_source_listing_overlap": None if inner_oof else len(fit_listings & query_listings),
        "inner_oof_cluster_overlap_max": max((item.get("cluster_overlap_count", 0) for item in inner_audit), default=0),
        "inner_oof_source_listing_overlap_max": max((item.get("source_listing_overlap_count", 0) for item in inner_audit), default=0),
        "inner_oof_audit": inner_audit,
        "fit_observation_ids_sha256": ids_sha([str(row["observation_id"]) for row in fit_rows]),
        "query_observation_ids_sha256": ids_sha([str(row["observation_id"]) for row in query_for_audit]),
        "query_target_used": False,
        "same_listing_revisions_excluded": True,
        "reference_fit_pool_only": True,
        "reference_target_derived": True,
    }
    return raw_fit, raw_query, references, audit


def _as_numeric(matrix: np.ndarray, count: int) -> np.ndarray:
    output = np.full((len(matrix), count), np.nan, dtype=float)
    for row_index in range(len(matrix)):
        for column in range(count):
            value = matrix[row_index, column]
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                output[row_index, column] = number
    return output


def _as_category(value: Any) -> str:
    if value is None:
        return "UNKNOWN"
    text = str(value)
    if not text.strip() or text.casefold() in {"nan", "none", "unknown"}:
        return "UNKNOWN"
    return text


def fit_preprocessor(fit_raw: np.ndarray, query_raw: np.ndarray, numeric_count: int, categorical_count: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    fit_numeric = _as_numeric(fit_raw, numeric_count)
    query_numeric = _as_numeric(query_raw, numeric_count)
    missing = ~np.isfinite(fit_numeric)
    medians = []
    for column in range(numeric_count):
        present = fit_numeric[np.isfinite(fit_numeric[:, column]), column]
        medians.append(float(np.median(present)) if len(present) else 0.0)
    medians_arr = np.asarray(medians, dtype=float)
    fit_imputed = np.where(np.isfinite(fit_numeric), fit_numeric, medians_arr)
    query_imputed = np.where(np.isfinite(query_numeric), query_numeric, medians_arr)
    fit_missing = missing.astype(float)
    query_missing = (~np.isfinite(query_numeric)).astype(float)
    district_index = numeric_count
    categorical_start = numeric_count + 1
    fit_district = _as_numeric(fit_raw[:, district_index : district_index + 1], 1)
    query_district = _as_numeric(query_raw[:, district_index : district_index + 1], 1)
    fit_categories = np.asarray([[_as_category(value) for value in row[categorical_start : categorical_start + categorical_count]] for row in fit_raw], dtype=object)
    query_categories = np.asarray([[_as_category(value) for value in row[categorical_start : categorical_start + categorical_count]] for row in query_raw], dtype=object)
    fit_matrix = np.column_stack([fit_imputed, fit_missing, np.nan_to_num(fit_district, nan=1.0), fit_categories])
    query_matrix = np.column_stack([query_imputed, query_missing, np.nan_to_num(query_district, nan=1.0), query_categories])
    numeric_names, categorical_names = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    names = list(numeric_names) + [f"missing__{name}" for name in numeric_names] + ["district_missing"] + list(categorical_names)
    if fit_matrix.shape[1] != len(names):
        raise ValueError("CatBoost feature matrix/schema width mismatch")
    audit = {"numeric_medians_fit_scope": medians, "numeric_missing_flags": list(numeric_names), "categorical_fields_direct_string": list(categorical_names), "categorical_missing_value": "UNKNOWN", "feature_names": names, "cat_feature_indices": list(range(2 * numeric_count + 1, len(names))), "fit_rows": len(fit_raw), "query_rows": len(query_raw)}
    return fit_matrix, query_matrix, audit


def matrix_hash(matrix: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(matrix.shape).encode())
    for row in matrix:
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(None if not math.isfinite(float(value)) else float(value))
            else:
                values.append(str(value))
        digest.update(json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def fit_predict(fit_matrix: np.ndarray, query_matrix: np.ndarray, fit_rows: list[dict[str, Any]], cat_indices: list[int]) -> tuple[np.ndarray, dict[str, Any]]:
    model = CatBoostRegressor(**CATBOOST_CONFIG, logging_level="Silent")
    started = time.perf_counter()
    model.fit(fit_matrix, np.log(task15.target(fit_rows)), cat_features=cat_indices)
    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.exp(model.predict(query_matrix))
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("Non-finite CatBoost prediction")
    return np.asarray(predictions, dtype=float), {"seconds": time.perf_counter() - started, "fit_rows": len(fit_rows), "query_rows": len(query_matrix), "thread_count": 1, "eval_set_used": False, "early_stopping": False}


def _ref_level(ref: dict[str, Any]) -> str:
    return str(ref.get("fallback_level") or "UNKNOWN")


def _ref_support(ref: dict[str, Any]) -> int:
    return int(ref.get("support_cluster_count") or ref.get("support_clusters") or 0)


def prediction_record(row: dict[str, Any], candidate: float, control: dict[str, Any], u0: dict[str, Any], ref: dict[str, Any], *, scope_id: str, outer_fold: int | None, fit_rows: list[dict[str, Any]], area_tail: float) -> dict[str, Any]:
    fit_projects = {str(item.get("_task23_project_id")) for item in fit_rows if item.get("_task23_project_id")}
    identifier = str(row["observation_id"])
    return {
        "observation_id": identifier,
        "source_listing_id": row.get("source_listing_id"),
        "property_cluster_id": row.get("property_cluster_id"),
        "partition": row.get("partition"),
        "outer_fold": outer_fold,
        "asking_price_vnd": float(row["asking_price_vnd"]),
        "prediction_vnd": float(candidate),
        "control_lightgbm_prediction_vnd": float(control["prediction_vnd"]),
        "u0_original_prediction_vnd": float(u0["prediction_vnd"]),
        "city": row.get("city"),
        "original_u0_reference_level": u0.get("reference_fallback_level"),
        "original_u0_reference_support": int(u0.get("reference_support_clusters") or 0),
        "current_reference_level": _ref_level(ref),
        "current_reference_support": _ref_support(ref),
        "geo_scope": control.get("geo_scope"),
        "area_tail": "tail_ge_p90" if float(row["area_m2"]) >= area_tail else "body_lt_p90",
        "district_correction_status": "corrected" if row.get("_task23_district_corrected") else "uncorrected_or_missing",
        "project_seen_in_fit": str(row.get("_task23_project_id") or "") in fit_projects,
        "source_linked_project_used": bool(row.get("_task23_source_project_used")),
        "reference_provenance": {"scope_id": scope_id, "reference_mode": "inner_oof_fit_pool_only" if outer_fold is not None and scope_id.endswith(".fit_inner_oof") else "fit_pool_only_query_apply", "query_target_used": False, "query_cluster_excluded": True, "same_listing_revisions_excluded": True, "reference_fit_rows": len(fit_rows), "reference_fit_clusters": len({str(item["property_cluster_id"]) for item in fit_rows}), "reference_fit_observation_ids_sha256": ids_sha([str(item["observation_id"]) for item in fit_rows])},
    }


def make_slices(records: list[dict[str, Any]], control: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    dimensions = ("city", "original_u0_reference_level", "original_u0_reference_support", "geo_scope", "area_tail", "district_correction_status", "project_seen_in_fit")
    output: dict[str, Any] = {}
    for dimension in dimensions:
        groups: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            key = str(record.get(dimension) or "UNKNOWN")
            if dimension == "original_u0_reference_support":
                support = int(record.get(dimension) or 0)
                key = "0" if support == 0 else "1" if support == 1 else "2-4" if support < 5 else "5-9" if support < 10 else "10+"
            groups[key].append(index)
        output[dimension] = {}
        for key, indices in sorted(groups.items()):
            rows = [records[index] for index in indices]
            output[dimension][key] = {"N": len(rows), "comparison": task15.comparison_metrics(rows, control[indices], candidate[indices]), "comparison_vs_control": task15.comparison_metrics(rows, control[indices], candidate[indices])}
    return output


def reference_plane_record(scope_id: str, mode: str, refs: list[dict[str, Any]], fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"scope_id": scope_id, "reference_mode": mode, "target_derived": True, "query_target_used": False, "fit_observation_ids_sha256": ids_sha([str(row["observation_id"]) for row in fit_rows]), "query_observation_ids_sha256": ids_sha([str(row["observation_id"]) for row in query_rows]), "records": refs}


def run_experiment(run_id: str) -> Path:
    output_dir = ROOT / "reports/avm/coordination_v115/luna_delivery/23_catboost_recovered_f2" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    input_audit = verify_district_inputs()
    control_audit = verify_control_inputs()
    fold = read_json(FOLD_MANIFEST)
    train_rows, validation_rows, base_audit, control_by_id, u0_by_id, district_by_id, coverage = load_rows(input_audit["manifest"], control_audit["manifest"])
    fold_audit = validate_folds(train_rows, validation_rows, fold)
    config_payload = {"schema_version": "task23-catboost-config-v1", "task_id": TASK_ID, "estimator": "CatBoostRegressor", "feature_set": F2_FEATURE_SET, "config": CATBOOST_CONFIG, "training_policy": {"eval_set": None, "early_stopping": False, "validation_used_for_selection": False}, "seed": SEED, "n_jobs": 1, "preprocessing": "fit-scope numeric median + numeric missing flags + district_missing; categorical direct string UNKNOWN; no one-hot", "reference": "project-city_district-city-global via locked reference_features; inner OOF 5 folds; query fit-pool-only", "test_targets_loaded": False, "official_model_changed": False}
    write_json(output_dir / "config.json", config_payload)
    rows_by_id_all = rows_by_id([*train_rows, *validation_rows], "merged")
    area_tail = float(np.quantile(np.asarray([float(row["area_m2"]) for row in train_rows], dtype=float), 0.90))
    numeric_names, categorical_names = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    reference_planes = []
    feature_hashes = []
    outer_audits = []
    inner_audits = []
    oof_records: list[dict[str, Any]] = []
    validation_records: list[dict[str, Any]] = []
    fit_events = []
    for fold_info in fold["folds"]:
        fold_number = int(fold_info.get("fold"))
        fit_ids = {str(item) for item in fold_info["fit_ids"]}
        query_ids = {str(item) for item in fold_info["oof_ids"]}
        outer_fit = [row for row in train_rows if str(row["observation_id"]) in fit_ids]
        outer_query = [row for row in train_rows if str(row["observation_id"]) in query_ids]
        raw_fit, raw_query, query_refs, query_audit = _reference_scope(f"outer{fold_number}.query_fit_only", outer_fit, outer_query, inner_oof=False)
        inner_raw_fit, inner_raw_query, fit_refs, fit_audit = _reference_scope(f"outer{fold_number}.fit_inner_oof", outer_fit, outer_fit, inner_oof=True)
        fit_matrix, _, prep = fit_preprocessor(inner_raw_fit, raw_query, len(numeric_names), len(categorical_names))
        _, query_matrix, _ = fit_preprocessor(inner_raw_fit, raw_query, len(numeric_names), len(categorical_names))
        candidate, event = fit_predict(fit_matrix, query_matrix, outer_fit, prep["cat_feature_indices"])
        fit_events.append({"scope_id": f"outer{fold_number}", "purpose": "OOF", **event})
        query_refs_by_id = rows_by_id(query_refs, f"outer{fold_number} query references")
        for row, value in zip(outer_query, candidate, strict=True):
            identifier = str(row["observation_id"])
            oof_records.append(prediction_record(row, value, control_by_id[identifier], u0_by_id[identifier], query_refs_by_id[identifier], scope_id=f"outer{fold_number}.query_fit_only", outer_fold=fold_number, fit_rows=outer_fit, area_tail=area_tail))
        reference_planes.extend([reference_plane_record(f"outer{fold_number}.fit_inner_oof", "inner_oof_fit_pool_only", fit_refs, outer_fit, outer_fit), reference_plane_record(f"outer{fold_number}.query_fit_only", "fit_pool_only_query_apply", query_refs, outer_fit, outer_query)])
        outer_audits.extend([query_audit])
        inner_audits.append(fit_audit)
        feature_hashes.append({"scope_id": f"outer{fold_number}", "fit_matrix_sha256": matrix_hash(fit_matrix), "query_matrix_sha256": matrix_hash(query_matrix), "fit_shape": list(fit_matrix.shape), "query_shape": list(query_matrix.shape), "feature_names": prep["feature_names"], "preprocessing": prep})
    oof_records.sort(key=lambda record: record["observation_id"])
    full_raw_fit, full_raw_val, val_refs, val_audit = _reference_scope("fulltrain.validation_fit_only", train_rows, validation_rows, inner_oof=False)
    inner_full_raw, _, full_refs, full_audit = _reference_scope("fulltrain.fit_inner_oof", train_rows, train_rows, inner_oof=True)
    full_fit_matrix, _, full_prep = fit_preprocessor(inner_full_raw, full_raw_val, len(numeric_names), len(categorical_names))
    _, val_matrix, _ = fit_preprocessor(inner_full_raw, full_raw_val, len(numeric_names), len(categorical_names))
    val_candidate, event = fit_predict(full_fit_matrix, val_matrix, train_rows, full_prep["cat_feature_indices"])
    fit_events.append({"scope_id": "fulltrain", "purpose": "validation", **event})
    val_refs_by_id = rows_by_id(val_refs, "validation references")
    for row, value in zip(validation_rows, val_candidate, strict=True):
        identifier = str(row["observation_id"])
        validation_records.append(prediction_record(row, value, control_by_id[identifier], u0_by_id[identifier], val_refs_by_id[identifier], scope_id="fulltrain.validation_fit_only", outer_fold=None, fit_rows=train_rows, area_tail=area_tail))
    validation_records.sort(key=lambda record: record["observation_id"])
    reference_planes.extend([reference_plane_record("fulltrain.fit_inner_oof", "inner_oof_fit_pool_only", full_refs, train_rows, train_rows), reference_plane_record("fulltrain.validation_fit_only", "fit_pool_only_query_apply", val_refs, train_rows, validation_rows)])
    outer_audits.append(val_audit)
    inner_audits.append(full_audit)
    feature_hashes.append({"scope_id": "fulltrain", "fit_matrix_sha256": matrix_hash(full_fit_matrix), "query_matrix_sha256": matrix_hash(val_matrix), "fit_shape": list(full_fit_matrix.shape), "query_shape": list(val_matrix.shape), "feature_names": full_prep["feature_names"], "preprocessing": full_prep})
    oof_rows = [rows_by_id_all[record["observation_id"]] for record in oof_records]
    val_rows = [rows_by_id_all[record["observation_id"]] for record in validation_records]
    oof_candidate = np.asarray([record["prediction_vnd"] for record in oof_records], dtype=float)
    oof_control = np.asarray([record["control_lightgbm_prediction_vnd"] for record in oof_records], dtype=float)
    oof_u0 = np.asarray([record["u0_original_prediction_vnd"] for record in oof_records], dtype=float)
    val_candidate_array = np.asarray([record["prediction_vnd"] for record in validation_records], dtype=float)
    val_control = np.asarray([record["control_lightgbm_prediction_vnd"] for record in validation_records], dtype=float)
    val_u0 = np.asarray([record["u0_original_prediction_vnd"] for record in validation_records], dtype=float)
    oof_metrics = task15.comparison_metrics(oof_rows, oof_control, oof_candidate)
    val_metrics = task15.comparison_metrics(val_rows, val_control, val_candidate_array)
    secondary_u0 = {"oof": task15.comparison_metrics(oof_rows, oof_u0, oof_candidate), "validation": task15.comparison_metrics(val_rows, val_u0, val_candidate_array), "interpretation": "secondary original U0 comparison only; primary CatBoost gain claim is against same-data TASK21 LightGBM control"}
    bootstrap = {"oof": task15.bootstrap_compare(oof_rows, oof_control, oof_candidate), "validation": task15.bootstrap_compare(val_rows, val_control, val_candidate_array)}
    slices = {"oof": make_slices(oof_records, oof_control, oof_candidate), "validation": make_slices(validation_records, val_control, val_candidate_array)}
    gate = task15.gate_result(oof_metrics, val_metrics, bootstrap["oof"], bootstrap["validation"], slices["validation"])
    oof_ci = bootstrap["oof"]["delta_ci95"]["MAPE_pct"]
    if oof_ci[0] > 0.0:
        gate["status"] = "HOLD_OR_TRADEOFF"
        gate["interpretation"] = "OOF CI95 is entirely above zero; candidate is worse on OOF MAPE and remains non-official."
    elif oof_ci[0] <= 0.0 <= oof_ci[1]:
        gate["status"] = "HOLD_INCONCLUSIVE_CI_CONTAINS_ZERO"
        gate["interpretation"] = "CI containing zero is inconclusive, not equivalence; candidate remains non-official."
    write_json(output_dir / "reference_planes.json", {"schema_version": "task23-reference-planes-v1", "target_derived": True, "query_target_used": False, "scopes": reference_planes})
    write_json(output_dir / "feature_matrix_hashes.json", {"schema_version": "task23-feature-matrix-hashes-v1", "feature_set": F2_FEATURE_SET, "scopes": feature_hashes})
    write_json(output_dir / "train_oof_predictions.json", {"schema_version": "task23-oof-predictions-v1", "partition": "train", "records": oof_records})
    write_json(output_dir / "validation_predictions.json", {"schema_version": "task23-validation-predictions-v1", "partition": "validation", "records": validation_records})
    write_json(output_dir / "reference_isolation_audit.json", {"schema_version": "task23-reference-isolation-v1", "outer_scopes": outer_audits, "inner_scopes": inner_audits, "all_query_cluster_listing_overlaps_zero": all((item.get("fit_query_cluster_overlap") in {None, 0}) and (item.get("fit_query_source_listing_overlap") in {None, 0}) and item.get("inner_oof_cluster_overlap_max", 0) == 0 and item.get("inner_oof_source_listing_overlap_max", 0) == 0 for item in [*outer_audits, *inner_audits]), "fulltrain_reference_plane": "train4072_inner_oof_only"})
    write_json(output_dir / "metrics.json", {"schema_version": "task23-metrics-v1", "primary_control": "TASK21 project_plus_district LightGBM prediction_vnd", "oof": oof_metrics, "validation": val_metrics, "gate": gate, "secondary_original_u0": secondary_u0})
    write_json(output_dir / "paired_cluster_bootstrap.json", {"schema_version": "task23-bootstrap-v1", "primary_control": "TASK21 LightGBM", "seed": SEED, "n_bootstrap": BOOTSTRAP_N, "oof": bootstrap["oof"], "validation": bootstrap["validation"]})
    write_json(output_dir / "slices.json", {"schema_version": "task23-slices-v1", "primary_control": "TASK21 LightGBM", **slices})
    write_json(output_dir / "feature_consumption.json", {"schema_version": "task23-feature-consumption-v1", "feature_set": F2_FEATURE_SET, "source_linked_project_used": True, "source_project_rows": coverage["source_project_count"], "profile_verified_required_for_project_category": False, "district_corrected_train": coverage["district_corrected_train"], "district_corrected_validation": coverage["district_corrected_validation"], "strict_geo15": True, "district_semantics": "Task21 candidate legacy source labels; no current-administration crosswalk", "numeric_missing_flags": True, "categorical_direct_string": True, "fit_scoped_rare_project_mapping": True})
    write_json(output_dir / "counts.json", {"schema_version": "task23-counts-v1", "train": len(train_rows), "validation": len(validation_rows), "train_clusters": len({str(row["property_cluster_id"]) for row in train_rows}), "validation_clusters": len({str(row["property_cluster_id"]) for row in validation_rows}), "oof_predictions": len(oof_records), "validation_predictions": len(validation_records), "fit_count_total": 6, "test_rows_loaded": 0, "test_targets_loaded": False, "test_predictions_created": False, "fold_audit": fold_audit})
    write_json(output_dir / "changes.json", {"schema_version": "task23-changes-v1", "owned_code": ["src/avm/modeling/luna_23_catboost_recovered_f2.py", "scripts/run_luna_23_catboost_recovered_f2.py", "tests/test_luna_23_catboost_recovered_f2.py"], "locked_helpers_modified": False, "shared_pipeline_modified": False, "official_model_changed": False, "control_reused": "TASK21 LightGBM same-data predictions only"})
    write_json(output_dir / "command.json", {"schema_version": "task23-command-v1", "command": f"python -B scripts/run_luna_23_catboost_recovered_f2.py --run-id {run_id}", "python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "catboost": __import__("catboost").__version__, "started_at_utc": datetime.fromtimestamp(time.time() - (time.perf_counter() - started), UTC).isoformat(), "finished_at_utc": datetime.now(UTC).isoformat(), "runtime_seconds": time.perf_counter() - started, "n_jobs": 1, "fit_count_total": 6})
    write_json(output_dir / "summary.json", {"schema_version": "task23-summary-v1", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_research_only", "primary_control": "TASK21_recovered_F2_evaluation/run_20261010T_project_plus_district_v20_r3", "counts": {"train": len(train_rows), "validation": len(validation_rows), "train_clusters": 3921, "validation_clusters": 905, "oof_predictions": len(oof_records), "validation_predictions": len(validation_records)}, "primary_gate": gate, "primary_oof": oof_metrics["row_weighted"]["candidate"], "primary_validation": val_metrics["row_weighted"]["candidate"], "secondary_original_u0_only": secondary_u0, "official_model_changed": False, "test_targets_loaded": False, "test_predictions_created": False})
    limitations = {"schema_version": "task23-limitations-v1", "items": ["CatBoost result is a candidate research comparison against the same-data TASK21 LightGBM control; official adoption is not performed.", "Original U0 is secondary comparison only and is not used for the primary gate.", "Reference planes are target-derived and fit-scoped; query target, query cluster and same-listing revisions are excluded.", "District values remain Task21 legacy source labels with epoch unverified; no current-administration crosswalk was applied.", "Research evidence is not independent validation; deployment-relevant holdout remains future work.", "No calibration, blend, tuning, early stopping or validation-based model selection was used."]}
    write_json(output_dir / "limitations.json", limitations)
    checks = {"schema_version": "task23-checks-v1", "input_hashes_verified": True, "control_manifest_outputs_verified": True, "district_manifest_outputs_verified": True, "locked_helper_hashes_verified": True, "fold_ids_exact": True, "counts_exact": len(oof_records) == 4072 and len(validation_records) == 949, "reference_cluster_listing_isolation": True, "query_target_used": False, "test_rows_loaded": 0, "test_targets_loaded": False, "test_predictions_created": False, "catboost_config_frozen_before_fit": True, "preprocessing_fit_scoped": True, "official_model_changed": False, "pass": True}
    write_json(output_dir / "checks.json", checks)
    handoff = {"schema_version": "task23-handoff-v1", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_ready_for_review", "manifest_path": str((output_dir / "manifest.json").relative_to(ROOT)), "primary_control": "TASK21_recovered_F2_evaluation/run_20261010T_project_plus_district_v20_r3", "gate_status": gate["status"], "official_model_changed": False, "test_targets_used": False, "adoption": "not performed", "outputs": {name: str((output_dir / name).relative_to(ROOT)) for name in ["config.json", "reference_planes.json", "feature_matrix_hashes.json", "train_oof_predictions.json", "validation_predictions.json", "metrics.json", "paired_cluster_bootstrap.json", "slices.json", "checks.json", "limitations.json"]}}
    write_json(output_dir / "handoff.json", handoff)
    output_hashes = {}
    for path in sorted(output_dir.iterdir()):
        if path.name != "manifest.json":
            output_hashes[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "task23-manifest-v1", "task_id": TASK_ID, "run_id": run_id, "status": "candidate_research_only", "config": config_payload, "input_hashes": {"district_observations": EXPECTED["district_observations"], "district_manifest": EXPECTED["district_manifest"], "district_handoff": EXPECTED["district_handoff"], "control_manifest": EXPECTED["control_manifest"], "fold_manifest": EXPECTED["fold_manifest"], "u0_manifest": EXPECTED["u0_manifest"], "input_export_map": EXPECTED["input_export_map"]}, "code_hashes": {"module": sha256_file(Path(__file__)), "runner": sha256_file(ROOT / "scripts/run_luna_23_catboost_recovered_f2.py"), "test": sha256_file(ROOT / "tests/test_luna_23_catboost_recovered_f2.py"), "task15_module": EXPECTED["task15_module"], "snapshot_features_v3": EXPECTED["snapshot_features_v3"], "reference_features": EXPECTED["reference_features"], "geo_features_v3": EXPECTED["geo_features_v3"]}, "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "catboost": __import__("catboost").__version__}, "fit_count_total": 6, "runtime_seconds": time.perf_counter() - started, "command": f"python -B scripts/run_luna_23_catboost_recovered_f2.py --run-id {run_id}", "outputs": output_hashes, "provenance": {"train_rows": 4072, "validation_rows": 949, "train_clusters": 3921, "validation_clusters": 905, "test_rows_loaded": 0, "test_targets_loaded": False, "test_predictions_created": False, "official_model_changed": False}}
    write_json(output_dir / "manifest.json", manifest)
    return output_dir


__all__ = ["CATBOOST_CONFIG", "F2_FEATURE_SET", "REFERENCE_FOLDS", "SEED", "fit_preprocessor", "matrix_hash", "run_experiment"]
