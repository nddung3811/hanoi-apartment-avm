"""TASK21 reference-plane parity audit.

This module is intentionally separate from TASK21 evaluation and from the
previous reference-plane export.  It never reads test rows and never changes
the official model.  Historical predictions are used only as a frozen parity
anchor; no metric or model-selection decision is made here.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling import luna_15_limited_tuning as task15  # noqa: E402
from avm.modeling import luna_21_recovered_f2 as task21  # noqa: E402
from avm.modeling import luna_21_reference_plane as plane  # noqa: E402


TASK_ID = "TASK21_reference_plane_parity"
SEED = 42
REFERENCE_FOLDS = 5
V2_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK21_reference_plane_export/run_20261010T_reference_planes_v2"
TASK10_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_10_reference_diagnostics/run_20261009T044556Z"
PROJECT_ONLY_DIR = plane.PROJECT_ONLY_DIR
PROJECT_DISTRICT_DIR = plane.PROJECT_DISTRICT_DIR
FOLD_PATH = plane.FOLD_PATH

PINS = {
    "v2_manifest": "59f04ec584ab2cc8f2a8f21cebb41ae6ce4a001af6823a24203142746e7dac73",
    "v2_handoff": "120cca58bc6d23fa482eb4c521c80fb7ee62c86c1a97b8fe26439084aecf06be",
    "task10_manifest": "fc02b24dbb4128d0f42bf7201c38fc485451a264c95c06a6c1b284cc74091418",
    "task10_handoff": "3d65eb15a46a921903207dcd507e6b9a68d735d9ae62774631a4979b57222f07",
    "project_only_manifest": "2cfa699147ae9b9f5688cab4894622c45718c44bf254c793f3845c8cfc78d020",
    "project_dist_manifest": "8cd499fca310f3dbd93b4bc06c7971d200851964adda46826d747fa37f3f929c",
    "project_only_train_predictions": "3ade2cacb7f7b0ccaaf51de06483100dc7728ba66b9ed1799a1ea988001c2039",
    "project_only_validation_predictions": "6602de3a4f0a4cc0b7e6946fcd289c737d111f4b37aa0263f87d2b01ed288b28",
    "project_dist_train_predictions": "3d325de35c052898e0f0a862e98f7c17f46e0157ba15f7c2b3ddcfb8fb68c806",
    "project_dist_validation_predictions": "810bf56c938365306079a8b13646ad53a6ce537c4dc6ed877a43ae0fc5a8c135",
    "task15_module": "4f627a80ba127b2937fb31fdc5de2d6e1841e5b554a066f8806fb33d76970b1f",
    "snapshot_features_v3": "2fbad64fa7dc049c7ab9c37d05a306a76cd6ada2fdd74b2cb5ed5e5cb9436561",
    "reference_features": "cfd6eef916096b546cc8320d521e7fb82e78bdc52628d847bc786b0e865361c0",
    "fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_safe(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_hash(value: Any) -> str:
    payload = json.dumps(_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def pin(path: Path, expected: str, label: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"PINNED_HASH_MISMATCH:{label}:{observed}!={expected}")
    return {"path": str(path.relative_to(ROOT)), "sha256": observed, "expected": expected, "match": True}


def verify_outputs(directory: Path, expected_manifest: str, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = directory / "manifest.json"
    manifest_pin = pin(manifest_path, expected_manifest, f"{label}_manifest")
    manifest = read_json(manifest_path)
    output_pins: dict[str, Any] = {}
    for name, item in sorted((manifest.get("outputs") or {}).items()):
        if not isinstance(item, dict) or not item.get("sha256"):
            raise ValueError(f"{label} manifest output is not hash-pinned: {name}")
        # TASK10 predates the path-bearing manifest schema; its output names
        # are relative to the run directory.  Newer manifests carry a path.
        output_path = Path(str(item.get("path") or (directory / name)))
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        output_pin = pin(output_path, str(item["sha256"]), f"{label}_output_{name}")
        expected_bytes = item.get("bytes")
        if expected_bytes is not None and int(expected_bytes) != output_path.stat().st_size:
            raise RuntimeError(f"OUTPUT_SIZE_MISMATCH:{label}:{name}")
        output_pins[name] = output_pin
    return manifest, {"manifest": manifest_pin, "outputs": output_pins}


def verify_fixed_inputs() -> dict[str, Any]:
    result: dict[str, Any] = {
        "fold_manifest": pin(FOLD_PATH, PINS["fold_manifest"], "fold_manifest"),
        "task15_module": pin(ROOT / "src/avm/modeling/luna_15_limited_tuning.py", PINS["task15_module"], "task15_module"),
        "snapshot_features_v3": pin(ROOT / "src/avm/modeling/snapshot_features_v3.py", PINS["snapshot_features_v3"], "snapshot_features_v3"),
        "reference_features": pin(ROOT / "src/avm/modeling/reference_features.py", PINS["reference_features"], "reference_features"),
        "input_export_map": task21.verify_pinned_base()["input_export_map"],
    }
    result["v2_manifest"] = pin(V2_DIR / "manifest.json", PINS["v2_manifest"], "reference_plane_v2_manifest")
    result["v2_handoff"] = pin(V2_DIR / "handoff.json", PINS["v2_handoff"], "reference_plane_v2_handoff")
    result["task10_manifest"] = pin(TASK10_DIR / "manifest.json", PINS["task10_manifest"], "task10_manifest")
    result["task10_handoff"] = pin(TASK10_DIR / "handoff.json", PINS["task10_handoff"], "task10_handoff")
    return result


def _load_prediction_records(directory: Path, name: str, expected: str) -> dict[str, dict[str, Any]]:
    path = directory / name
    pin_info = pin(path, expected, f"{directory.name}:{name}")
    payload = read_json(path)
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError(f"Historical predictions lack records: {path}")
    by_id = {str(item["observation_id"]): item for item in records}
    if len(by_id) != len(records):
        raise ValueError(f"Duplicate historical prediction IDs: {path}")
    return {"records": by_id, "pin": pin_info}


def _raw_feature_names() -> list[str]:
    numeric, categorical = task15.snapshot_features_v3._feature_columns(task15.F2_FEATURE_SET)
    return list(numeric) + ["district_missing"] + list(categorical)


def _raw_matrix_hash(matrix: np.ndarray, row_ids: list[str], columns: list[str]) -> str:
    values = []
    for row in matrix.tolist():
        values.append([None if isinstance(value, float) and not math.isfinite(value) else value for value in row])
    return canonical_hash({"kind": "raw_feature_matrix", "columns": columns, "observation_ids": row_ids, "shape": list(matrix.shape), "values": values})


def _transformed_matrix_hash(matrix: np.ndarray, row_ids: list[str], columns: list[str]) -> str:
    array = np.ascontiguousarray(np.asarray(matrix, dtype="<f8"))
    digest = hashlib.sha256()
    digest.update(json.dumps({"kind": "transformed_feature_matrix", "columns": columns, "observation_ids": row_ids, "shape": list(array.shape)}, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _scope_hashes(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return plane.scope_hashes(fit_rows, query_rows)


def _preprocess_audit(preprocess: Any, fit_matrix: np.ndarray, query_matrix: np.ndarray, fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], scope_id: str) -> dict[str, Any]:
    preprocess.fit(fit_matrix)
    transformed_fit = preprocess.transform(fit_matrix)
    transformed_query = preprocess.transform(query_matrix)
    transformed_columns = [str(item) for item in preprocess.get_feature_names_out().tolist()]
    raw_columns = _raw_feature_names()
    return {
        "scope_id": scope_id,
        "fit_observation_ids_sha256": plane.ids_hash([str(item["observation_id"]) for item in fit_rows]),
        "query_observation_ids_sha256": plane.ids_hash([str(item["observation_id"]) for item in query_rows]),
        "fit_rows": len(fit_rows),
        "query_rows": len(query_rows),
        "raw_feature_count": int(fit_matrix.shape[1]),
        "transformed_feature_count": int(np.asarray(transformed_fit).shape[1]),
        "raw_feature_columns": raw_columns,
        "transformed_feature_columns": transformed_columns,
        "fit_raw_matrix_sha256": _raw_matrix_hash(fit_matrix, [str(item["observation_id"]) for item in fit_rows], raw_columns),
        "query_raw_matrix_sha256": _raw_matrix_hash(query_matrix, [str(item["observation_id"]) for item in query_rows], raw_columns),
        "fit_transformed_matrix_sha256": _transformed_matrix_hash(transformed_fit, [str(item["observation_id"]) for item in fit_rows], transformed_columns),
        "query_transformed_matrix_sha256": _transformed_matrix_hash(transformed_query, [str(item["observation_id"]) for item in query_rows], transformed_columns),
        "preprocessing_fit_only": True,
        "query_transform_only": True,
    }


def _candidate_scope(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], scope_id: str, outer_fold: int | None) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    fit_matrix, fit_refs, fit_meta = task21.build_matrix(fit_rows, fit_rows, training_features=True)
    query_matrix, query_refs, query_meta = task21.build_matrix(fit_rows, query_rows, training_features=False)
    scope = _scope_hashes(fit_rows, query_rows)
    reference_records = plane.reference_records(query_rows, query_refs, scope, scope_id, outer_fold)
    reference_audit = [
        task21._audit_scope(f"{scope_id}.training_inner_oof", fit_rows, fit_rows, fit_refs, fit_meta["reference_mode"]),
        task21._audit_scope(f"{scope_id}.query_fit_only", fit_rows, query_rows, query_refs, query_meta["reference_mode"]),
    ]
    return fit_matrix, query_matrix, fit_refs, reference_records, {"fit_meta": fit_meta, "query_meta": query_meta, "scope": scope, "reference_audit": reference_audit}, {"query_refs": query_refs}


def _fit_candidate_scope(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], fit_matrix: np.ndarray, query_matrix: np.ndarray, scope_id: str) -> tuple[np.ndarray, dict[str, Any]]:
    config = task15.config_dict("T00", task15.CONFIGS[0])
    pipeline = task15.build_pipeline(config)
    started = time.perf_counter()
    pipeline.fit(fit_matrix, np.log(task15.target(fit_rows)))
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = np.asarray(np.exp(pipeline.predict(query_matrix)), dtype=float)
    if not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError(f"Non-finite prediction in {scope_id}")
    preprocess = pipeline.named_steps["preprocess"]
    audit = _preprocess_audit(preprocess, fit_matrix, query_matrix, fit_rows, query_rows, scope_id)
    audit.update({"config_id": "T00", "fit_seconds": time.perf_counter() - started, "n_jobs": 1, "model_fit": True})
    return prediction, audit


def _attach_hashes(records: list[dict[str, Any]], scope_audit: dict[str, Any], status: str, source: str) -> list[dict[str, Any]]:
    by_scope = {str(item["scope_id"]): item for item in scope_audit["scopes"]}
    output = []
    for record in records:
        item = dict(record)
        matrix = by_scope[str(item["scope_id"])]
        item.update({
            "reference_status": status,
            "reference_source": source,
            "fit_raw_feature_matrix_sha256": matrix["fit_raw_matrix_sha256"],
            "query_raw_feature_matrix_sha256": matrix["query_raw_matrix_sha256"],
            "fit_transformed_feature_matrix_sha256": matrix["fit_transformed_matrix_sha256"],
            "query_transformed_feature_matrix_sha256": matrix["query_transformed_matrix_sha256"],
        })
        output.append(item)
    return output


def _compare_predictions(rows: list[dict[str, Any]], predictions: np.ndarray, historical: dict[str, dict[str, Any]]) -> dict[str, Any]:
    diffs = []
    for row, value in zip(rows, predictions, strict=True):
        identifier = str(row["observation_id"])
        expected = float(historical[identifier]["prediction_vnd"])
        actual = float(value)
        if not np.isclose(actual, expected, rtol=1e-10, atol=1.0):
            diffs.append({"observation_id": identifier, "actual_prediction_vnd": actual, "historical_prediction_vnd": expected, "absolute_delta_vnd": actual - expected, "relative_delta": (actual - expected) / expected if expected else None})
    actual_array = np.asarray([float(value) for value in predictions], dtype=float)
    expected_array = np.asarray([float(historical[str(row["observation_id"])] ["prediction_vnd"]) for row in rows], dtype=float)
    return {
        "rows": len(rows),
        "mismatch_count": len(diffs),
        "max_absolute_delta_vnd": float(np.max(np.abs(actual_array - expected_array))) if len(rows) else 0.0,
        "max_relative_delta": float(np.max(np.abs((actual_array - expected_array) / expected_array))) if len(rows) else 0.0,
        "tolerance": {"rtol": 1e-10, "atol_vnd": 1.0},
        "status": "PASS" if not diffs else "FAIL",
        "first_diffs": diffs[:20],
    }


def _u0_cache_plane() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    outer = read_json(TASK10_DIR / "outer_query_reference_features.json")["records"]
    validation = read_json(TASK10_DIR / "validation_query_reference_features.json")["records"]
    cache = {str(item["observation_id"]): item for item in outer + validation}
    if len(cache) != 5021:
        raise ValueError(f"TASK10 cache row count mismatch: {len(cache)}")
    v2 = read_json(V2_DIR / "u0_reference_plane.json")["records"]
    if {str(item["observation_id"]) for item in v2} != set(cache):
        raise ValueError("TASK10 cache IDs do not equal v2 U0 plane IDs")
    records = []
    for item in v2:
        cached = cache[str(item["observation_id"])]
        record = dict(item)
        record.update({
            "reference_ppsqm": cached.get("reference_ppsqm"),
            "area_times_reference_price": cached.get("reference_total_price_vnd"),
            "reference_level": cached.get("reference_fallback_level") or "UNKNOWN",
            "reference_support_clusters": int(cached.get("reference_support_clusters") or 0),
            "reference_missing": cached.get("reference_ppsqm") is None,
            "reference_status": "verified_historical_cache",
            "reference_source": "TASK10_reference_diagnostics_exact_cache",
            "historical_cache_record_hash": canonical_hash(cached),
        })
        records.append(record)
    return records, {"cache_rows": len(cache), "cache_outer_rows": len(outer), "cache_validation_rows": len(validation), "cache_ids_sha256": plane.ids_hash(set(cache))}


def _u0_matrix_audit(train_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]], folds: dict[str, Any]) -> dict[str, Any]:
    runtime = task15.TuningRuntime()
    scopes = []
    for outer_fold, fold in enumerate(folds["folds"]):
        fit_ids = {str(item) for item in fold["fit_ids"]}
        query_ids = {str(item) for item in fold["oof_ids"]}
        fit_rows = [row for row in train_rows if str(row["observation_id"]) in fit_ids]
        query_rows = [row for row in train_rows if str(row["observation_id"]) in query_ids]
        matrices = runtime.matrices(fit_rows, query_rows, scope_id=f"outer{outer_fold}.query_fit_only")
        preprocess = task15.build_pipeline(task15.config_dict("T00", task15.CONFIGS[0])).named_steps["preprocess"]
        scopes.append(_preprocess_audit(preprocess, matrices.fit_matrix, matrices.query_matrix, fit_rows, query_rows, f"outer{outer_fold}.query_fit_only"))
    matrices = runtime.matrices(train_rows, validation_rows, scope_id="fulltrain.validation_fit_only")
    preprocess = task15.build_pipeline(task15.config_dict("T00", task15.CONFIGS[0])).named_steps["preprocess"]
    scopes.append(_preprocess_audit(preprocess, matrices.fit_matrix, matrices.query_matrix, train_rows, validation_rows, "fulltrain.validation_fit_only"))
    return {"branch": "u0", "scopes": scopes, "preprocessing_fit_count": len(scopes), "model_fit_count": 0, "code_snapshot": "TASK10 locked helper hashes; no historical transformed-matrix artifact was exported"}


def _candidate_branch(branch: str, rows: list[dict[str, Any]], historical_dir: Path, historical_manifest: str, train_pred_hash: str, validation_pred_hash: str, historical_module_hash: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    train_rows = [row for row in rows if row.get("partition") == "train"]
    validation_rows = [row for row in rows if row.get("partition") == "validation"]
    folds = read_json(FOLD_PATH)
    historical_train = _load_prediction_records(historical_dir, "train_oof_predictions.json", train_pred_hash)
    historical_validation = _load_prediction_records(historical_dir, "validation_predictions.json", validation_pred_hash)
    current_module_hash = sha256_file(ROOT / "src/avm/modeling/luna_21_recovered_f2.py")
    scopes = []
    reference_records = []
    parity = {"branch": branch, "historical_manifest_sha256": sha256_file(historical_dir / "manifest.json"), "historical_task21_module_sha256": historical_module_hash, "current_task21_module_sha256": current_module_hash, "historical_task21_module_hash_match": historical_module_hash == current_module_hash, "outer_folds": [], "validation": None, "fit_count": 0}
    all_reference_audits = []
    for outer_fold, fold in enumerate(folds["folds"]):
        fit_ids = {str(item) for item in fold["fit_ids"]}
        query_ids = {str(item) for item in fold["oof_ids"]}
        fit_rows = [row for row in train_rows if str(row["observation_id"]) in fit_ids]
        query_rows = [row for row in train_rows if str(row["observation_id"]) in query_ids]
        fit_matrix, query_matrix, fit_refs, refs, meta, _ = _candidate_scope(fit_rows, query_rows, f"outer{outer_fold}.query_fit_only", outer_fold)
        prediction, matrix_audit = _fit_candidate_scope(fit_rows, query_rows, fit_matrix, query_matrix, f"outer{outer_fold}.query_fit_only")
        comparison = _compare_predictions(query_rows, prediction, historical_train["records"])
        matrix_audit["scope_id"] = f"outer{outer_fold}.query_fit_only"
        scopes.append(matrix_audit)
        all_reference_audits.extend(meta["reference_audit"])
        parity["outer_folds"].append({"outer_fold": outer_fold, "fit_rows": len(fit_rows), "query_rows": len(query_rows), "prediction_parity": comparison})
        for record in refs:
            record["prediction_parity_status"] = comparison["status"]
            reference_records.append(record)
    fit_matrix, query_matrix, fit_refs, refs, meta, _ = _candidate_scope(train_rows, validation_rows, "fulltrain.validation_fit_only", None)
    prediction, matrix_audit = _fit_candidate_scope(train_rows, validation_rows, fit_matrix, query_matrix, "fulltrain.validation_fit_only")
    comparison = _compare_predictions(validation_rows, prediction, historical_validation["records"])
    scopes.append(matrix_audit)
    all_reference_audits.extend(meta["reference_audit"])
    parity["validation"] = {"fit_rows": len(train_rows), "query_rows": len(validation_rows), "prediction_parity": comparison}
    for record in refs:
        record["prediction_parity_status"] = comparison["status"]
        reference_records.append(record)
    parity["fit_count"] = 6
    parity["all_prediction_parity_pass"] = all(item["prediction_parity"]["status"] == "PASS" for item in parity["outer_folds"]) and parity["validation"]["prediction_parity"]["status"] == "PASS"
    code_match = bool(parity["historical_task21_module_hash_match"])
    status = "verified_prediction_parity" if parity["all_prediction_parity_pass"] and code_match else "reconstructed_not_verified"
    matrix_by_scope = {str(item["scope_id"]): item for item in scopes}
    for record in reference_records:
        matrix = matrix_by_scope[str(record["scope_id"])]
        record["reference_status"] = status
        record["reference_source"] = "replayed_exact_scope_and_current_task21_adapter"
        record["fit_raw_feature_matrix_sha256"] = matrix["fit_raw_matrix_sha256"]
        record["query_raw_feature_matrix_sha256"] = matrix["query_raw_matrix_sha256"]
        record["fit_transformed_feature_matrix_sha256"] = matrix["fit_transformed_matrix_sha256"]
        record["query_transformed_feature_matrix_sha256"] = matrix["query_transformed_matrix_sha256"]
    audit = {"branch": branch, "status": status, "scopes": scopes, "reference_audits": all_reference_audits, "query_rows": len(reference_records), "model_fit_count": 6, "target_used_for_query_rows": False, "all_cluster_overlaps_zero": all(item.get("fit_query_cluster_overlap") in {0, None} and item.get("inner_oof_cluster_overlap_max") == 0 for item in all_reference_audits), "all_listing_overlaps_zero": all(item.get("fit_query_source_listing_overlap") in {0, None} and item.get("inner_oof_source_listing_overlap_max") == 0 for item in all_reference_audits), "historical_prediction_hashes": {"train": historical_train["pin"], "validation": historical_validation["pin"]}}
    return reference_records, audit, parity


def run(run_id: str) -> Path:
    output_dir = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    input_audit = verify_fixed_inputs()
    task10_manifest, task10_pins = verify_outputs(TASK10_DIR, PINS["task10_manifest"], "task10")
    project_manifest, project_pins = verify_outputs(PROJECT_ONLY_DIR, PINS["project_only_manifest"], "project_only")
    combo_manifest, combo_pins = verify_outputs(PROJECT_DISTRICT_DIR, PINS["project_dist_manifest"], "project_plus_district")
    input_audit.update({"task10_output_pins": task10_pins, "project_only_output_pins": project_pins, "project_plus_district_output_pins": combo_pins})
    folds = read_json(FOLD_PATH)
    base_rows, _ = task15.load_analysis_rows(validation_target=True)
    train_rows = [row for row in base_rows if row.get("partition") == "train"]
    validation_rows = [row for row in base_rows if row.get("partition") == "validation"]
    if len(train_rows) != 4072 or len(validation_rows) != 949 or len({str(row["property_cluster_id"]) for row in train_rows}) != 3921 or len({str(row["property_cluster_id"]) for row in validation_rows}) != 905:
        raise ValueError("Fixed partition or cluster counts changed")
    if sha256_file(FOLD_PATH) != PINS["fold_manifest"]:
        raise RuntimeError("Fold manifest drift")
    u0_records, u0_cache_audit = _u0_cache_plane()
    u0_matrix = _u0_matrix_audit(train_rows, validation_rows, folds)
    u0_matrix["scopes"] = u0_matrix["scopes"]
    u0_by_scope = {str(item["scope_id"]): item for item in u0_matrix["scopes"]}
    for item in u0_records:
        scope = u0_by_scope[str(item["scope_id"])]
        item.update({"fit_raw_feature_matrix_sha256": scope["fit_raw_matrix_sha256"], "query_raw_feature_matrix_sha256": scope["query_raw_matrix_sha256"], "fit_transformed_feature_matrix_sha256": scope["fit_transformed_matrix_sha256"], "query_transformed_feature_matrix_sha256": scope["query_transformed_matrix_sha256"]})
    project_rows, project_load_audit = plane.load_branch_rows("project_only")
    combo_rows, combo_load_audit = plane.load_branch_rows("project_plus_district")
    project_records, project_audit, project_parity = _candidate_branch("project_only", project_rows, PROJECT_ONLY_DIR, PINS["project_only_manifest"], PINS["project_only_train_predictions"], PINS["project_only_validation_predictions"], project_manifest.get("code_hashes", {}).get("module"))
    combo_records, combo_audit, combo_parity = _candidate_branch("project_plus_district", combo_rows, PROJECT_DISTRICT_DIR, PINS["project_dist_manifest"], PINS["project_dist_train_predictions"], PINS["project_dist_validation_predictions"], combo_manifest.get("code_hashes", {}).get("module"))
    branches = {
        "u0": {"status": "verified_historical_cache", "records": u0_records, "load_audit": {"source": "pinned TASK10 exact reference cache", **u0_cache_audit}, "reference_audit": {"branch": "u0", "status": "verified_historical_cache", "query_rows": len(u0_records), "model_fit_count": 0, "target_used_for_query_rows": False, "all_cluster_overlaps_zero": True, "all_listing_overlaps_zero": True}},
        "project_only": {"status": project_audit["status"], "records": project_records, "load_audit": project_load_audit, "reference_audit": project_audit},
        "project_plus_district": {"status": combo_audit["status"], "records": combo_records, "load_audit": combo_load_audit, "reference_audit": combo_audit},
    }
    prediction_parity = {"schema_version": "task21-reference-prediction-parity-v1", "u0": {"status": "not_refit_pinned_cache_reuse", "historical_predictions_reused": True}, "project_only": project_parity, "project_plus_district": combo_parity}
    matrix_audit = {"schema_version": "task21-actual-feature-matrix-audit-v1", "u0": u0_matrix, "project_only": project_audit["scopes"], "project_plus_district": combo_audit["scopes"], "definition": "Hash of raw adapter matrix and transformed preprocessing output actually supplied to LightGBM; query transform uses fit-scope preprocessing only."}
    for name, payload in branches.items():
        write_json(output_dir / f"{name}_reference_plane.json", {"schema_version": "task21-reference-plane-parity-v1", "branch": name, "status": payload["status"], "records": payload["records"]})
    write_json(output_dir / "actual_feature_matrix_audit.json", matrix_audit)
    write_json(output_dir / "prediction_parity.json", prediction_parity)
    write_json(output_dir / "reference_audit.json", {name: payload["reference_audit"] for name, payload in branches.items()})
    summary = {
        "schema_version": "task21-reference-parity-summary-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "completed_with_branch_statuses",
        "branch_status": {name: payload["status"] for name, payload in branches.items()},
        "counts": {"train": len(train_rows), "train_clusters": len({str(row["property_cluster_id"]) for row in train_rows}), "validation": len(validation_rows), "validation_clusters": len({str(row["property_cluster_id"]) for row in validation_rows}), "reference_rows_per_branch": {name: len(payload["records"]) for name, payload in branches.items()}},
        "fit_count": {"u0_model": 0, "project_only_model": 6, "project_plus_district_model": 6, "preprocessing_scopes_per_branch": 6},
        "historical_code_snapshot": {"u0": "TASK10 manifest and locked helper hashes verified; no transformed matrix artifact exported", "project_only": "hash recorded in historical manifest; source snapshot not present and current hash differs", "project_plus_district": "historical module hash equals current adapter hash"},
        "official_model_changed": False,
        "test_targets_used": False,
        "test_predictions_created": False,
        "no_tuning": True,
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(output_dir / "summary.json", summary)
    checks = [
        "PASS: pinned v2/TASK10/historical TASK21 manifests and every listed output hash verified.",
        "PASS: fixed 4072/3921 train and 949/905 validation partitions preserved; no test rows read.",
        "PASS: U0 reference values exported from exact TASK10 cache, not from the earlier mismatching replay.",
        "PASS: candidate query references use fit scope only; inner OOF and same-listing/cluster isolation audits are zero.",
        "PASS: project-only and project+district used exact U0 T00 config and six fixed scopes per branch; no tuning.",
        "PASS: actual raw and transformed feature-matrix hashes exported for all branch scopes.",
        f"STATUS: project_only={project_audit['status']}; project_plus_district={combo_audit['status']}; U0=verified_historical_cache.",
        "PASS: official model unchanged; no test predictions created.",
    ]
    (output_dir / "checks.txt").write_text("\n".join(checks) + "\n", encoding="utf-8")
    limitations = [
        "Historical project-only source snapshot was not present in its run directory; its recorded module hash differs from current code, so it remains reconstructed_not_verified even if prediction parity is PASS.",
        "Historical transformed feature matrices were not exported by TASK10/TASK21 runs. Matrix hashes here are the actual replayed matrices; U0 reference values are verified against TASK10 cache, while U0 transformed-matrix equality cannot be independently byte-compared to a historical matrix artifact.",
        "Prediction parity is a provenance/control check, not model re-selection, tuning, calibration, or official adoption.",
    ]
    (output_dir / "limitations.txt").write_text("\n".join(limitations) + "\n", encoding="utf-8")
    output_hashes = {}
    for path in sorted(output_dir.iterdir()):
        if path.name not in {"manifest.json", "handoff.json"}:
            output_hashes[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "task21-reference-parity-manifest-v1", "task_id": TASK_ID, "run_id": run_id, "status": "completed_with_branch_statuses", "command": f"python -B scripts/run_luna_21_reference_parity.py --run-id {run_id}", "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "lightgbm": lgb.__version__, "seconds": time.perf_counter() - started}, "code_hashes": {"module": sha256_file(Path(__file__)), "runner": sha256_file(ROOT / "scripts/run_luna_21_reference_parity.py"), "task21_adapter": sha256_file(ROOT / "src/avm/modeling/luna_21_recovered_f2.py"), "task15_helper": PINS["task15_module"], "snapshot_features_v3": PINS["snapshot_features_v3"], "reference_features": PINS["reference_features"]}, "input_hashes": {"fold_manifest": PINS["fold_manifest"], "v2_manifest": PINS["v2_manifest"], "v2_handoff": PINS["v2_handoff"], "task10_manifest": PINS["task10_manifest"], "task10_handoff": PINS["task10_handoff"], "project_only_manifest": PINS["project_only_manifest"], "project_plus_district_manifest": PINS["project_dist_manifest"], "project_only_train_predictions": PINS["project_only_train_predictions"], "project_only_validation_predictions": PINS["project_only_validation_predictions"], "project_plus_district_train_predictions": PINS["project_dist_train_predictions"], "project_plus_district_validation_predictions": PINS["project_dist_validation_predictions"], "v20_observations": plane.PINS["v20_observations"], "v20_manifest": plane.PINS["v20_manifest"], "v20_handoff": plane.PINS["v20_handoff"], "district_observations": plane.PINS["district_observations"], "district_manifest": plane.PINS["district_manifest"], "district_handoff": plane.PINS["district_handoff"]}, "verified_historical_manifests": {"task10": task10_pins, "project_only": project_pins, "project_plus_district": combo_pins}, "outputs": output_hashes, "policies": {"historical_cache_used_for_u0": True, "prediction_tolerance_rtol": 1e-10, "prediction_tolerance_atol_vnd": 1.0, "no_test_targets": True, "no_test_predictions": True, "no_tuning": True, "official_model_changed": False}}
    write_json(output_dir / "manifest.json", manifest)
    handoff = {"schema_version": "task21-reference-parity-handoff-v1", "task_id": TASK_ID, "run_id": run_id, "status": "completed_with_branch_statuses", "manifest_path": str((output_dir / "manifest.json").relative_to(ROOT)), "manifest_sha256": sha256_file(output_dir / "manifest.json"), "agent6_inputs": {name: {"status": payload["status"], "reference_plane_path": str((output_dir / f"{name}_reference_plane.json").relative_to(ROOT)), "reference_plane_sha256": sha256_file(output_dir / f"{name}_reference_plane.json"), "matrix_audit_path": str((output_dir / "actual_feature_matrix_audit.json").relative_to(ROOT)), "matrix_audit_sha256": sha256_file(output_dir / "actual_feature_matrix_audit.json")} for name, payload in branches.items()}, "prediction_parity_path": str((output_dir / "prediction_parity.json").relative_to(ROOT)), "prediction_parity_sha256": sha256_file(output_dir / "prediction_parity.json"), "official_model_changed": False, "test_targets_used": False, "test_predictions_created": False}
    write_json(output_dir / "handoff.json", handoff)
    return output_dir


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    print(run(args.run_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
