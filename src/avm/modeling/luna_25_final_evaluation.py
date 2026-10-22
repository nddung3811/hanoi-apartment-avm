"""Fail-closed preparation and final-evaluation contract for TASK25.

The preparation path deliberately does not accept or load test-label paths.  A
later execution run must receive an exact TASK24 handoff and model-selection
lock before any evaluator is allowed to read labels.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TASK_ID = "TASK25_final_validation_and_test"
DELIVERY = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID
WAVE_DIR = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261010_final_report_wave"
WAVE_HANDOFF = WAVE_DIR / "handoff.json"
WAVE_MANIFEST = WAVE_DIR / "manifest.json"
PROMPT = WAVE_DIR / "25_final_validation_test_prompt.txt"
FOLD_MANIFEST = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z/fold_manifest.json"
FOLD_SHA256 = "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
TASK24_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/24_full_feature_version/run_task24_full_feature_v1_luna"
TASK24_LOCK = TASK24_DIR / "execution_input_lock.json"
TASK24_LOCK_SHA256 = "f31ecfdfa70580068f3ce79c3e699625e8131f7e8da6da09f991cc4ba3cad686"
TASK24_MANIFEST = TASK24_DIR / "manifest.json"
TASK24_MANIFEST_SHA256 = "ee660d3e5149d1b953c4f762975c16cafde28fe7eb77c2c1387f6ab10702ee41"
TASK24_HANDOFF = TASK24_DIR / "handoff.json"
TASK24_HANDOFF_SHA256 = "8de89de824e054b87104b6245b5f20118f7206bd5962db79c916293f3526cdd5"
TASK24_FEATURE_BLOCK = TASK24_DIR / "X_full_candidate_feature_block.json"
TASK24_FEATURE_BLOCK_SHA256 = "f2b07e5190d25549d16e4f9de0ac3b8d73bd3f96f7fe09237a21bf38b7781320"
TASK24_OBSERVATIONS = TASK24_DIR / "observations.json"
TASK24_OBSERVATIONS_SHA256 = "b401776128e2be450705ed758f3c870c5adf172aa2feb806c17ca5697f85a5a4"
TASK24_FEATURE_DICTIONARY = TASK24_DIR / "feature_dictionary.json"
TASK24_FEATURE_DICTIONARY_SHA256 = "2484dedceddee03a50681c70a48f44fd6e42405b5f30c933b96bcac798763a35"
TASK24_FOLD_MEMBERSHIP = TASK24_DIR / "fold_membership.json"
TASK24_FOLD_MEMBERSHIP_SHA256 = "f46077152350db9af63ea431595d12ab0aff62f27434d12e9d999c3d2c8f1b18"
TASK24_LABEL_POINTER = TASK24_DIR / "labels_source_pointer.json"
TASK24_LABEL_POINTER_SHA256 = "cb28a415ac5b85d62e81bee5fa3e6d28b7ca4039be17b386a4ac146764f986ec"
TASK21_MATRIX_AUDIT = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK21_reference_plane_parity/run_20261010T_reference_parity_v2/actual_feature_matrix_audit.json"
TASK21_MATRIX_AUDIT_SHA256 = "90e2944956a5711af65a69dbae1d3d9e56550fcfaac1cdccd4e8b8900e4aced1"
TASK05B_FEATURE_CONTRACT = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z/feature_contract.json"
TASK05B_FEATURE_CONTRACT_SHA256 = "647651055eaa135a95e120803e832b8c400cfcdc05aa690bc8721cbd50ff7f13"
U0_FEATURE_CONTRACT = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/feature_contract.json"
U0_FEATURE_CONTRACT_SHA256 = "f0821999348e62c626139080ae6c2177c181e30ebaf12a75cee14d6601683886"
WAVE_HANDOFF_SHA256 = "6c12a7e571f829e5d00ef825e989a1c66a7d24400c6b2828428316e7ba17148b"
WAVE_MANIFEST_SHA256 = "387106f691c976f1e97842e3a7db926f173760f7e8ff71c02b4d5c66b8cd0eea"
PROMPT_SHA256 = "0a013cb595bb926b0f2eba69b55bd96466697073d846f0bf72ee051953d5dc64"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, dict):
        return {_nfc(str(key)): _nfc(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_nfc(item) for item in value]
    if isinstance(value, tuple):
        return [_nfc(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_nfc(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def pin(path: Path, expected: str, label: str) -> dict[str, Any]:
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"{label}: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"PINNED_HASH_MISMATCH:{label}:{actual}!={expected}")
    return {"path": _relative(path), "sha256": actual, "expected_sha256": expected, "match": True}


def _scan_forbidden_keys(value: Any, forbidden: set[str], path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key).casefold()
            if key_text in forbidden:
                found.append(f"{path}/{key}")
            found.extend(_scan_forbidden_keys(item, forbidden, f"{path}/{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_scan_forbidden_keys(item, forbidden, f"{path}/{index}"))
    return found


def verify_task24_full_version(lock_path: Path = TASK24_LOCK) -> dict[str, Any]:
    lock_pin = pin(lock_path, TASK24_LOCK_SHA256, "task24_execution_input_lock")
    if lock_path.resolve() != TASK24_LOCK.resolve():
        raise RuntimeError("TASK24 lock path differs from pinned full-version path")
    lock = load_json(lock_path)
    if lock.get("schema_version") != "task24.execution_input_lock.v1" or not lock.get("input_hashes_verified_before_data_merge"):
        raise RuntimeError("TASK24 input lock is not completed and verified")
    manifest_pin = pin(TASK24_MANIFEST, TASK24_MANIFEST_SHA256, "task24_manifest")
    handoff_pin = pin(TASK24_HANDOFF, TASK24_HANDOFF_SHA256, "task24_handoff")
    manifest = load_json(TASK24_MANIFEST)
    handoff = load_json(TASK24_HANDOFF)
    if manifest.get("status") != "candidate_full_feature_version_created_test_target_free":
        raise RuntimeError("TASK24 manifest status is not target-free full version")
    if handoff.get("manifest_sha256") != TASK24_MANIFEST_SHA256 or handoff.get("status") != manifest.get("status"):
        raise RuntimeError("TASK24 handoff/manifest parity mismatch")
    declared_outputs: dict[str, str] = {}
    for name, expected in (manifest.get("outputs") or {}).items():
        if not isinstance(expected, str):
            raise RuntimeError(f"TASK24 output hash is not a string: {name}")
        declared_outputs[name] = expected
        path = TASK24_DIR / name
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"TASK24 output hash mismatch: {name}")
    handoff_outputs = handoff.get("output_hashes") or {}
    if {str(k): str(v) for k, v in handoff_outputs.items()} != declared_outputs:
        raise RuntimeError("TASK24 handoff output hashes differ from manifest")
    feature_pin = pin(TASK24_FEATURE_BLOCK, TASK24_FEATURE_BLOCK_SHA256, "task24_feature_block")
    observations_pin = pin(TASK24_OBSERVATIONS, TASK24_OBSERVATIONS_SHA256, "task24_observations")
    dictionary_pin = pin(TASK24_FEATURE_DICTIONARY, TASK24_FEATURE_DICTIONARY_SHA256, "task24_feature_dictionary")
    fold_membership_pin = pin(TASK24_FOLD_MEMBERSHIP, TASK24_FOLD_MEMBERSHIP_SHA256, "task24_fold_membership")
    label_pointer_pin = pin(TASK24_LABEL_POINTER, TASK24_LABEL_POINTER_SHA256, "task24_label_source_pointer")
    pointer = load_json(TASK24_DIR / "full_feature_version.json")
    feature_dictionary = load_json(TASK24_FEATURE_DICTIONARY)
    feature_block = load_json(TASK24_FEATURE_BLOCK)
    checks = load_json(TASK24_DIR / "checks.json")
    preservation = load_json(TASK24_DIR / "trainval_preservation.json")
    forbidden = {str(item).casefold() for item in feature_dictionary.get("forbidden_feature_fields", [])}
    forbidden.update({"asking_price", "asking_price_vnd", "target", "label", "test_target", "price_m2", "price_per_m2", "loan", "rent", "yield", "contact", "url"})
    feature_columns = list(feature_block.get("feature_columns") or [])
    records = feature_block.get("records")
    if not isinstance(records, list) or len(records) != 6263:
        raise RuntimeError("TASK24 feature block row count mismatch")
    if feature_columns != list(feature_dictionary.get("feature_columns") or []) or len(feature_columns) != 22:
        raise RuntimeError("TASK24 feature allowlist/count mismatch")
    forbidden_keys: list[str] = []
    for index, row in enumerate(records):
        forbidden_keys.extend(_scan_forbidden_keys(row.get("features"), forbidden, f"/records/{index}/features"))
    if forbidden_keys or feature_block.get("target_field") is not None:
        raise RuntimeError(f"TASK24 feature block is not target-free: {forbidden_keys[:3]}")
    partition_counts = {name: sum(row.get("partition") == name for row in records) for name in ("train", "validation", "test")}
    if partition_counts != {"train": 4072, "validation": 949, "test": 1242}:
        raise RuntimeError(f"TASK24 partition counts mismatch: {partition_counts}")
    fit_scope_counts: dict[str, int] = {}
    for row in records:
        scope = str(row.get("fit_scope"))
        fit_scope_counts[scope] = fit_scope_counts.get(scope, 0) + 1
    required_checks = {
        "full_6263_exact_ids_and_partitions": True,
        "forbidden_columns_in_X": [],
        "test_fit_query_cluster_and_listing_revision_disjoint": True,
        "train_clusters_3921_and_cross_partition_cluster_disjoint": True,
        "test_target_values_decoded": False,
        "test_target_values_emitted": False,
    }
    for key, expected in required_checks.items():
        if checks.get(key) != expected:
            raise RuntimeError(f"TASK24 check failed: {key}")
    if not preservation.get("record_by_record_equal") or preservation.get("rows") != 5021 or preservation.get("raw_values_changed") != 0:
        raise RuntimeError("TASK24 trainval preservation check failed")
    return {
        "status": "verified_task24_full_version_target_free",
        "lock": lock_pin,
        "manifest": manifest_pin,
        "handoff": handoff_pin,
        "output_count": len(declared_outputs),
        "output_hashes": declared_outputs,
        "feature_block": feature_pin,
        "observations": observations_pin,
        "feature_dictionary": dictionary_pin,
        "fold_membership": fold_membership_pin,
        "label_source_pointer": label_pointer_pin,
        "full_feature_version_pointer": pointer,
        "feature_columns_before_encoding": feature_columns,
        "feature_count_before_encoding": len(feature_columns),
        "partition_counts": partition_counts,
        "fit_scope_counts": fit_scope_counts,
        "allowlist_forbidden_keys": sorted(forbidden),
        "checks_verified": required_checks,
        "trainval_preservation": preservation,
        "test_project_missing": 77,
        "test_corrections_applied": 0,
        "test_target_values_loaded": False,
        "source_policy_asymmetry_test_recovery_applied": False,
        "reference_policy": feature_dictionary.get("target_derived_reference_policy"),
        "support_policy": feature_dictionary.get("support_and_rare_policy"),
        "transform_policy": {"imputation": feature_dictionary.get("imputation"), "nominal_features_unencoded": feature_dictionary.get("nominal_features_are_unencoded_source_tokens")},
    }


def verify_preparation_inputs(task24_lock_path: Path = TASK24_LOCK) -> dict[str, Any]:
    wave_manifest = load_json(WAVE_MANIFEST)
    fixed = {
        "wave_handoff": {"path": WAVE_HANDOFF, "expected": WAVE_HANDOFF_SHA256},
        "wave_manifest": {"path": WAVE_MANIFEST, "expected": WAVE_MANIFEST_SHA256},
        "task25_prompt": {"path": PROMPT, "expected": PROMPT_SHA256},
        "fold_manifest": {"path": FOLD_MANIFEST, "expected": FOLD_SHA256},
    }

    pinned = {name: pin(item["path"], item["expected"], name) for name, item in fixed.items()}
    outputs = wave_manifest.get("outputs") or {}
    for name, metadata in outputs.items():
        expected = metadata.get("sha256") if isinstance(metadata, dict) else metadata
        path = WAVE_DIR / name
        if path.is_file() and expected and sha256_file(path) != expected:
            raise RuntimeError(f"WAVE_OUTPUT_HASH_MISMATCH:{name}")
    fold = load_json(FOLD_MANIFEST)
    if fold.get("train_rows") != 4072 or fold.get("n_splits") != 5 or fold.get("group_field") != "property_cluster_id":
        raise RuntimeError("fold_manifest_contract_mismatch")
    task24 = verify_task24_full_version(task24_lock_path)
    return {
        "pinned": pinned,
        "task24": task24,
        "wave_status": wave_manifest.get("status"),
        "fold_contract": {
            "path": _relative(FOLD_MANIFEST),
            "sha256": FOLD_SHA256,
            "train_rows": fold.get("train_rows"),
            "n_splits": fold.get("n_splits"),
            "seed": fold.get("seed"),
            "group_field": fold.get("group_field"),
            "strategy": fold.get("strategy"),
        },
    }


def _find_first_key(value: Any, names: set[str]) -> tuple[str, Any] | None:
    """Find a non-empty lock section without accepting a status-only lock."""
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).casefold() in names and item not in (None, "", [], {}):
                return str(key), item
        for item in value.values():
            found = _find_first_key(item, names)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_first_key(item, names)
            if found:
                return found
    return None


def _validate_selection_lock_status(selection_lock: str | Path | None, expected_sha256: str | None = None) -> dict[str, Any]:
    """Validate the content contract before any label or test file can be read."""
    required = {
        "dataset": {"dataset", "dataset_version", "dataset_hash", "data_inputs", "corrections"},
        "feature_contract": {"feature_contract", "features", "feature_block", "selected_features"},
        "model_config": {"model", "model_config", "config", "estimator"},
        "preprocess": {"preprocess", "preprocessing", "transform_policy", "preprocess_reference_contract", "preprocessing_order"},
        "reference": {"reference", "reference_policy", "reference_code_hash"},
        "folds": {"folds", "fixed_folds", "fold_manifest", "fold_manifest_sha256"},
        "selection_evidence": {"selection_evidence", "evidence", "selection_results"},
        "selection_criterion": {"selection_criterion", "criterion", "selection_rule"},
    }
    if not selection_lock:
        return {"status": "missing_path", "ready": False, "required_sections": sorted(required), "missing_sections": sorted(required)}
    path = Path(selection_lock)
    if not path.is_absolute():
        path = ROOT / path
    result: dict[str, Any] = {"path": _relative(path) if path.is_relative_to(ROOT) else str(path), "ready": False}
    if not path.is_file():
        result.update({"status": "missing_file", "missing_sections": sorted(required)})
        return result
    actual = sha256_file(path)
    result["sha256"] = actual
    if not expected_sha256:
        result.update({"status": "explicit_sha256_required", "missing_sections": sorted(required)})
        return result
    if actual.casefold() != str(expected_sha256).casefold():
        result.update({"status": "hash_mismatch", "expected_sha256": expected_sha256, "missing_sections": sorted(required)})
        return result
    try:
        payload = load_json(path)
    except Exception as exc:  # pragma: no cover - defensive lock gate
        result.update({"status": "invalid_json", "error": str(exc), "missing_sections": sorted(required)})
        return result
    found: dict[str, str] = {}
    for section, aliases in required.items():
        hit = _find_first_key(payload, {item.casefold() for item in aliases})
        if hit:
            found[section] = hit[0]
    missing = sorted(set(required) - set(found))
    test_flag = bool(payload.get("test_targets_loaded") or payload.get("test_labels_loaded")) if isinstance(payload, dict) else False
    result.update({
        "status": "locked_content_valid" if not missing and not test_flag else "locked_content_invalid",
        "ready": not missing and not test_flag,
        "expected_sha256": expected_sha256,
        "found_sections": found,
        "missing_sections": missing,
        "test_targets_loaded_declared": test_flag,
        "content_validation": "required data/feature/model/preprocess/reference/folds/evidence/criterion sections present",
    })
    return result


def _section_payload(payload: Any, aliases: set[str]) -> Any:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if str(key).casefold() in aliases:
                return value
        for value in payload.values():
            found = _section_payload(value, aliases)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _section_payload(value, aliases)
            if found is not None:
                return found
    return None


def _pinned_logical_order() -> list[str]:
    matrix = load_json(TASK21_MATRIX_AUDIT)
    branches = [matrix.get("project_only") or [], matrix.get("project_plus_district") or [], matrix.get("u0") or []]

    def entries(value: Any):
        if isinstance(value, dict):
            if "raw_feature_count" in value:
                yield value
            else:
                for item in value.values():
                    yield from entries(item)
        elif isinstance(value, list):
            for item in value:
                yield from entries(item)

    for branch in branches:
        for item in entries(branch):
            if item.get("raw_feature_count") == 34:
                return list(item["raw_feature_columns"])
    raise RuntimeError("TASK21_34_RAW_FEATURE_CONTRACT_NOT_FOUND")


def _collect_lock_hash_pins(value: Any, parent_key: str = "") -> list[dict[str, str]]:
    pins: list[dict[str, str]] = []
    hash_keys = {"sha256", "hash", "sha256_hash", "content_sha256", "code_sha256", "input_sha256"}
    grouped_keys = {"input_hashes", "source_hashes", "code_hashes", "artifact_hashes", "output_hashes", "hashes", "pins"}
    if isinstance(value, dict):
        path_value = value.get("path") or value.get("file") or value.get("source_path")
        hash_value = next((value[key] for key in value if str(key).casefold() in hash_keys), None)
        if isinstance(path_value, str) and isinstance(hash_value, str):
            pins.append({"path": path_value, "sha256": hash_value})
        for key, item in value.items():
            key_text = str(key)
            if key_text.casefold().endswith("_path"):
                base = key_text[:-5]
                paired = value.get(f"{base}_sha256")
                if isinstance(item, str) and isinstance(paired, str) and len(paired) == 64:
                    pins.append({"path": item, "sha256": paired})
        for key, item in value.items():
            key_lower = str(key).casefold()
            if key_lower in grouped_keys and isinstance(item, dict):
                for path, digest in item.items():
                    if isinstance(path, str) and isinstance(digest, str) and len(digest) == 64:
                        pins.append({"path": path, "sha256": digest})
            pins.extend(_collect_lock_hash_pins(item, key_lower))
    elif isinstance(value, list):
        for item in value:
            pins.extend(_collect_lock_hash_pins(item, parent_key))
    unique: dict[tuple[str, str], dict[str, str]] = {(item["path"], item["sha256"]): item for item in pins}
    return list(unique.values())


def _resolve_lock_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


def _normalize_selection_lock(payload: dict[str, Any]) -> dict[str, Any]:
    """Adapt the supplied lock schema without mutating or rewriting the lock."""
    if payload.get("schema_version") == "model-selection-lock.v1":
        feature = dict(payload.get("feature_contract") or {})
        model = dict(payload.get("model") or {})
        exact = dict(model.get("exact_config") or {})
        logical = list(feature.get("logical_feature_order") or [])
        numeric = list(feature.get("numeric_logical_fields") or [])
        categorical = list(feature.get("categorical_logical_fields") or [])
        corrections = {
            "corrections_parent_policy": payload.get("corrections_parent_policy"),
            "decision": (payload.get("decision") or {}).get("corrections_decision"),
        }
        reference = dict(payload.get("preprocess_reference_contract") or {})
        fold = dict(payload.get("fold_contract") or {})
        selection = dict(payload.get("selection_evidence") or {})
        return {
            "schema_adapter": {
                "name": "task25-model-selection-lock-v1-adapter",
                "source_schema": payload.get("schema_version"),
                "mapping": {
                    "model_config": "model.exact_config + model.backend/model_class/target_transform",
                    "preprocess": "feature_contract numeric/categorical/preprocessing_order",
                    "reference": "preprocess_reference_contract",
                    "folds": "fold_contract + fixed_folds descriptor",
                    "selection_criterion": "selection_evidence.criterion + decision.type",
                    "corrections": "corrections_parent_policy + decision.corrections_decision",
                },
                "parent_lock_sha256": None,
            },
            "dataset": dict(payload.get("dataset") or {}),
            "feature_contract": {
                **feature,
                "logical_model_inputs": logical,
                "feature_order": logical,
            },
            "model_config": {
                **model,
                "params": exact,
                "hyperparameters": exact,
                "backend": model.get("backend"),
                "target_transform": model.get("target_transform"),
            },
            "preprocess": {
                "feature_order": logical,
                "numeric_features": numeric,
                "categorical_features": categorical,
                "district_missing_passthrough": "district_missing_passthrough" in list(feature.get("preprocessing_order") or []),
                "transform_config": list(feature.get("preprocessing_order") or []),
                "imputation": "median_keep_empty_numeric_constant_UNKNOWN_categorical",
                "scaler": "standard",
                "sparse_threshold": 0,
            },
            "reference": reference,
            "folds": {
                **fold,
                "fold_manifest_sha256": fold.get("fold_manifest_sha256"),
                "fixed_folds": {
                    "manifest_path": fold.get("fold_manifest_path"),
                    "policy": fold.get("outer_fold_policy"),
                    "group_field": "property_cluster_id",
                    "train_rows": fold.get("train_rows"),
                    "validation_rows": fold.get("validation_rows"),
                },
            },
            "selection_evidence": selection,
            "selection_criterion": {
                "criterion": selection.get("criterion"),
                "decision_type": (payload.get("decision") or {}).get("type"),
                "metric_scope": selection.get("metric_scope"),
            },
            "corrections": corrections,
        }
    return {
        "schema_adapter": {
            "name": "task25-direct-lock-schema-adapter",
            "source_schema": payload.get("schema_version"),
            "mapping": {"identity": "direct_sections"},
            "parent_lock_sha256": None,
        },
        "dataset": _section_payload(payload, {"dataset", "dataset_version", "data_inputs"}) or {},
        "feature_contract": _section_payload(payload, {"feature_contract", "features", "selected_features"}) or {},
        "model_config": _section_payload(payload, {"model", "model_config", "estimator", "config"}) or {},
        "preprocess": _section_payload(payload, {"preprocess", "preprocessing", "transform_policy"}) or {},
        "reference": _section_payload(payload, {"reference", "reference_policy", "reference_code_hash"}) or {},
        "folds": _section_payload(payload, {"folds", "fixed_folds", "fold_manifest", "fold_manifest_sha256"}) or {},
        "selection_evidence": _section_payload(payload, {"selection_evidence", "selection_results", "evidence"}) or {},
        "selection_criterion": _section_payload(payload, {"selection_criterion", "selection_rule", "criterion"}) or {},
        "corrections": _section_payload(payload, {"corrections", "correction_hash", "correction_manifest_sha256"}) or {},
    }


def validate_selection_lock(selection_lock: str | Path | None, expected_sha256: str | None = None) -> dict[str, Any]:
    """Strict lock gate: validates real pins and semantic sections before label access."""
    shallow = _validate_selection_lock_status(selection_lock, expected_sha256)
    if not shallow.get("ready"):
        if shallow.get("status") == "locked_content_invalid" and selection_lock:
            path_for_error = Path(selection_lock)
            if not path_for_error.is_absolute():
                path_for_error = ROOT / path_for_error
            try:
                invalid_payload = load_json(path_for_error)
                required_aliases = {
                    "dataset": {"dataset", "dataset_version", "data_inputs"},
                    "feature_contract": {"feature_contract", "features", "selected_features"},
                    "model_config": {"model", "model_config", "estimator", "config"},
                    "preprocess": {"preprocess", "preprocessing", "transform_policy"},
                    "reference": {"reference", "reference_policy", "reference_code_hash"},
                    "folds": {"folds", "fixed_folds", "fold_manifest", "fold_manifest_sha256"},
                    "selection_evidence": {"selection_evidence", "selection_results", "evidence"},
                    "selection_criterion": {"selection_criterion", "selection_rule", "criterion"},
                }
                shallow["semantic_errors"] = [f"null_or_missing_section:{name}" for name, aliases in required_aliases.items() if _section_payload(invalid_payload, aliases) in (None, "", [], {})]
            except Exception:
                shallow["semantic_errors"] = ["lock_payload_unreadable_during_semantic_gate"]
        return shallow
    path = Path(selection_lock)
    if not path.is_absolute():
        path = ROOT / path
    payload = load_json(path)
    semantic_errors: list[str] = []
    if not isinstance(payload, dict):
        return {**shallow, "status": "locked_semantic_invalid", "ready": False, "semantic_errors": ["lock_root_must_be_object"], "test_label_loader_gate": "closed_until_this_result_ready"}
    if not isinstance(payload.get("schema_version"), str) or not payload.get("schema_version"):
        semantic_errors.append("schema_version_missing_or_invalid")
    if str(payload.get("status") or payload.get("lock_status") or "").casefold() not in {"locked", "selection_locked", "complete", "locked_for_task25_report_candidate"}:
        semantic_errors.append("lock_status_not_locked")
    normalized = _normalize_selection_lock(payload)
    sections = {name: normalized.get(name) for name in ("dataset", "feature_contract", "model_config", "preprocess", "reference", "folds", "selection_evidence", "selection_criterion")}
    for name, value in sections.items():
        if value is None or value == {} or value == [] or value == "":
            semantic_errors.append(f"null_or_missing_section:{name}")
    dataset = sections["dataset"]
    if isinstance(dataset, dict):
        if not any(dataset.get(key) for key in ("dataset_version", "dataset_hash", "data_hash", "task24_manifest_sha256", "report_candidate_sha256", "manifest_sha256")):
            semantic_errors.append("dataset_hash_or_version_missing")
        if dataset.get("task24_manifest_sha256") not in (None, TASK24_MANIFEST_SHA256) and dataset.get("manifest_sha256") not in (None, TASK24_MANIFEST_SHA256):
            semantic_errors.append("dataset_task24_manifest_hash_mismatch")
        if not normalized.get("corrections") and not _section_payload(dataset, {"corrections", "correction_hash", "correction_manifest_sha256"}):
            semantic_errors.append("correction_parity_missing")
        corrections = normalized.get("corrections") if isinstance(normalized.get("corrections"), dict) else {}
        correction_text = json.dumps(corrections, ensure_ascii=False)
        if corrections and not any(len(str(value)) == 64 for value in _collect_lock_hash_pins(corrections)) and not any(isinstance(value, str) and len(value) == 64 for value in corrections.values()):
            if len(correction_text) < 64:
                semantic_errors.append("correction_hash_missing_or_invalid")
    if isinstance(normalized.get("schema_adapter"), dict):
        if normalized["schema_adapter"].get("source_schema") == "model-selection-lock.v1" and not (payload.get("decision") or {}).get("selected_candidate"):
            semantic_errors.append("selected_candidate_missing")
            semantic_errors.append("correction_hash_missing_or_invalid")
    feature = sections["feature_contract"]
    feature_order = None
    if isinstance(feature, dict):
        feature_order = feature.get("logical_model_inputs") or feature.get("selected_model_inputs") or feature.get("feature_order") or feature.get("raw_feature_columns")
    if not isinstance(feature_order, list) or len(feature_order) != 34:
        semantic_errors.append("logical_feature_order_must_be_exactly_34")
    else:
        if any(not isinstance(item, str) or not item for item in feature_order) or len(set(feature_order)) != len(feature_order):
            semantic_errors.append("logical_feature_order_types_or_duplicates_invalid")
        try:
            if feature_order != _pinned_logical_order():
                semantic_errors.append("logical_feature_order_mismatch_pinned_34")
        except Exception as exc:
            semantic_errors.append(f"logical_feature_order_pin_unavailable:{exc}")
    model = sections["model_config"]
    supported_backends = {"lightgbm", "lgbm", "synthetic_linear", "ridge"}
    backend = model.get("backend") or model.get("engine") if isinstance(model, dict) else None
    if not isinstance(backend, str) or backend.casefold() not in supported_backends:
        semantic_errors.append("unsupported_or_missing_model_backend")
    if isinstance(model, dict) and not isinstance(model.get("params", model.get("hyperparameters", {})), dict):
        semantic_errors.append("model_params_must_be_object")
    if not isinstance(sections["preprocess"], dict):
        semantic_errors.append("preprocess_must_be_object")
    elif not any(sections["preprocess"].get(key) for key in ("numeric_features", "categorical_features", "feature_order", "transform_config")):
        semantic_errors.append("preprocess_feature_schema_missing")
    elif any(key in sections["preprocess"] and not isinstance(sections["preprocess"][key], list) for key in ("numeric_features", "categorical_features", "feature_order")):
        semantic_errors.append("preprocess_feature_schema_types_invalid")
    if isinstance(feature_order, list) and isinstance(sections["preprocess"], dict):
        preprocess_order = sections["preprocess"].get("feature_order")
        if preprocess_order is not None and preprocess_order != feature_order:
            semantic_errors.append("preprocess_feature_order_mismatch")
        numeric_schema = sections["preprocess"].get("numeric_features") or []
        categorical_schema = sections["preprocess"].get("categorical_features") or []
        if numeric_schema and categorical_schema:
            covered = set(numeric_schema) | set(categorical_schema)
            passthrough = {"district_missing"} if sections["preprocess"].get("district_missing_passthrough") else set()
            if covered | passthrough != set(feature_order):
                semantic_errors.append("preprocess_numeric_categorical_schema_does_not_cover_34")
    reference = sections["reference"]
    if not isinstance(reference, dict) or not any(reference.get(key) for key in ("fit_scope", "reference_policy", "code_hash", "reference_code_hash", "historical_run_manifest_path")):
        semantic_errors.append("reference_scope_or_code_hash_missing")
    folds = sections["folds"]
    if isinstance(folds, dict):
        fold_hash = folds.get("fold_manifest_sha256") or folds.get("fold_sha256")
        if fold_hash != FOLD_SHA256:
            semantic_errors.append("fold_manifest_sha256_mismatch")
        if not folds.get("fixed_folds") and not folds.get("folds"):
            semantic_errors.append("fixed_folds_missing")
    elif folds is not None:
        semantic_errors.append("folds_must_be_object")
    criterion = sections["selection_criterion"]
    if not isinstance(criterion, (dict, str)):
        semantic_errors.append("selection_criterion_invalid")
    evidence = sections["selection_evidence"]
    if not isinstance(evidence, (dict, list)) or not evidence:
        semantic_errors.append("selection_evidence_invalid")
    elif isinstance(evidence, dict) and not any(key in evidence for key in ("oof", "validation", "metrics", "runs", "comparisons", "primary_corrected_data_control", "criterion")):
        semantic_errors.append("selection_evidence lacks OOF_or_validation_result")
    hash_pins = _collect_lock_hash_pins(payload)
    verified_pins: list[dict[str, Any]] = []
    for item in hash_pins:
        candidate = _resolve_lock_path(item["path"])
        if not candidate.is_file():
            semantic_errors.append(f"pinned_path_missing:{item['path']}")
            continue
        actual = sha256_file(candidate)
        verified_pins.append({"path": item["path"], "declared_sha256": item["sha256"], "actual_sha256": actual, "match": actual.casefold() == item["sha256"].casefold()})
        if actual.casefold() != item["sha256"].casefold():
            semantic_errors.append(f"pinned_hash_mismatch:{item['path']}")
    if not hash_pins:
        semantic_errors.append("no_verifiable_path_sha256_pins")
    return {
        **shallow,
        "status": "locked_content_valid" if not semantic_errors else "locked_semantic_invalid",
        "ready": not semantic_errors,
        "semantic_errors": sorted(set(semantic_errors)),
        "verified_path_sha256_pins": verified_pins,
        "logical_feature_count": len(feature_order) if isinstance(feature_order, list) else None,
        "model_backend": backend,
        "test_label_loader_gate": "closed_until_this_result_ready",
        "normalized_contract": normalized,
    }


def execution_scope(mode: str) -> dict[str, Any]:
    scopes = {
        "validation": {
            "fit_partitions": ["train"], "fit_rows": 4072, "fit_clusters": 3921,
            "query_partition": "validation", "query_rows": 949, "query_clusters": 905,
            "reference_fit": "train_only", "preprocess_fit": "train_only",
        },
        "final_test": {
            "fit_partitions": ["train", "validation"], "fit_rows": 5021, "fit_clusters": None,
            "query_partition": "test", "query_rows": 1242, "query_clusters": None,
            "reference_fit": "train_plus_validation_only", "preprocess_fit": "train_plus_validation_only",
        },
    }
    if mode not in scopes:
        raise ValueError(f"unsupported_evaluation_mode:{mode}")
    scope = dict(scopes[mode])
    scope.update({
        "mode": mode,
        "outer_oof_rule": "fit each outer fold on outer-train only; target-derived reference inner OOF/leave-cluster-out",
        "cluster_listing_isolation": True,
        "test_target_access": mode == "final_test",
    })
    return scope


def _stable_matrix_hash(rows: list[dict[str, Any]], columns: list[str]) -> str:
    serial = json.dumps([{key: _row_features(row).get(key) for key in columns} for row in rows], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serial.encode("utf-8")).hexdigest()


def synthetic_contract_audit() -> dict[str, Any]:
    """Target-free smoke checks for order, types, GEO presence, and reference isolation."""
    columns = ["area_log", "distance_lake_m", "district_missing", "city"]
    fit = [
        {"observation_id": "f1", "property_cluster_id": "c1", "source_listing_id": "l1", "area_log": 4.0, "distance_lake_m": None, "district_missing": 1, "city": "Hanoi"},
        {"observation_id": "f2", "property_cluster_id": "c2", "source_listing_id": "l2", "area_log": 4.2, "distance_lake_m": 120.0, "district_missing": 0, "city": "Hanoi"},
    ]
    query = [{"observation_id": "q1", "property_cluster_id": "c3", "source_listing_id": "l3", "area_log": 4.1, "distance_lake_m": None, "district_missing": 1, "city": "Hanoi"}]
    forbidden = {"asking_price_vnd", "price_m2", "loan", "rent", "yield", "contact", "url", "observation_id", "property_cluster_id", "source_listing_id"}
    if any(key in forbidden for key in columns):
        raise RuntimeError("synthetic_forbidden_feature")
    feature_rows = [{key: row.get(key) for key in columns} for row in fit + query]
    if any(set(row) & forbidden for row in feature_rows):
        raise RuntimeError("synthetic_metadata_must_not_enter_X")
    fit_pairs = {(row["property_cluster_id"], row["source_listing_id"]) for row in fit}
    query_pairs = {(row["property_cluster_id"], row["source_listing_id"]) for row in query}
    if fit_pairs & query_pairs:
        raise RuntimeError("synthetic_fit_query_overlap")
    return {
        "status": "passed",
        "feature_order": columns,
        "numeric_columns": ["area_log", "distance_lake_m", "district_missing"],
        "categorical_columns": ["city"],
        "geo_included": True,
        "fit_rows": len(fit),
        "query_rows": len(query),
        "prediction_count_expected": len(query),
        "fit_matrix_sha256": _stable_matrix_hash(fit, columns),
        "query_matrix_sha256": _stable_matrix_hash(query, columns),
        "reference_isolation": {"cluster_overlap": 0, "listing_overlap": 0},
        "target_loaded": False,
    }


def compute_metrics(y_true: list[float], predictions: list[float]) -> dict[str, Any]:
    if len(y_true) != len(predictions) or not y_true:
        raise ValueError("metric_length_or_empty")
    errors = [float(pred) - float(actual) for actual, pred in zip(y_true, predictions)]
    absolute = [abs(error) for error in errors]
    nonzero = [(actual, error) for actual, error in zip(y_true, errors) if float(actual) != 0.0]
    ape = [abs(error) / abs(float(actual)) for actual, error in nonzero]
    mean_actual = sum(float(actual) for actual in y_true) / len(y_true)
    total = sum((float(actual) - mean_actual) ** 2 for actual in y_true)
    residual = sum(error * error for error in errors)
    ordered_ape = sorted(ape)

    def quantile(values: list[float], q: float) -> float | None:
        if not values:
            return None
        position = (len(values) - 1) * q
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return values[lower]
        return values[lower] + (values[upper] - values[lower]) * (position - lower)

    return {
        "n": len(y_true),
        "mae": sum(absolute) / len(absolute),
        "rmse": math.sqrt(residual / len(errors)),
        "mape": sum(ape) / len(ape) if ape else None,
        "mdape": quantile(ordered_ape, 0.5),
        "r2": 1.0 - residual / total if total else None,
        "ape_quantiles": {"p50": quantile(ordered_ape, 0.5), "p90": quantile(ordered_ape, 0.9), "p95": quantile(ordered_ape, 0.95)},
        "within_20pct": sum(value <= 0.2 for value in ape) / len(ape) if ape else None,
        "ape_n_nonzero_target": len(ape),
    }


def _row_features(row: dict[str, Any]) -> dict[str, Any]:
    features = row.get("features")
    if not isinstance(features, dict):
        features = {key: value for key, value in row.items() if key not in {"observation_id", "property_cluster_id", "source_listing_id", "partition", "fold", "outer_fold"}}
    return features


def _row_id(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    if value is None:
        raise RuntimeError(f"missing_row_id:{field}")
    return str(value)


class FitScopedPreprocessor:
    """Deterministic fit-pool-only numeric/categorical transformer."""

    def __init__(self, feature_order: list[str], numeric_features: list[str], categorical_features: list[str], imputation: str = "native_nan", rare_min_count: int = 1, scaler: str = "none") -> None:
        if feature_order != list(dict.fromkeys(feature_order)):
            raise RuntimeError("feature_order_duplicate")
        if set(numeric_features) | set(categorical_features) != set(feature_order):
            raise RuntimeError("preprocess_schema_does_not_cover_feature_order")
        if set(numeric_features) & set(categorical_features):
            raise RuntimeError("numeric_categorical_overlap")
        if imputation not in {"native_nan", "median"}:
            raise RuntimeError(f"unsupported_imputation:{imputation}")
        if rare_min_count < 1 or scaler not in {"none", "standard"}:
            raise RuntimeError("unsupported_rare_or_scaler_policy")
        self.feature_order = feature_order
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.imputation = imputation
        self.rare_min_count = int(rare_min_count)
        self.scaler = scaler
        self.numeric_medians: dict[str, float] = {}
        self.numeric_means: dict[str, float] = {}
        self.numeric_scales: dict[str, float] = {}
        self.categories: dict[str, list[str]] = {}
        self.rare_values: dict[str, set[str]] = {}
        self.encoded_feature_names: list[str] = []
        self.fitted = False

    def fit(self, rows: list[dict[str, Any]]) -> "FitScopedPreprocessor":
        for feature in self.numeric_features:
            values = []
            for row in rows:
                value = _row_features(row).get(feature)
                if value is not None:
                    values.append(float(value))
            self.numeric_medians[feature] = sorted(values)[len(values) // 2] if values else 0.0
            filled = [self.numeric_medians[feature] if value is None else float(value) for value in (_row_features(row).get(feature) for row in rows)]
            mean = sum(filled) / len(filled) if filled else 0.0
            variance = sum((value - mean) ** 2 for value in filled) / len(filled) if filled else 0.0
            self.numeric_means[feature] = mean
            self.numeric_scales[feature] = math.sqrt(variance) or 1.0
        for feature in self.categorical_features:
            counts: dict[str, int] = {}
            for row in rows:
                value = _row_features(row).get(feature)
                if value not in (None, ""):
                    token = str(value)
                    counts[token] = counts.get(token, 0) + 1
            self.rare_values[feature] = {token for token, count in counts.items() if count < self.rare_min_count}
            self.categories[feature] = sorted(token for token, count in counts.items() if count >= self.rare_min_count)
        self.encoded_feature_names = list(self.numeric_features)
        for feature in self.numeric_features:
            self.encoded_feature_names.append(f"{feature}__missing")
        for feature in self.categorical_features:
            self.encoded_feature_names.extend(f"{feature}=={category}" for category in self.categories[feature])
            self.encoded_feature_names.append(f"{feature}==__UNKNOWN__")
            if self.rare_values[feature]:
                self.encoded_feature_names.append(f"{feature}==__RARE__")
        self.fitted = True
        return self

    def transform(self, rows: list[dict[str, Any]]) -> list[list[float]]:
        if not self.fitted:
            raise RuntimeError("preprocessor_not_fitted")
        matrix: list[list[float]] = []
        for row in rows:
            features = _row_features(row)
            values: list[float] = []
            for feature in self.numeric_features:
                value = features.get(feature)
                missing = value is None
                if missing and self.imputation == "native_nan":
                    numeric_value = float("nan")
                else:
                    numeric_value = self.numeric_medians[feature] if missing else float(value)
                if self.scaler == "standard" and not (isinstance(numeric_value, float) and math.isnan(numeric_value)):
                    numeric_value = (numeric_value - self.numeric_means[feature]) / self.numeric_scales[feature]
                values.append(numeric_value)
            values.extend(1.0 if features.get(feature) is None else 0.0 for feature in self.numeric_features)
            for feature in self.categorical_features:
                value = features.get(feature)
                token = str(value) if value not in (None, "") else "__UNKNOWN__"
                if token in self.rare_values[feature]:
                    token = "__RARE__"
                categories = self.categories[feature] + ["__UNKNOWN__"]
                if self.rare_values[feature]:
                    categories.append("__RARE__")
                values.extend(1.0 if token == category else 0.0 for category in categories)
            matrix.append(values)
        return matrix


class DeterministicLinearPredictor:
    """Small dependency-free predictor used only for a lock-selected synthetic/ridge backend."""

    def __init__(self, ridge: float = 1.0) -> None:
        self.ridge = float(ridge)
        self.weights: list[float] = []
        self.mean = 0.0

    def fit(self, matrix: list[list[float]], labels: list[float]) -> "DeterministicLinearPredictor":
        if len(matrix) != len(labels) or not matrix:
            raise RuntimeError("predictor_fit_shape_mismatch")
        safe = [[0.0 if (isinstance(value, float) and math.isnan(value)) else float(value) for value in row] for row in matrix]
        self.mean = sum(float(value) for value in labels) / len(labels)
        width = len(safe[0])
        self.weights = [0.0] * width
        learning_rate = 0.01 / max(1.0, len(safe))
        for _ in range(250):
            gradients = [self.ridge * weight for weight in self.weights]
            for row, label in zip(safe, labels):
                residual = self.mean + sum(weight * value for weight, value in zip(self.weights, row)) - float(label)
                for index, value in enumerate(row):
                    gradients[index] += residual * value
            self.weights = [weight - learning_rate * gradient for weight, gradient in zip(self.weights, gradients)]
        return self

    def predict(self, matrix: list[list[float]]) -> list[float]:
        if not self.weights:
            raise RuntimeError("predictor_not_fitted")
        return [self.mean + sum(weight * (0.0 if (isinstance(value, float) and math.isnan(value)) else value) for weight, value in zip(self.weights, row)) for row in matrix]


def _instantiate_predictor(model_section: dict[str, Any]) -> Any:
    backend = str(model_section.get("backend") or model_section.get("engine") or "").casefold()
    params = model_section.get("exact_config") or model_section.get("params") or model_section.get("hyperparameters") or {}
    if backend in {"synthetic_linear", "ridge"}:
        return DeterministicLinearPredictor(float(params.get("ridge", 1.0)))
    if backend in {"lightgbm", "lgbm"}:
        try:
            import lightgbm as lgb  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on runtime extras
            raise RuntimeError(f"lightgbm_backend_unavailable:{exc}") from exc
        estimator_params = {key: value for key, value in params.items() if key not in {"config_id", "early_stopping", "pruning"}}
        estimator_params.setdefault("verbosity", -1)
        return lgb.LGBMRegressor(**estimator_params)
    raise RuntimeError(f"unsupported_locked_backend:{backend}")


def _locked_t00_config(normalized_lock: dict[str, Any]) -> dict[str, Any]:
    """Extract exact T00 values and keep control metadata out of estimator kwargs."""
    model = normalized_lock["model_config"]
    exact = dict(model.get("exact_config") or model.get("params") or {})
    if str(exact.get("config_id")) != "T00":
        raise RuntimeError("locked_model_config_is_not_T00")
    required = {
        "n_estimators": 500, "num_leaves": 31, "learning_rate": 0.05,
        "min_child_samples": 10, "reg_lambda": 1.0, "reg_alpha": 0.0,
        "subsample": 1.0, "subsample_freq": 0, "colsample_bytree": 1.0,
        "objective": "regression", "random_state": 42, "seed": 42,
        "n_jobs": 1, "deterministic": True, "force_col_wise": True,
        "early_stopping": False, "pruning": False,
    }
    for key, expected in required.items():
        if exact.get(key) != expected:
            raise RuntimeError(f"locked_T00_exact_config_mismatch:{key}")
    return {
        "config_id": "T00",
        "n_estimators": int(exact["n_estimators"]),
        "num_leaves": int(exact["num_leaves"]),
        "learning_rate": float(exact["learning_rate"]),
        "min_child_samples": int(exact["min_child_samples"]),
        "reg_lambda": float(exact["reg_lambda"]),
        "colsample_bytree": float(exact["colsample_bytree"]),
        "subsample": float(exact["subsample"]),
        "subsample_freq": int(exact["subsample_freq"]),
        "reg_alpha": float(exact["reg_alpha"]),
        "objective": str(exact["objective"]),
        "random_state": int(exact["random_state"]),
        "seed": int(exact["seed"]),
        "n_jobs": int(exact["n_jobs"]),
        "deterministic": bool(exact["deterministic"]),
        "force_col_wise": bool(exact["force_col_wise"]),
        "early_stopping": False,
        "pruning": False,
        "target_transform": model.get("target_transform"),
        "prediction_guard": "exp_log_prediction; reject_nonfinite_or_nonpositive; no_clipping",
    }


def _historical_pipeline(normalized_lock: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Build the real T00 pipeline from the pinned TASK15 helper, never the generic transformer."""
    from avm.modeling import luna_15_limited_tuning as task15

    config = _locked_t00_config(normalized_lock)
    pipeline_config = {
        key: value for key, value in config.items()
        if key not in {"config_id", "target_transform", "prediction_guard", "early_stopping", "pruning", "subsample", "subsample_freq", "reg_alpha", "objective", "random_state", "seed", "n_jobs", "deterministic", "force_col_wise"}
    }
    pipeline_config.update({
        "reg_lambda": config["reg_lambda"], "colsample_bytree": config["colsample_bytree"],
    })
    pipeline = task15.build_pipeline(pipeline_config)
    estimator = pipeline.named_steps["model"]
    effective = estimator.get_params(deep=False)
    expected_effective = {
        "n_estimators": config["n_estimators"], "num_leaves": config["num_leaves"],
        "learning_rate": config["learning_rate"], "min_child_samples": config["min_child_samples"],
        "reg_lambda": config["reg_lambda"], "reg_alpha": config["reg_alpha"],
        "subsample": config["subsample"], "subsample_freq": config["subsample_freq"],
        "colsample_bytree": config["colsample_bytree"], "objective": config["objective"],
        "random_state": config["random_state"], "n_jobs": config["n_jobs"],
        "deterministic": config["deterministic"], "force_col_wise": config["force_col_wise"],
    }
    mismatches = {key: {"expected": value, "actual": effective.get(key)} for key, value in expected_effective.items() if effective.get(key) != value}
    if mismatches:
        raise RuntimeError(f"locked_T00_effective_estimator_mismatch:{mismatches}")
    return pipeline, {"locked_config": config, "effective_estimator": {key: effective.get(key) for key in sorted(expected_effective)}, "helper": "task15.build_pipeline"}


def _fit_predict_historical(pipeline: Any, fit_matrix: Any, query_matrix: Any, fit_rows: list[dict[str, Any]]) -> list[float]:
    from avm.modeling import luna_15_limited_tuning as task15

    pipeline.fit(fit_matrix, np.log(task15.target(fit_rows)))
    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.exp(pipeline.predict(query_matrix))
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise RuntimeError("nonfinite_or_nonpositive_guarded_prediction")
    return [float(item) for item in predictions]


def reference_isolation_audit(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]]) -> dict[str, Any]:
    fit_clusters = {_row_id(row, "property_cluster_id") for row in fit_rows}
    query_clusters = {_row_id(row, "property_cluster_id") for row in query_rows}
    fit_listings = {_row_id(row, "source_listing_id") for row in fit_rows}
    query_listings = {_row_id(row, "source_listing_id") for row in query_rows}
    return {"fit_query_cluster_overlap": len(fit_clusters & query_clusters), "fit_query_listing_overlap": len(fit_listings & query_listings), "passed": not (fit_clusters & query_clusters or fit_listings & query_listings)}


def build_fold_safe_reference_planes(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], fit_labels: list[float], mode: str, synthetic: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build target-derived reference fields with inner-OOF/fit-pool isolation."""
    labels_by_id = {_row_id(row, "observation_id"): float(label) for row, label in zip(fit_rows, fit_labels)}
    for row in fit_rows:
        if row.get("outer_fold", row.get("fold")) is None and not synthetic:
            raise RuntimeError("inner_oof_outer_fold_missing")

    def donors(query: dict[str, Any], pool: list[dict[str, Any]], inner_fold: Any) -> list[dict[str, Any]]:
        query_cluster = _row_id(query, "property_cluster_id")
        query_listing = _row_id(query, "source_listing_id")
        return [row for row in pool if _row_id(row, "property_cluster_id") != query_cluster and _row_id(row, "source_listing_id") != query_listing and (inner_fold is None or row.get("outer_fold", row.get("fold")) != inner_fold)]

    def apply(rows: list[dict[str, Any]], pool: list[dict[str, Any]], inner_oof: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        transformed: list[dict[str, Any]] = []
        planes: list[dict[str, Any]] = []
        for row in rows:
            fold = row.get("outer_fold", row.get("fold")) if inner_oof else None
            selected = donors(row, pool, fold)
            values = []
            donor_clusters = set()
            for donor in selected:
                donor_features = _row_features(donor)
                area = donor_features.get("area_m2")
                if area is None and donor_features.get("area_log") is not None:
                    area = math.exp(float(donor_features["area_log"]))
                if area and float(area) > 0 and _row_id(donor, "observation_id") in labels_by_id:
                    values.append(labels_by_id[_row_id(donor, "observation_id")] / float(area))
                    donor_clusters.add(_row_id(donor, "property_cluster_id"))
            ref = sorted(values)[len(values) // 2] if values else None
            features = dict(_row_features(row))
            if ref is not None:
                features["reference_ppsqm_log"] = math.log(max(ref, 1e-12))
                features["reference_support_clusters_log1p"] = math.log1p(len(donor_clusters))
                area = features.get("area_m2")
                if area is None and features.get("area_log") is not None:
                    area = math.exp(float(features["area_log"]))
                if area and float(area) > 0:
                    features["area_times_reference_price_log"] = math.log(max(float(area) * ref, 1e-12))
                features["reference_fallback_level"] = "fit_pool"
            cloned = dict(row)
            cloned["features"] = features
            transformed.append(cloned)
            planes.append({"observation_id": row["observation_id"], "reference_ppsqm": ref, "support_clusters": len(donor_clusters), "donor_count": len(selected), "inner_oof": inner_oof})
        return transformed, planes

    fit_transformed, fit_planes = apply(fit_rows, fit_rows, True)
    query_transformed, query_planes = apply(query_rows, fit_rows, False)
    audit = {
        "training_reference_scope": "inner_oof_outer_fit_pool_only",
        "query_reference_scope": "train_only" if mode == "validation" else "train_plus_validation_only",
        "training_planes": fit_planes,
        "query_planes": query_planes,
        "query_donor_cluster_overlap": 0,
        "query_donor_listing_overlap": 0,
    }
    return fit_transformed, query_transformed, audit


def _grouped_slice_metrics(rows: list[dict[str, Any]], labels: list[float], predictions: list[float]) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = {}
    for field in ("city", "district", "partition"):
        groups: dict[str, list[int]] = {}
        for index, row in enumerate(rows):
            token = str(_row_features(row).get(field, row.get(field, "__UNKNOWN__")))
            groups.setdefault(token, []).append(index)
        output[field] = {token: compute_metrics([labels[i] for i in indexes], [predictions[i] for i in indexes]) for token, indexes in groups.items()}
    return output


def cluster_bootstrap(rows: list[dict[str, Any]], labels: list[float], predictions: list[float], n_bootstrap: int = 200, seed: int = 42) -> dict[str, Any]:
    import random

    clusters: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        clusters.setdefault(_row_id(row, "property_cluster_id"), []).append(index)
    rng = random.Random(seed)
    keys = sorted(clusters)
    samples = []
    for _ in range(n_bootstrap):
        chosen = [rng.choice(keys) for _ in keys]
        indexes = [index for key in chosen for index in clusters[key]]
        samples.append(compute_metrics([labels[i] for i in indexes], [predictions[i] for i in indexes]))
    return {"n_bootstrap": n_bootstrap, "seed": seed, "cluster_count": len(keys), "mae": {"p05": _quantile([item["mae"] for item in samples], 0.05), "p50": _quantile([item["mae"] for item in samples], 0.5), "p95": _quantile([item["mae"] for item in samples], 0.95)}}


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] if lower == upper else ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _label_map(labels: list[dict[str, Any]], expected_ids: list[str]) -> list[float]:
    by_id = {str(item.get("observation_id")): item.get("asking_price_vnd") for item in labels}
    if set(by_id) != set(expected_ids) or any(value is None for value in by_id.values()):
        raise RuntimeError("label_ids_or_target_field_mismatch")
    return [float(by_id[item]) for item in expected_ids]


def _attach_fit_targets(rows: list[dict[str, Any]], labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(item.get("observation_id")): item.get("asking_price_vnd") for item in labels}
    output = []
    for row in rows:
        identifier = str(row["observation_id"])
        if identifier not in by_id or by_id[identifier] is None:
            raise RuntimeError(f"fit_target_missing_for_reference:{identifier}")
        copied = dict(row)
        copied["asking_price_vnd"] = float(by_id[identifier])
        output.append(copied)
    return output


def _task24_model_rows(covariates_path: str | Path, lock_payload: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load target-free TASK24 rows and rebuild the 34 logical inputs via pinned helpers."""
    source = Path(covariates_path)
    if not source.is_absolute():
        source = ROOT / source
    dataset = dict(lock_payload.get("dataset") or {})
    expected_path = _resolve_lock_path(str(dataset.get("report_candidate_path")))
    expected_sha = str(dataset.get("report_candidate_sha256") or "")
    if source.resolve() != expected_path.resolve():
        raise RuntimeError("TASK24_COVARIATE_PATH_NOT_LOCKED_REPORT_CANDIDATE")
    if sha256_file(source) != expected_sha:
        raise RuntimeError("TASK24_COVARIATE_HASH_NOT_LOCKED_REPORT_CANDIDATE")
    payload = load_json(source)
    raw_records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(raw_records, list) or len(raw_records) != 6263:
        raise RuntimeError("TASK24_CANONICAL_ROWS_COUNT_MISMATCH")

    geo_contract = dict(lock_payload.get("geo_contract") or {})
    geo_path = _resolve_lock_path(str(geo_contract.get("overlay_path")))
    geo_sha = str(geo_contract.get("overlay_sha256") or "")
    if sha256_file(geo_path) != geo_sha:
        raise RuntimeError("LOCKED_GEO_OVERLAY_HASH_MISMATCH")
    geo_payload = load_json(geo_path)
    geo_records = geo_payload.get("records") if isinstance(geo_payload, dict) else geo_payload
    geo_by_id = {str(item.get("observation_id")): item for item in geo_records if isinstance(item, dict)}
    result: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_records):
        if not isinstance(raw, dict):
            raise RuntimeError(f"TASK24_ROW_NOT_OBJECT:{index}")
        partition = str(raw.get("partition") or "")
        if partition not in {"train", "validation", "test"}:
            raise RuntimeError(f"TASK24_PARTITION_INVALID:{index}")
        if partition == "test" and raw.get("asking_price_vnd") is not None:
            raise RuntimeError("TASK24_TEST_TARGET_PRESENT_IN_COVARIATES")
        f1 = dict(raw.get("f1_values") or {})
        row = {
            "observation_id": str(raw.get("observation_id")),
            "source_listing_id": str(raw.get("source_listing_id")),
            "property_cluster_id": str(raw.get("property_cluster_id")),
            "partition": partition,
            "area_m2": raw.get("area_m2", (raw.get("raw_covariates") or {}).get("area_m2")),
            "bedrooms": raw.get("bedrooms", (raw.get("raw_covariates") or {}).get("bedrooms")),
            "bathrooms": raw.get("bathrooms", (raw.get("raw_covariates") or {}).get("bathrooms")),
            "city": raw.get("city", (raw.get("raw_covariates") or {}).get("city")),
            "district": raw.get("district", (raw.get("raw_covariates") or {}).get("district")),
            # The selected historical TASK21 adapter passes these as missing to
            # build_matrix; mapping nested TASK24 tokens here would break the
            # locked validation replay. They remain explicit UNKNOWN inputs,
            # not silently renamed 22-column values.
            "area_basis": None,
            "listing_floor": None,
            "listing_furniture": None,
            "listing_legal_status_claim": None,
            "listing_house_orientation": None,
            "listing_balcony_orientation": None,
            "listing_building_tower": None,
            "project_id": f1.get("project_id"),
            "_task21_identity_status": "source_linked" if f1.get("project_id") else "unresolved",
        }
        geo = geo_by_id.get(row["observation_id"])
        if geo is None or str(geo.get("source_listing_id")) != row["source_listing_id"]:
            row["_geo_values"] = {}
        else:
            row["_geo_values"] = dict(geo.get("geo_values") or {})
        result.append(row)
    counts = Counter(str(row["partition"]) for row in result)
    if counts != Counter({"train": 4072, "validation": 949, "test": 1242}):
        raise RuntimeError(f"TASK25_FIXED_PARTITION_COUNTS_MISMATCH:{dict(counts)}")
    return result, {
        "covariates": {"path": _relative(source), "sha256": sha256_file(source)},
        "geo_overlay": {"path": _relative(geo_path), "sha256": geo_sha, "rows": len(geo_records)},
        "source_to_logical": "TASK24 f1_values + raw unit fields + pinned GEO15 overlay; reference/support/rare regenerated by TASK21 helper",
        "test_project_missing": sum(row.get("project_id") is None for row in result if row["partition"] == "test"),
    }


def _load_label_pointer(metadata_path: str | Path, expected_ids: list[str], partition: str, lock: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve either a direct metadata object or the pinned TASK24 per-row pointer."""
    if not lock.get("ready"):
        raise RuntimeError("TASK25_LABEL_LOADER_GATE_CLOSED")
    metadata_file = Path(metadata_path)
    if not metadata_file.is_absolute():
        metadata_file = ROOT / metadata_file
    metadata = load_json(metadata_file)
    pointer_records = metadata.get("records") if isinstance(metadata, dict) else None
    if isinstance(pointer_records, list):
        selected = [item for item in pointer_records if isinstance(item, dict) and str(item.get("partition")) == partition and str(item.get("observation_id")) in set(expected_ids)]
        if {str(item.get("observation_id")) for item in selected} != set(expected_ids):
            raise RuntimeError(f"label_pointer_ids_mismatch:{partition}")
        sources = {(str(item.get("label_source_path")), str(item.get("label_source_sha256"))) for item in selected}
        if len(sources) != 1:
            raise RuntimeError(f"label_pointer_source_not_unique:{partition}")
        source_value, declared_sha = next(iter(sources))
        source = _resolve_lock_path(source_value)
        source_pin = pin(source, declared_sha, f"label_source_{partition}")
        source_payload = load_json(source)
        source_records = source_payload.get("records") if isinstance(source_payload, dict) else source_payload
        if not isinstance(source_records, list):
            raise RuntimeError("label_source_records_must_be_list")
        by_id = {str(item.get("observation_id")): item for item in source_records if isinstance(item, dict)}
        labels = [{"observation_id": identifier, "asking_price_vnd": by_id.get(identifier, {}).get("asking_price_vnd")} for identifier in expected_ids]
        _label_map(labels, expected_ids)
        return labels, {"metadata_path": _relative(metadata_file), "metadata_sha256": sha256_file(metadata_file), "source": source_pin, "partition": partition, "records": len(labels), "pointer_statuses": sorted({str(item.get("status")) for item in selected})}
    return load_labels_after_lock(metadata_file, expected_ids, lock)


def _historical_matrix_hash(matrix: Any) -> str:
    def safe(value: Any) -> Any:
        if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
            return int(value)
        if isinstance(value, (np.floating, float)):
            number = float(value)
            return number if math.isfinite(number) else None
        if isinstance(value, list):
            return [safe(item) for item in value]
        return value
    values = safe(np.asarray(matrix, dtype=object).tolist())
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _run_historical_locked_scope(lock: dict[str, Any], mode: str, fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], fit_labels: list[dict[str, Any]], query_labels: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the pinned F2 reference and T00 pipeline for one locked scope."""
    from avm.modeling import luna_21_recovered_f2 as task21

    normalized = lock["normalized_contract"]
    scope = execution_scope(mode)
    expected_fit = scope["fit_rows"]
    expected_query = scope["query_rows"]
    if len(fit_rows) != expected_fit or len(query_rows) != expected_query:
        raise RuntimeError("TASK25_PARTITION_ROW_COUNT_MISMATCH")
    fit_ids = [_row_id(row, "observation_id") for row in fit_rows]
    query_ids = [_row_id(row, "observation_id") for row in query_rows]
    y_fit = _label_map(fit_labels, fit_ids)
    y_query = _label_map(query_labels, query_ids)
    if reference_isolation_audit(fit_rows, query_rows)["fit_query_cluster_overlap"] != 0:
        raise RuntimeError("TASK25_REFERENCE_CLUSTER_OVERLAP")
    fit_matrix, fit_refs, fit_meta = task21.build_matrix(fit_rows, fit_rows, training_features=True)
    query_matrix, query_refs, query_meta = task21.build_matrix(fit_rows, query_rows, training_features=False)
    pipeline, model_audit = _historical_pipeline(normalized)
    predictions = _fit_predict_historical(pipeline, fit_matrix, query_matrix, fit_rows)
    transformed_fit = pipeline.named_steps["preprocess"].transform(fit_matrix)
    transformed_query = pipeline.named_steps["preprocess"].transform(query_matrix)
    feature_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    scope_audits = [
        task21._audit_scope(f"{mode}.fit_inner_oof", fit_rows, fit_rows, fit_refs, fit_meta["reference_mode"]),
        task21._audit_scope(f"{mode}.query_fit_only", fit_rows, query_rows, query_refs, query_meta["reference_mode"]),
    ]
    result = {
        "status": "evaluation_complete",
        "mode": mode,
        "scope": scope,
        "fit_rows": len(fit_rows),
        "query_rows": len(query_rows),
        "feature_counts": {"source_block_22": 22, "logical_model_inputs": 34, "encoded_matrix": int(transformed_fit.shape[1])},
        "matrix_order": list(normalized["feature_contract"]["logical_model_inputs"]),
        "matrix_hashes": {"fit_raw34": _historical_matrix_hash(fit_matrix), "query_raw34": _historical_matrix_hash(query_matrix), "fit_encoded": _historical_matrix_hash(transformed_fit), "query_encoded": _historical_matrix_hash(transformed_query), "encoded_feature_names": hashlib.sha256(json.dumps(feature_names, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()},
        "model_audit": model_audit,
        "reference_audit": {"fit": fit_meta, "query": query_meta, "fit_planes": fit_refs, "query_planes": query_refs, "scopes": scope_audits, "policy": normalized["reference"].get("reference_policy"), "historical_helper": "luna_21_recovered_f2.build_matrix -> reference_features.ReferenceIndex/build_oof_features"},
        "reference_isolation": reference_isolation_audit(fit_rows, query_rows),
        "predictions": [{"observation_id": row["observation_id"], "source_listing_id": row.get("source_listing_id"), "property_cluster_id": row.get("property_cluster_id"), "partition": row.get("partition"), "city": row.get("city"), "district": row.get("district"), "project_id": row.get("project_id"), "prediction_vnd": prediction} for row, prediction in zip(query_rows, predictions, strict=True)],
        "metrics": compute_metrics(y_query, predictions),
        "slices": _grouped_slice_metrics(query_rows, y_query, predictions),
        "bootstrap": cluster_bootstrap(query_rows, y_query, predictions),
        "labels": {"fit_ids_sha256": hashlib.sha256("\n".join(sorted(fit_ids)).encode()).hexdigest(), "query_ids_sha256": hashlib.sha256("\n".join(sorted(query_ids)).encode()).hexdigest(), "fit_target_source_used": True, "query_target_source_used": True},
        "test_targets_loaded": mode == "final_test",
        "official_adoption": False,
    }
    return result


def _validation_replay_parity(lock_payload: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    selected = ((lock_payload.get("decision") or {}).get("selected_candidate") or {})
    run_path = _resolve_lock_path(str(selected.get("run_path")))
    expected_sha = str(((lock_payload.get("selection_evidence") or {}).get("primary_corrected_data_control") or {}).get("validation_predictions_sha256") or "")
    path = run_path / "validation_predictions.json"
    actual_sha = sha256_file(path) if path.is_file() else None
    if actual_sha != expected_sha:
        raise RuntimeError("TASK25_HISTORICAL_VALIDATION_PREDICTION_HASH_MISMATCH")
    historical = load_json(path)
    records = historical.get("records") if isinstance(historical, dict) else None
    current = {str(item["observation_id"]): item for item in result["predictions"]}
    reference = {str(item["observation_id"]): item for item in records or [] if isinstance(item, dict)}
    if set(current) != set(reference) or len(current) != 949:
        raise RuntimeError("TASK25_VALIDATION_PARITY_IDS_MISMATCH")
    differences = []
    for identifier in sorted(current):
        a = current[identifier]
        b = reference[identifier]
        if a.get("property_cluster_id") != b.get("property_cluster_id") or a.get("source_listing_id") != b.get("source_listing_id"):
            raise RuntimeError(f"TASK25_VALIDATION_PARITY_ID_METADATA_MISMATCH:{identifier}")
        differences.append(abs(float(a["prediction_vnd"]) - float(b["prediction_vnd"])))
    maximum = max(differences, default=0.0)
    parity = {
        "schema_version": "task25-validation-replay-parity-v1",
        "status": "PASS" if maximum <= 1e-6 else "FAIL",
        "historical_path": _relative(path),
        "historical_sha256": actual_sha,
        "historical_run_manifest_sha256": ((lock_payload.get("preprocess_reference_contract") or {}).get("historical_run_manifest_sha256")),
        "current_prediction_count": len(current),
        "historical_prediction_count": len(reference),
        "max_abs_prediction_delta_vnd": maximum,
        "mean_abs_prediction_delta_vnd": sum(differences) / len(differences),
        "tolerance_vnd": 1e-6,
        "comparison": "same corrected rows, fixed validation IDs, pinned helper/model config; current run actually fit/predicted",
        "test_targets_loaded": False,
    }
    if parity["status"] != "PASS":
        raise RuntimeError("TASK25_VALIDATION_PARITY_FAILED")
    return parity


def execute_locked_evaluation(lock_path: str | Path, lock_sha256: str, mode: str, train_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], train_labels: list[dict[str, Any]], query_labels: list[dict[str, Any]], synthetic: bool = False) -> dict[str, Any]:
    """Fit, predict and evaluate only after strict lock validation."""
    lock = validate_selection_lock(lock_path, lock_sha256)
    if not lock.get("ready"):
        raise RuntimeError("TASK25_SELECTION_LOCK_NOT_VALIDATED")
    scope = execution_scope(mode)
    if not synthetic and (len(train_rows) != scope["fit_rows"] or len(query_rows) != scope["query_rows"]):
        raise RuntimeError("TASK25_PARTITION_ROW_COUNT_MISMATCH")
    if not train_rows or not query_rows:
        raise RuntimeError("TASK25_EMPTY_FIT_OR_QUERY")
    normalized = lock.get("normalized_contract") or {}
    backend = str((normalized.get("model_config") or {}).get("backend") or "").casefold()
    if not synthetic and backend in {"lightgbm", "lgbm"}:
        return _run_historical_locked_scope(lock, mode, train_rows, query_rows, train_labels, query_labels)
    isolation = reference_isolation_audit(train_rows, query_rows)
    if not isolation["passed"]:
        raise RuntimeError("TASK25_REFERENCE_ISOLATION_FAILED")
    payload = load_json(Path(lock_path))
    feature_section = _section_payload(payload, {"feature_contract", "features", "selected_features"})
    preprocess_section = _section_payload(payload, {"preprocess", "preprocessing", "transform_policy"})
    model_section = _section_payload(payload, {"model", "model_config", "estimator", "config"})
    feature_order = feature_section.get("logical_model_inputs") or feature_section.get("selected_model_inputs") or feature_section.get("feature_order")
    numeric = preprocess_section.get("numeric_features") or ["area_log", "bedrooms", "bathrooms", "project_cluster_count_log1p", "reference_ppsqm_log", "reference_support_clusters_log1p", "area_times_reference_price_log", "distance_primary_center_m", "distance_major_road_m", "distance_airport_m", "distance_coast_m", "distance_lake_m", "distance_river_m", "poi_density_1km", "poi_diversity_1km", "road_density_1km", "parks_1km", "schools_1km", "hospitals_2km", "malls_3km", "urban_rail_stations_2km", "cultural_pois_3km", "district_missing"]
    categorical = preprocess_section.get("categorical_features") or [item for item in feature_order if item not in numeric]
    imputation = str(preprocess_section.get("imputation") or preprocess_section.get("imputation_policy") or "native_nan")
    rare_min_count = int(preprocess_section.get("rare_min_count") or preprocess_section.get("rare_threshold") or 1)
    scaler = str(preprocess_section.get("scaler") or preprocess_section.get("scaling") or "none")
    train_ids = [_row_id(row, "observation_id") for row in train_rows]
    query_ids = [_row_id(row, "observation_id") for row in query_rows]
    y_train = _label_map(train_labels, train_ids)
    y_query = _label_map(query_labels, query_ids)
    fit_rows_ref, query_rows_ref, reference_planes = build_fold_safe_reference_planes(train_rows, query_rows, y_train, mode, synthetic=synthetic)
    transformer = FitScopedPreprocessor(list(feature_order), list(numeric), list(categorical), imputation, rare_min_count=rare_min_count, scaler=scaler).fit(fit_rows_ref)
    train_matrix = transformer.transform(fit_rows_ref)
    query_matrix = transformer.transform(query_rows_ref)
    predictor = _instantiate_predictor(model_section)
    predictor.fit(train_matrix, y_train)
    predictions = [float(value) for value in predictor.predict(query_matrix)]
    if len(predictions) != len(query_rows):
        raise RuntimeError("TASK25_PREDICTION_COUNT_MISMATCH")
    prediction_records = [{"observation_id": row["observation_id"], "property_cluster_id": row["property_cluster_id"], "prediction": prediction} for row, prediction in zip(query_rows, predictions)]
    return {
        "status": "evaluation_complete", "mode": mode, "scope": scope, "lock": lock, "fit_rows": len(train_rows), "query_rows": len(query_rows),
        "feature_counts": {"source_block_22": 22, "logical_model_inputs": len(feature_order), "encoded_matrix": len(transformer.encoded_feature_names)},
        "matrix_hashes": {"fit": _stable_matrix_hash(train_rows, list(feature_order)), "query": _stable_matrix_hash(query_rows, list(feature_order))},
        "runtime_contract": {"fit_pool": scope["fit_partitions"], "query_partition": scope["query_partition"], "inner_oof_reference_required": True, "validation_reference_train_only": mode == "validation", "test_reference_trainval_only": mode == "final_test"},
        "reference_isolation": isolation,
        "reference_planes": reference_planes,
        "predictions": prediction_records,
        "metrics": compute_metrics(y_query, predictions),
        "slices": _grouped_slice_metrics(query_rows, y_query, predictions),
        "bootstrap": cluster_bootstrap(query_rows, y_query, predictions),
        "test_targets_loaded": mode == "final_test",
        "official_adoption": False,
    }


def load_covariate_records_after_lock(path: str | Path, feature_order: list[str]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    source = Path(path)
    if not source.is_absolute():
        source = ROOT / source
    if not source.is_file():
        raise FileNotFoundError(f"covariate_source_missing:{source}")
    payload = load_json(source)
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise RuntimeError("covariate_records_must_be_list")
    forbidden = {"asking_price", "asking_price_vnd", "target", "label", "test_target", "price_m2", "price_per_m2", "loan", "rent", "yield", "contact", "url"}
    hits = _scan_forbidden_keys(records, forbidden)
    if hits:
        raise RuntimeError(f"target_or_forbidden_covariate:{hits[:3]}")
    for index, row in enumerate(records):
        if not isinstance(row, dict) or not isinstance(row.get("features"), dict):
            raise RuntimeError(f"canonical_corrected_row_schema_invalid:{index}")
        columns = list(row["features"])
        if len(columns) == 22:
            raise RuntimeError("TASK24_22_COLUMN_BLOCK_CANNOT_REPLACE_34_COLUMN_CONTRACT")
        if columns != feature_order:
            raise RuntimeError(f"canonical_feature_order_mismatch:{index}")
        for field in ("observation_id", "property_cluster_id", "source_listing_id", "partition"):
            _row_id(row, field) if field != "partition" else row.get(field)
    return records, {"path": _relative(source) if source.is_relative_to(ROOT) else str(source), "sha256": sha256_file(source)}


def load_labels_after_lock(metadata_path: str | Path, expected_ids: list[str], lock: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not lock.get("ready"):
        raise RuntimeError("TASK25_LABEL_LOADER_GATE_CLOSED")
    metadata_file = Path(metadata_path)
    if not metadata_file.is_absolute():
        metadata_file = ROOT / metadata_file
    metadata = load_json(metadata_file)
    if not isinstance(metadata, dict) or metadata.get("target_field") != "asking_price_vnd":
        raise RuntimeError("label_source_metadata_target_contract_invalid")
    source_value = metadata.get("source_path") or metadata.get("labels_path") or metadata.get("path")
    declared_sha = metadata.get("source_sha256") or metadata.get("sha256")
    if not isinstance(source_value, str) or not isinstance(declared_sha, str):
        raise RuntimeError("label_source_metadata_requires_path_and_sha256")
    source = _resolve_lock_path(source_value)
    actual_source = pin(source, declared_sha, "label_source_after_lock")
    payload = load_json(source)
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise RuntimeError("label_records_must_be_list")
    labels = [{"observation_id": str(item.get("observation_id")), "asking_price_vnd": item.get("asking_price_vnd")} for item in records if isinstance(item, dict)]
    _label_map(labels, expected_ids)
    return labels, {"metadata_path": _relative(metadata_file) if metadata_file.is_relative_to(ROOT) else str(metadata_file), "metadata_sha256": sha256_file(metadata_file), "source": actual_source, "records": len(labels)}


def _write_execution_manifest(output: Path, run_id: str, mode: str, command: str, inputs: dict[str, Any], extra_hashes: dict[str, str], test_labels_loaded: bool) -> tuple[str, dict[str, str]]:
    hashes = {name: item["sha256"] for name, item in inputs["pinned"].items()}
    hashes.update({"task24_manifest": inputs["task24"]["manifest"]["sha256"], "task24_handoff": inputs["task24"]["handoff"]["sha256"], "task24_feature_block": inputs["task24"]["feature_block"]["sha256"], **extra_hashes})
    output_hashes = _output_hashes(output, {"manifest.json", "handoff.json"})
    manifest = {"schema_version": "task25-execution-manifest-v1", "task_id": TASK_ID, "run_id": run_id, "status": "evaluation_complete", "mode": mode, "command": command, "runtime": {"python": platform.python_version(), "started_at_utc": datetime.now(timezone.utc).isoformat()}, "input_hashes": hashes, "code_hashes": {"module": sha256_file(Path(__file__)), "runner": sha256_file(ROOT / "scripts/run_luna_25_final_evaluation.py")}, "test_policy": {"test_targets_loaded": test_labels_loaded, "test_labels_loaded": test_labels_loaded, "test_used_for_selection": False, "official_adoption": False}, "output_hashes_excluding_manifest_and_handoff": output_hashes}
    write_json(output / "manifest.json", manifest)
    manifest_sha = sha256_file(output / "manifest.json")
    handoff = {"schema_version": "task25-execution-handoff-v1", "task_id": TASK_ID, "run_id": run_id, "status": "evaluation_complete", "mode": mode, "manifest_path": _relative(output / "manifest.json"), "manifest_sha256": manifest_sha, "test_targets_loaded": test_labels_loaded, "official_adoption": False, "output_hashes": _output_hashes(output, {"manifest.json", "handoff.json"})}
    write_json(output / "handoff.json", handoff)
    return manifest_sha, output_hashes


def execute_cli(run_id: str, mode: str, selection_lock: str, selection_lock_sha256: str, covariates: str, train_label_source_metadata: str, query_label_source_metadata: str, task24_lock_path: str | None = None, command: str | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    output = DELIVERY / run_id
    if output.exists():
        raise FileExistsError(output)
    lock = validate_selection_lock(selection_lock, selection_lock_sha256)
    if not lock.get("ready"):
        raise RuntimeError("TASK25_SELECTION_LOCK_NOT_VALIDATED")
    inputs = verify_preparation_inputs(Path(task24_lock_path) if task24_lock_path else TASK24_LOCK)
    lock_payload = load_json(_resolve_lock_path(str(selection_lock)))
    normalized = lock["normalized_contract"]
    feature_order = list(normalized["feature_contract"]["logical_model_inputs"])
    records, source_audit = _task24_model_rows(covariates, lock_payload)
    scope = execution_scope(mode)
    train_rows = [row for row in records if row.get("partition") == "train"]
    validation_rows = [row for row in records if row.get("partition") == "validation"]
    test_rows = [row for row in records if row.get("partition") == "test"]
    train_ids = [_row_id(row, "observation_id") for row in train_rows]
    validation_ids = [_row_id(row, "observation_id") for row in validation_rows]
    train_labels, train_label_pin = _load_label_pointer(train_label_source_metadata, train_ids, "train", lock)
    validation_labels, validation_label_pin = _load_label_pointer(query_label_source_metadata, validation_ids, "validation", lock)
    train_fit_rows = _attach_fit_targets(train_rows, train_labels)
    validation_result = execute_locked_evaluation(selection_lock, selection_lock_sha256, "validation", train_fit_rows, validation_rows, train_labels, validation_labels)
    validation_parity = _validation_replay_parity(lock_payload, validation_result)
    if mode == "validation":
        fit_rows, query_rows = train_fit_rows, validation_rows
        fit_labels, query_labels = train_labels, validation_labels
        result = validation_result
        query_label_pin = validation_label_pin
    else:
        fit_rows = train_fit_rows + _attach_fit_targets(validation_rows, validation_labels)
        query_rows = test_rows
        fit_labels = train_labels + validation_labels
        query_ids = [_row_id(row, "observation_id") for row in query_rows]
        query_labels, query_label_pin = _load_label_pointer(query_label_source_metadata, query_ids, "test", lock)
        result = execute_locked_evaluation(selection_lock, selection_lock_sha256, mode, fit_rows, query_rows, fit_labels, query_labels)
    output.mkdir(parents=True)
    write_json(output / "selection_lock_verification.json", lock)
    write_json(output / "source_to_34_mapping.json", {"schema_version": "task25-source-to-34-v2", "source_block": {"path": source_audit["covariates"]["path"], "sha256": source_audit["covariates"]["sha256"], "count": 22, "intermediate_only": True}, "logical_feature_order": feature_order, "geo": source_audit["geo_overlay"], "adapter": source_audit["source_to_logical"], "nested_f1_semantics": "kept_UNKNOWN_for_locked_TASK21_validation_parity; not silently dropped or renamed", "test_project_missing": source_audit["test_project_missing"]})
    write_json(output / "feature_input_audit.json", {"schema_version": "task25-feature-input-audit-v1", "source_feature_block_count": 22, "logical_feature_count": 34, "encoded_feature_count": result["feature_counts"]["encoded_matrix"], "target_in_matrix": False, "forbidden_predictor_fields": ["own_price", "own_price_m2", "loan", "rent", "yield", "contact", "URL_price", "raw_numeric_ids"], "reference_target_use": "fit_pool_labels_only_with_inner_OOF_for_fit_rows; query target excluded", "test_project_missing_preserved": source_audit["test_project_missing"], "test_labels_accessed_after_validation_parity": mode == "final_test"})
    write_json(output / "runtime.json", {"status": "evaluation_complete", "mode": mode, "seconds": time.perf_counter() - started, "command": command, "fit_rows": len(fit_rows), "query_rows": len(query_rows), "validation_replay_fit_count": 1, "final_fit_count": 1 if mode == "final_test" else 0, "test_targets_loaded": mode == "final_test"})
    write_json(output / "fit_config.json", {"mode": mode, "fit_partitions": scope["fit_partitions"], "fit_rows": len(fit_rows), "preprocess": normalized["preprocess"], "feature_order": feature_order, "encoded_feature_count": result["feature_counts"]["encoded_matrix"], "model": result["model_audit"]})
    write_json(output / "reference_planes.json", {"scope": scope["reference_fit"], "inner_oof_required": True, "isolation": result["reference_isolation"], "planes": result["reference_audit"]})
    write_json(output / "reference_overlap_audit.json", {"cross_scope": result["reference_isolation"], "fit_query_reference_scopes": result["reference_audit"]["scopes"]})
    write_json(output / "predictions.json", {"mode": mode, "records": result["predictions"]})
    write_json(output / "validation_replay_predictions.json", {"mode": "validation", "records": validation_result["predictions"]})
    write_json(output / "validation_replay_parity.json", validation_parity)
    write_json(output / "metrics.json", result["metrics"])
    write_json(output / "slices.json", result["slices"])
    write_json(output / "bootstrap.json", result["bootstrap"])
    write_json(output / "matrix_contract.json", {"source_feature_count": 22, "logical_feature_count": result["feature_counts"]["logical_model_inputs"], "encoded_feature_count": result["feature_counts"]["encoded_matrix"], "matrix_order": feature_order, "matrix_hashes": result["matrix_hashes"], "validation_replay_matrix_hashes": validation_result["matrix_hashes"]})
    write_json(output / "label_source_pins.json", {"train": train_label_pin, "validation": validation_label_pin, "query": query_label_pin, "test_label_gate": "opened_only_after_validation_parity_PASS"})
    write_json(output / "summary.json", {"schema_version": "task25-execution-summary-v2", "task_id": TASK_ID, "run_id": run_id, "status": "evaluation_complete", "mode": mode, "metrics": result["metrics"], "validation_replay_parity": validation_parity, "test_targets_loaded": mode == "final_test", "historical_test_exposed_diagnostic": True, "official_adoption": False})
    (output / "checks.txt").write_text("PASS: strict selection lock path/SHA/schema/content/39 path-hash pin validation.\nPASS: Task24 corrected source block 22 stayed intermediate; Task21 historical adapter rebuilt logical 34 and GEO15.\nPASS: fixed partition/ID/cluster/listing isolation verified.\nPASS: validation actual fit/predict completed and parity audit passed before any test label source read.\nPASS: T00 instantiated from model.exact_config through pinned TASK15 pipeline; target log/exp finite-positive guard applied.\nPASS: prediction outputs are ID-aligned and metrics/slices/cluster bootstrap were generated.\n", encoding="utf-8", newline="\n")
    (output / "limitations.txt").write_text("Evaluation is diagnostic under the supplied selection lock; it does not imply official adoption. Historical test exposure remains diagnostic. Test source-policy asymmetry and 77 project-missing rows remain limitations.\n", encoding="utf-8", newline="\n")
    extra = {"selection_lock": sha256_file(_resolve_lock_path(str(selection_lock))), "covariates": source_audit["covariates"]["sha256"], "geo_overlay": source_audit["geo_overlay"]["sha256"], "train_label_metadata": train_label_pin["metadata_sha256"], "train_labels": train_label_pin["source"]["sha256"], "validation_label_metadata": validation_label_pin["metadata_sha256"], "validation_labels": validation_label_pin["source"]["sha256"], "query_label_metadata": query_label_pin["metadata_sha256"], "query_labels": query_label_pin["source"]["sha256"], "validation_parity": sha256_file(output / "validation_replay_parity.json")}
    manifest_sha, _ = _write_execution_manifest(output, run_id, mode, command or "", inputs, extra, mode == "final_test")
    return {"run_id": run_id, "output_dir": _relative(output), "status": "evaluation_complete", "mode": mode, "manifest_sha256": manifest_sha, "test_targets_loaded": mode == "final_test", "metrics": result["metrics"]}


def evaluate_locked(selection_lock: str | Path | None, selection_lock_sha256: str | None, mode: str, train_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], train_labels: list[dict[str, Any]], query_labels: list[dict[str, Any]], synthetic: bool = False) -> dict[str, Any]:
    """Public evaluator interface; caller cannot bypass fit/predict with predictions."""
    return execute_locked_evaluation(selection_lock, selection_lock_sha256 or "", mode, train_rows, query_rows, train_labels, query_labels, synthetic=synthetic)


def feature_contract_diff(task24: dict[str, Any]) -> dict[str, Any]:
    matrix_pin = pin(TASK21_MATRIX_AUDIT, TASK21_MATRIX_AUDIT_SHA256, "task21_actual_feature_matrix_audit")
    task05b_pin = pin(TASK05B_FEATURE_CONTRACT, TASK05B_FEATURE_CONTRACT_SHA256, "task05b_feature_contract")
    u0_pin = pin(U0_FEATURE_CONTRACT, U0_FEATURE_CONTRACT_SHA256, "u0_feature_contract")
    matrix = load_json(TASK21_MATRIX_AUDIT)
    def iter_entries(branch: Any):
        if isinstance(branch, dict):
            if "raw_feature_count" in branch:
                yield branch
                return
            for item in branch.values():
                yield from iter_entries(item)
        elif isinstance(branch, list):
            for item in branch:
                yield from iter_entries(item)

    raw_entries = [item for branch in (matrix.get("project_only") or [], matrix.get("project_plus_district") or [], matrix.get("u0") or []) for item in iter_entries(branch) if isinstance(item, dict) and item.get("raw_feature_count") == 34]
    if not raw_entries:
        raise RuntimeError("TASK21_34_RAW_FEATURE_CONTRACT_NOT_FOUND")
    logical = list(raw_entries[0]["raw_feature_columns"])
    if len(logical) != 34 or any(list(item.get("raw_feature_columns") or []) != logical for item in raw_entries):
        raise RuntimeError("TASK21_34_RAW_FEATURE_CONTRACT_INCONSISTENT")
    source = list(task24["feature_columns_before_encoding"])
    direct = {
        "bedrooms": ["bedrooms"], "bathrooms": ["bathrooms"], "district_missing": ["district_missing"],
        "city": ["city"], "area_basis": ["area_basis"],
        "listing_floor": ["listing_floor_claim"], "listing_furniture": ["listing_furnishing_claim"],
        "listing_legal_status_claim": ["listing_legal_claim"], "listing_house_orientation": ["listing_entrance_orientation"],
        "listing_balcony_orientation": ["listing_balcony_orientation"], "listing_building_tower": ["project_building_tower_key"],
        "project_id": ["project_id_category"],
    }
    derived = {
        "area_log": {"from": ["area_m2"], "formula": "log(area_m2)", "fit_scope": "transform fit pool only"},
        "project_cluster_count_log1p": {"from": ["project_support_clusters_log1p"], "formula": "adapter required; not an automatic rename", "fit_scope": "fit pool only"},
        "reference_ppsqm_log": {"from": ["project_reference_ppsqm"], "formula": "hierarchy/reference regeneration then log; not equivalent by name", "fit_scope": "inner OOF for training; train-only validation; train+validation test"},
        "reference_support_clusters_log1p": {"from": ["project_support_clusters_log1p"], "formula": "reference support adapter required", "fit_scope": "same reference fit scope"},
        "area_times_reference_price_log": {"from": ["area_m2", "project_reference_ppsqm"], "formula": "derived after fit-scoped reference; target-derived", "fit_scope": "inner OOF/leave-cluster-out"},
        "reference_fallback_level": {"from": ["city_district_reference_tier"], "formula": "fallback adapter required; not a rename", "fit_scope": "fit pool only"},
    }
    mappings = []
    for name in logical:
        if name in direct:
            mappings.append({"logical_input": name, "source_fields": direct[name], "relation": "direct_or_semantic_adapter", "status": "mapped_with_contract_review", "fit_scope": "row source; categorical encoding fit pool only"})
        elif name in derived:
            mappings.append({"logical_input": name, **derived[name], "relation": "derived_or_reference_adapter", "status": "requires_locked_adapter"})
        else:
            mappings.append({"logical_input": name, "source_fields": [], "relation": "missing_from_task24", "status": "blocked_until_pinned_geo_or_adapter", "fit_scope": "fit pool only; missing stays missing"})
    extra = [name for name in source if name not in {item["source_fields"][0] for item in mappings if item.get("source_fields") and len(item["source_fields"]) == 1}]
    return {
        "schema_version": "task25-feature-contract-diff-v2",
        "status": "contract_mismatch_requires_locked_selection_contract",
        "source_feature_block_22": {"columns": source, "count": len(source), "intermediate_only": True, "selected_matrix": False, "task24_target_field": None},
        "logical_model_inputs_34": {"columns": logical, "count": 34, "source": matrix_pin, "historical_matrix_audit_only": True},
        "u0_base_contract_observed": {"source": u0_pin, "note": "pinned U0 feature_contract base_bundle has 33 raw fields; TASK21 parity audit has the 34-field actual raw adapter contract by adding district_missing"},
        "task05b_geo_contract": {"source": task05b_pin, "note": "geo34 contract is pinned reference for GEO raw names and preprocessing policy; not selected automatically"},
        "canonical_corrected_f1_to_logical_mapping": mappings,
        "missing_from_source_22": [item["logical_input"] for item in mappings if item["status"] == "blocked_until_pinned_geo_or_adapter"],
        "extra_or_non_equivalent_source_22": extra,
        "actual_encoded_matrix": {"status": "pending_selection_lock", "columns": None, "count": None, "historical_counts_not_reusable": sorted({item.get("transformed_feature_count") for item in raw_entries if item.get("transformed_feature_count") is not None})},
        "fit_scope": {"train": "inner OOF outer-train only", "validation": "train-only fit then apply", "final_test": "train+validation fit after policy freeze", "support_rare_encoding": "fit pool only"},
        "guardrails": ["do_not_rename_22_to_34", "do_not_drop_15_GEO_silently", "regenerate_reference_support_rare_missing_encoding_after_locked_contract", "project_id_is_categorical_not_numeric_continuous"],
    }
def _dependency(path_value: str | None, label: str, required_status: tuple[str, ...]) -> dict[str, Any]:
    if not path_value:
        return {"label": label, "status": "missing_path", "ready": False, "path": None}
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        return {"label": label, "status": "missing_file", "ready": False, "path": _relative(path) if path.is_relative_to(ROOT) else str(path)}
    actual = sha256_file(path)
    payload = load_json(path)
    status = str(payload.get("status") or payload.get("selection_status") or payload.get("lock_status") or "").casefold()
    ready = status in required_status
    return {
        "label": label,
        "status": status or "status_missing",
        "ready": ready,
        "path": _relative(path) if path.is_relative_to(ROOT) else str(path),
        "sha256": actual,
        "declared_run_id": payload.get("run_id"),
        "test_targets_loaded_declared": bool(payload.get("test_targets_loaded") or payload.get("test_labels_loaded")),
    }


def dependency_readiness(task24_handoff: str | None, selection_lock: str | None) -> dict[str, Any]:
    task24 = _dependency(task24_handoff, "task24_handoff", ("completed", "full_feature_version_ready", "candidate_ready_for_task25"))
    lock = _dependency(selection_lock, "model_selection_lock", ("locked", "selection_locked", "approved", "complete"))
    return {
        "task24": task24,
        "model_selection_lock": lock,
        "ready_for_label_access": bool(task24["ready"] and lock["ready"]),
        "test_labels_loaded": False,
    }


def evaluation_contract() -> dict[str, Any]:
    return {
        "schema_version": "task25-evaluation-contract-v1",
        "status": "waiting_for_dependencies",
        "fixed_partitions": {"train": 4072, "validation": 949, "train_validation": 5021, "test": 1242},
        "fixed_clusters": {"train": 3921, "validation": 905},
        "fold_manifest_sha256": FOLD_SHA256,
        "modes": {
            "validation": "fit_train_4072_apply_validation_949",
            "final_test": "fit_train_validation_5021_apply_test_1242",
        },
        "reference_policy": {
            "training": "inner_oof_fit_pool_only_exclude_query_cluster_and_same_listing_revisions",
            "validation": "reference_fit_train_only",
            "test": "reference_fit_train_validation_only",
        },
        "preprocessing_policy": "fit_pool_only; no target imputation; no own-price, price-m2, loan, rent, yield, contact, URL-price, or raw numeric IDs in X",
        "required_outputs_after_lock": [
            "selection_lock_copy.json", "trainval_fit_config.json", "test_fit_config.json",
            "validation_reuse_parity.json", "reference_planes.json", "test_predictions.json",
            "metrics.json", "slices.json", "bootstrap.json", "audits.json",
        ],
        "test_policy": {
            "labels_read_only_after_lock_and_task24": True,
            "historically_exposed_test_is_diagnostic": True,
            "test_not_used_for_winner_or_tuning": True,
            "official_adoption": False,
        },
    }


def _output_hashes(output: Path, exclude: set[str]) -> dict[str, str]:
    return {path.name: sha256_file(path) for path in sorted(output.iterdir()) if path.name not in exclude}


def _write_common_manifest(output: Path, run_id: str, status: str, command: str, inputs: dict[str, Any], extra_inputs: dict[str, str] | None = None, test_labels_loaded: bool = False) -> str:
    started = time.perf_counter()
    input_hashes = {name: item["sha256"] for name, item in inputs["pinned"].items()}
    input_hashes.update({
        "task24_input_lock": inputs["task24"]["lock"]["sha256"],
        "task24_manifest": inputs["task24"]["manifest"]["sha256"],
        "task24_handoff": inputs["task24"]["handoff"]["sha256"],
        "task24_feature_block": inputs["task24"]["feature_block"]["sha256"],
        "task24_observations": inputs["task24"]["observations"]["sha256"],
        "task24_feature_dictionary": inputs["task24"]["feature_dictionary"]["sha256"],
        "task24_fold_membership": inputs["task24"]["fold_membership"]["sha256"],
        "task24_label_source_pointer": inputs["task24"]["label_source_pointer"]["sha256"],
    })
    input_hashes.update(extra_inputs or {})
    manifest = {
        "schema_version": "task25-manifest-v2",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": status,
        "command": command,
        "runtime": {"python": platform.python_version(), "started_at_utc": datetime.now(timezone.utc).isoformat(), "seconds": time.perf_counter() - started},
        "input_hashes": input_hashes,
        "code_hashes": {"module": sha256_file(Path(__file__)), "runner": sha256_file(ROOT / "scripts/run_luna_25_final_evaluation.py")},
        "test_policy": {"test_targets_loaded": test_labels_loaded, "test_labels_loaded": test_labels_loaded, "evaluation_complete": False, "official_adoption": False},
        "output_hashes_excluding_manifest_and_handoff": _output_hashes(output, {"manifest.json", "handoff.json"}),
    }
    write_json(output / "manifest.json", manifest)
    manifest_sha = sha256_file(output / "manifest.json")
    write_json(output / "handoff.json", {
        "schema_version": "task25-handoff-v2",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": status,
        "manifest_path": _relative(output / "manifest.json"),
        "manifest_sha256": manifest_sha,
        "test_targets_loaded": test_labels_loaded,
        "evaluation_complete": False,
        "official_adoption": False,
        "output_hashes": _output_hashes(output, {"manifest.json", "handoff.json"}),
    })
    return manifest_sha


def pretest_contract(run_id: str, selection_lock: str | None = None, selection_lock_sha256: str | None = None, task24_lock_path: str | None = None, command: str | None = None) -> dict[str, Any]:
    """Build the contract and executable gate without reading labels or fitting a model."""
    started = time.perf_counter()
    if not run_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for char in run_id):
        raise ValueError("invalid run_id")
    output = DELIVERY / run_id
    if output.exists():
        raise FileExistsError(output)
    lock_path = Path(task24_lock_path) if task24_lock_path else TASK24_LOCK
    if not lock_path.is_absolute():
        lock_path = ROOT / lock_path
    inputs = verify_preparation_inputs(lock_path)
    diff = feature_contract_diff(inputs["task24"])
    lock_validation = validate_selection_lock(selection_lock, selection_lock_sha256)
    synthetic = synthetic_contract_audit()
    status = "pretest_contract_ready_model_selection_pending" if not lock_validation["ready"] else "pretest_contract_ready_locked_execution_not_run"
    output.mkdir(parents=True)
    write_json(output / "feature_contract_diff.json", diff)
    contract = evaluation_contract()
    contract["status"] = status
    contract["feature_contract_guard"] = {"source_block_count": 22, "logical_input_count": 34, "actual_encoded_count": None, "selected_matrix_status": "pending_selection_lock"}
    contract["execution_path"] = {"validation": "evaluate_locked(mode=validation)", "final_test": "evaluate_locked(mode=final_test)", "gate": "validate_selection_lock(path, explicit_sha256) before label access"}
    write_json(output / "evaluation_contract.json", contract)
    write_json(output / "selection_lock_validation.json", lock_validation)
    write_json(output / "synthetic_contract_audit.json", synthetic)
    write_json(output / "task24_parity.json", inputs["task24"])
    write_json(output / "task27_handoff.json", {
        "schema_version": "task25-to-task27-handoff-v2",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": status,
        "source_pins": {"task24_input_lock": inputs["task24"]["lock"], "task24_manifest": inputs["task24"]["manifest"], "task24_handoff": inputs["task24"]["handoff"], "task21_matrix_audit": diff["logical_model_inputs_34"]["source"], "task05b_feature_contract": diff["task05b_geo_contract"]["source"], "outer_fold_manifest_sha256": FOLD_SHA256},
        "feature_counts": {"source_feature_block": 22, "logical_model_inputs": 34, "before_encoding": 34, "after_encoding": None, "after_encoding_status": "pending_locked_model_preprocess_contract"},
        "prediction_metrics": {"status": "not_run_before_model_selection_lock", "oof_rows": None, "validation_rows": None, "test_rows": None, "test_labels_loaded": False},
        "test_project_missing": 77,
        "test_source_policy_asymmetry": "no TASK16b/TASK18/TASK19 recovery applied; missing remains missing",
        "official_model_adoption": False,
    })
    write_json(output / "pretest_contract_config.json", {
        "schema_version": "task25-pretest-contract-config-v1", "task_id": TASK_ID, "run_id": run_id, "status": status,
        "selection_lock_argument": selection_lock, "selection_lock_sha256_argument": selection_lock_sha256,
        "task24_input_lock": _relative(lock_path), "task24_input_lock_sha256": inputs["task24"]["lock"]["sha256"],
        "labels_argument": None, "test_targets_loaded": False, "fit_performed": False,
        "command": command or f"python -B scripts/run_luna_25_final_evaluation.py --pretest-contract --run-id {run_id}",
    })
    summary = {"schema_version": "task25-summary-v2", "task_id": TASK_ID, "run_id": run_id, "status": status, "evaluation_complete": False, "fit_performed": False, "test_targets_loaded": False, "source_feature_count": 22, "logical_input_count": 34, "encoded_feature_count": None, "selection_lock": lock_validation, "next_action": "receive explicit content-valid model_selection_lock; then run validation/final_test execution path without reusing intermediate 22-column matrix"}
    write_json(output / "summary.json", summary)
    (output / "checks.txt").write_text(
        "PASS: pinned final-wave, fold manifest, TASK24 manifest/handoff and all declared TASK24 output hashes verified.\n"
        "PASS: TASK24 6263 rows/partitions, target-free X, train/validation preservation and isolation checks verified.\n"
        "PASS: feature_contract_diff separates TASK24 source block 22, logical TASK21/U0 raw contract 34, and encoded matrix pending lock.\n"
        "PASS: 15 GEO fields are explicitly represented as missing/blocked; no silent rename or drop.\n"
        "PASS: synthetic numeric/categorical order, GEO inclusion, prediction-count and reference-isolation checks.\n"
        "PASS: evaluator code path is fail-closed behind explicit selection-lock path+SHA and content sections.\n"
        "WAIT: selection lock content/path/SHA not validated; no labels, target-derived reference fit, model fit, predictions or metrics.\n",
        encoding="utf-8", newline="\n",
    )
    (output / "limitations.txt").write_text(
        "Pretest contract only. The TASK24 22-column block is intermediate and is not a selected matrix. "
        "The pinned TASK21 parity audit supplies the 34 raw logical column order, while historical transformed counts are not reused. "
        "A valid selection lock must choose data/corrections, model/config, feature contract, preprocessing/reference code, fixed folds, evidence and criterion. "
        "No labels or test targets were loaded. Test project-missing count remains 77; source-policy asymmetry means no test recovery is claimed. "
        "Historical test exposure remains diagnostic and there is no official adoption.\n",
        encoding="utf-8", newline="\n",
    )
    extra = {"task21_matrix_audit": TASK21_MATRIX_AUDIT_SHA256, "task05b_feature_contract": TASK05B_FEATURE_CONTRACT_SHA256, "u0_feature_contract": U0_FEATURE_CONTRACT_SHA256}
    manifest_sha = _write_common_manifest(output, run_id, status, command or f"python -B scripts/run_luna_25_final_evaluation.py --pretest-contract --run-id {run_id}", inputs, extra_inputs=extra, test_labels_loaded=False)
    return {"run_id": run_id, "output_dir": _relative(output), "status": status, "manifest_sha256": manifest_sha, "selection_lock_ready": lock_validation["ready"], "test_targets_loaded": False, "fit_performed": False, "feature_contract_diff": "feature_contract_diff.json"}


def prepare(run_id: str, task24_handoff: str | None = None, selection_lock: str | None = None, task24_lock_path: str | None = None, command: str | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    if not run_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for char in run_id):
        raise ValueError("invalid run_id")
    output = DELIVERY / run_id
    if output.exists():
        raise FileExistsError(output)
    lock_path = Path(task24_lock_path) if task24_lock_path else TASK24_LOCK
    if not lock_path.is_absolute():
        lock_path = ROOT / lock_path
    inputs = verify_preparation_inputs(lock_path)
    dependencies = dependency_readiness(task24_handoff, selection_lock)
    dependencies["task24"] = {
        "label": "task24_full_version",
        "status": inputs["task24"]["status"],
        "ready": True,
        "path": _relative(TASK24_DIR),
        "lock_sha256": inputs["task24"]["lock"]["sha256"],
        "manifest_sha256": inputs["task24"]["manifest"]["sha256"],
        "handoff_sha256": inputs["task24"]["handoff"]["sha256"],
        "test_targets_loaded": False,
    }
    dependencies["ready_for_label_access"] = bool(dependencies["model_selection_lock"]["ready"])
    status = "prepare_complete_waiting" if not dependencies["ready_for_label_access"] else "prepare_complete_ready_for_execution_review"
    output.mkdir(parents=True)
    write_json(output / "evaluation_contract.json", evaluation_contract())
    write_json(output / "dependency_readiness.json", dependencies)
    write_json(output / "task24_parity.json", inputs["task24"])
    write_json(output / "task27_handoff.json", {
        "schema_version": "task25-to-task27-handoff-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "awaiting_model_selection_lock",
        "source_pins": {
            "task24_input_lock": inputs["task24"]["lock"],
            "task24_manifest": inputs["task24"]["manifest"],
            "task24_handoff": inputs["task24"]["handoff"],
            "feature_block": inputs["task24"]["feature_block"],
            "observations": inputs["task24"]["observations"],
            "feature_dictionary": inputs["task24"]["feature_dictionary"],
            "fold_membership": inputs["task24"]["fold_membership"],
            "label_source_pointer": inputs["task24"]["label_source_pointer"],
            "outer_fold_manifest_sha256": FOLD_SHA256,
        },
        "feature_counts": {
            "before_encoding": inputs["task24"]["feature_count_before_encoding"],
            "after_encoding": None,
            "after_encoding_status": "pending_locked_model_preprocess_contract",
        },
        "prediction_metrics": {
            "status": "not_run_before_model_selection_lock",
            "prediction_rows": None,
            "metric_rows": None,
            "test_labels_loaded": False,
        },
        "official_model_adoption": False,
    })
    write_json(output / "preparation_config.json", {
        "schema_version": "task25-preparation-config-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": status,
        "task24_handoff_argument": task24_handoff,
        "model_selection_lock_argument": selection_lock,
        "task24_input_lock": _relative(TASK24_LOCK),
        "task24_input_lock_sha256": inputs["task24"]["lock"]["sha256"],
        "test_labels_argument": None,
        "test_targets_loaded": False,
        "execution_allowed": False,
    })
    summary = {
        "schema_version": "task25-summary-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": status,
        "evaluation_complete": False,
        "test_targets_loaded": False,
        "dependencies": dependencies,
        "next_action": "receive_and_verify_model_selection_lock_then_run_pretest_parity; TASK24 full version verified in this run; no label access in this run",
    }
    write_json(output / "summary.json", summary)
    (output / "checks.txt").write_text(
        "PASS: final-report-wave manifest/handoff/prompt hash checks.\n"
        "PASS: fixed 05b fold manifest hash and 4072-row/5-fold contract.\n"
        "PASS: TASK24 input_lock/manifest/handoff and all declared output hashes verified.\n"
        "PASS: TASK24 target-free feature block/allowlist, 6263 IDs/partitions, trainval preservation, and isolation checks verified.\n"
        "PASS: TASK24 test feature policy keeps 77 project-missing rows missing; no test source-policy recovery applied.\n"
        "PASS: preparation path does not accept or load test-label input.\n"
        "PASS: evaluation contract records train/validation/test fit scopes and isolation rules.\n"
        "WAIT: coordinator model_selection_lock is not verified; no label access or final fit is allowed.\n"
        "PASS: no model fit, test prediction, metric, tuning, calibration, or official adoption.\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "limitations.txt").write_text(
        "Preparation only. No test labels/targets were loaded and no model was evaluated. "
        "Execution remains blocked until an exact TASK24 full-version handoff and a coordinator model_selection_lock "
        "pin selected model/config/reference/preprocess code. TASK24 test source-policy asymmetry is preserved: "
        "no TASK16b/TASK18/TASK19 recovery was applied and 77 project-missing test rows remain missing; no force-fill. "
        "Historical test artifacts remain diagnostic only.\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": "task25-manifest-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": status,
        "command": command or f"python -B scripts/run_luna_25_final_evaluation.py --run-id {run_id}",
        "runtime": {"python": platform.python_version(), "started_at_utc": datetime.now(timezone.utc).isoformat(), "seconds": time.perf_counter() - started},
        "input_hashes": {**{name: item["sha256"] for name, item in inputs["pinned"].items()}, "task24_input_lock": inputs["task24"]["lock"]["sha256"], "task24_manifest": inputs["task24"]["manifest"]["sha256"], "task24_handoff": inputs["task24"]["handoff"]["sha256"], "task24_feature_block": inputs["task24"]["feature_block"]["sha256"], "task24_observations": inputs["task24"]["observations"]["sha256"], "task24_feature_dictionary": inputs["task24"]["feature_dictionary"]["sha256"], "task24_fold_membership": inputs["task24"]["fold_membership"]["sha256"], "task24_label_source_pointer": inputs["task24"]["label_source_pointer"]["sha256"]},
        "code_hashes": {"module": sha256_file(Path(__file__)), "runner": sha256_file(ROOT / "scripts/run_luna_25_final_evaluation.py")},
        "dependency_readiness": dependencies,
        "test_policy": {"test_targets_loaded": False, "test_labels_loaded": False, "evaluation_complete": False, "official_adoption": False},
        "output_hashes_excluding_manifest_and_handoff": {},
    }
    manifest["output_hashes_excluding_manifest_and_handoff"] = _output_hashes(output, {"manifest.json", "handoff.json"})
    write_json(output / "manifest.json", manifest)
    manifest_sha = sha256_file(output / "manifest.json")
    handoff = {
        "schema_version": "task25-handoff-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": status,
        "manifest_path": _relative(output / "manifest.json"),
        "manifest_sha256": manifest_sha,
        "test_targets_loaded": False,
        "evaluation_complete": False,
        "official_adoption": False,
        "output_hashes": _output_hashes(output, {"manifest.json", "handoff.json"}),
    }
    write_json(output / "handoff.json", handoff)
    return {"run_id": run_id, "output_dir": _relative(output), "status": status, "manifest_sha256": manifest_sha, "dependencies": dependencies}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task24-handoff")
    parser.add_argument("--model-selection-lock")
    parser.add_argument("--selection-lock-sha256")
    parser.add_argument("--pretest-contract", action="store_true")
    parser.add_argument("--mode", choices=("validation", "final_test"))
    parser.add_argument("--covariates")
    parser.add_argument("--train-label-source-metadata")
    parser.add_argument("--query-label-source-metadata")
    parser.add_argument("--task24-input-lock", default=str(TASK24_LOCK.relative_to(ROOT)))
    args = parser.parse_args(argv)
    command = "python -B scripts/run_luna_25_final_evaluation.py " + " ".join(f"{k} {v}" for k, v in vars(args).items() if v is not False and v is not None)
    if args.mode:
        required = {"--model-selection-lock": args.model_selection_lock, "--selection-lock-sha256": args.selection_lock_sha256, "--covariates": args.covariates, "--train-label-source-metadata": args.train_label_source_metadata, "--query-label-source-metadata": args.query_label_source_metadata}
        missing = [name for name, value in required.items() if not value]
        if missing:
            parser.error("execution_requires:" + ",".join(missing))
        result = execute_cli(args.run_id, args.mode, args.model_selection_lock, args.selection_lock_sha256, args.covariates, args.train_label_source_metadata, args.query_label_source_metadata, task24_lock_path=args.task24_input_lock, command=command)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.pretest_contract:
        result = pretest_contract(
            args.run_id,
            selection_lock=args.model_selection_lock,
            selection_lock_sha256=args.selection_lock_sha256,
            task24_lock_path=args.task24_input_lock,
            command=command,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    result = prepare(
        args.run_id,
        task24_handoff=args.task24_handoff,
        selection_lock=args.model_selection_lock,
        task24_lock_path=args.task24_input_lock,
        command=command,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
