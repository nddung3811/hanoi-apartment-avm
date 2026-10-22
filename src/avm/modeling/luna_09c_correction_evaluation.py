"""TASK 09c: candidate-only evaluation of feature, label, and scope patches.

This module reuses the pinned full-F2 loader and model contract, writes only a
new Luna delivery run, and never puts the test partition into the model plane.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
TASK_ID = "09c_correction_evaluation"
BASELINE_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
PATCH_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/09b_source_correction_adjudication/run_20261008T124453Z"
HANDOFF_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_reference_wave/handoff.json"
RESULTS_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_reference_wave/results_available.json"
RESEARCH_DIR = ROOT / "reports/avm/coordination_v115/mentor_brief/research_followup_20261008T124920Z"
RESEARCH_MANIFEST_PATH = RESEARCH_DIR / "manifest.json"

PINNED = {
    "handoff": "60527ca1144712eddd462cc3807218a4af8ff14e0d38f0a56dea78bde1e0bcb3",
    "results_available": "8425daf8053566229a8f5369988b5298bc66eb0c0011e0039d755c95e0345469",
    "baseline_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "baseline_fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "09b_manifest": "fe7069a22afc5097721ec638d22a5c4053ab281fa297e401a3c56ea7ed34019e",
    "09b_adjudication": "9d640c7b0536b2569c342b3f9aa4617b5cdf5f9bbc92a6dff3194da190d06c00",
    "09b_candidate_patch": "4cd39c2d518a3bcbc4a5910837928ccffdb7565d3da9b1a88ece46367d6f933f",
    "09b_evaluation_plan": "6962d76ccf88f539bfca0fa55f1ea35e03dd006a32115f903e463c340b4eda1f",
    "research_manifest": "598ac68a7752b7903c8724e65f4308205e24af0f5948d155f0c755c8a1c66288",
    "research_addendum": "3cb818d1363c605f54fd6276a0a2a0fe174da60f0af08706da482ab1c38aeb79",
}

EXPECTED_BASELINE_METRICS = {
    "validation_MAPE_pct": 10.585980416939343,
    "train_OOF_MAPE_pct": 11.804843363940046,
}
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42
F2_FEATURE_SET = "F2-GEO-location-poi"
MODEL_FAMILY = "lightgbm_log"
MODEL_CONFIG = {
    "n_estimators": 500,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 10,
    "reg_lambda": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _root_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return ROOT / path


def _require_file_hash(path: Path, expected: str, label: str) -> dict[str, Any]:
    observed = sha256_file(path)
    result = {
        "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "expected_sha256": expected,
        "observed_sha256": observed,
        "match": observed == expected,
    }
    if observed != expected:
        raise ValueError(f"Pinned hash mismatch for {label}: {observed}")
    return result


def _verify_handoff_and_research() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    checks["handoff"] = _require_file_hash(HANDOFF_PATH, PINNED["handoff"], "wave handoff")
    checks["results_available"] = _require_file_hash(
        RESULTS_PATH, PINNED["results_available"], "results_available"
    )
    handoff = read_json(HANDOFF_PATH)
    results = read_json(RESULTS_PATH)
    if handoff.get("status") != "prompts_ready_not_executed":
        raise ValueError("Unexpected reference-wave handoff status")
    source_pins = {item["path"]: item["sha256"] for item in handoff["source_pins"]}
    for label, path, expected in (
        ("baseline_manifest", BASELINE_DIR / "manifest.json", PINNED["baseline_manifest"]),
        ("09b_manifest", PATCH_DIR / "manifest.json", PINNED["09b_manifest"]),
    ):
        relative = str(path.relative_to(ROOT)).replace("\\", "/")
        if source_pins.get(relative) != expected:
            raise ValueError(f"Wave handoff does not pin the expected {label}")
        checks[label] = _require_file_hash(path, expected, label)
    for pin in handoff["source_pins"]:
        path = ROOT / pin["path"]
        checks[f"handoff_source:{pin['path']}"] = _require_file_hash(
            path, pin["sha256"], f"handoff source {pin['path']}"
        )
    checks["research_manifest"] = _require_file_hash(
        RESEARCH_MANIFEST_PATH, PINNED["research_manifest"], "research followup manifest"
    )
    research_manifest = read_json(RESEARCH_MANIFEST_PATH)
    for name, descriptor in research_manifest.get("outputs", {}).items():
        rel = descriptor.get("path", name) if isinstance(descriptor, dict) else name
        expected = descriptor.get("sha256") if isinstance(descriptor, dict) else None
        path = _root_path(rel) if str(rel).startswith(("reports/", "data/")) else RESEARCH_DIR / str(rel)
        if not expected:
            raise ValueError(f"Research output has no SHA-256: {name}")
        checks[f"research_output:{name}"] = _require_file_hash(path, expected, f"research output {name}")
    addendum_path = RESEARCH_DIR / "research_addendum.txt"
    checks["research_addendum"] = _require_file_hash(
        addendum_path, PINNED["research_addendum"], "research addendum"
    )
    addendum = addendum_path.read_text(encoding="utf-8")
    return {
        "checks": checks,
        "handoff": handoff,
        "results_available": results,
        "research_addendum": addendum,
    }


def _verify_baseline_outputs(manifest: dict[str, Any]) -> dict[str, Any]:
    selected = (
        "fold_manifest.json",
        "feature_contract.json",
        "train_oof_predictions.json",
        "validation_predictions.json",
    )
    outputs = manifest.get("outputs", {})
    checks = {}
    for name in selected:
        item = outputs.get(name)
        if not item:
            raise ValueError(f"Pinned baseline manifest lacks required output: {name}")
        path = _root_path(item["path"])
        expected = PINNED["baseline_fold_manifest"] if name == "fold_manifest.json" else item["sha256"]
        if item["sha256"] != expected:
            raise ValueError(f"Baseline manifest SHA differs from the task pin: {name}")
        checks[name] = _require_file_hash(path, expected, f"baseline {name}")
    return checks


def _verify_09b(patch_manifest: dict[str, Any]) -> dict[str, Any]:
    output_hashes = patch_manifest.get("output_sha256", {})
    checks: dict[str, Any] = {}
    expected_required = {
        "adjudication.json": PINNED["09b_adjudication"],
        "candidate_patch.json": PINNED["09b_candidate_patch"],
        "evaluation_plan.json": PINNED["09b_evaluation_plan"],
    }
    for name, expected in expected_required.items():
        if output_hashes.get(name) != expected:
            raise ValueError(f"09b manifest pin mismatch: {name}")
    for name, expected in sorted(output_hashes.items()):
        checks[f"09b_output:{name}"] = _require_file_hash(
            PATCH_DIR / name, expected, f"09b output {name}"
        )
    checks["09b_source_manifest"] = _require_file_hash(
        _root_path(patch_manifest["inputs"]["source_audit_manifest_path"])
        if patch_manifest["inputs"].get("source_audit_manifest_path")
        else ROOT / "reports/avm/coordination_v115/luna_delivery/09_train_source_error_audit/run_20261008T101800Z/manifest.json",
        patch_manifest["inputs"]["source_audit_manifest_sha256"],
        "09 source audit manifest",
    )
    source_audit_dir = ROOT / "reports/avm/coordination_v115/luna_delivery/09_train_source_error_audit/run_20261008T101800Z"
    proposed_path = source_audit_dir / "proposed_corrections.json"
    checks["09b_source_proposals"] = _require_file_hash(
        proposed_path,
        patch_manifest["inputs"]["source_audit_proposed_corrections_sha256"],
        "09 source audit proposed corrections",
    )
    checks_payload = read_json(PATCH_DIR / "checks.json")
    for item in checks_payload.get("input_hash_checks", []):
        path = _root_path(item["path"])
        checks[f"09b_input:{item['name']}"] = _require_file_hash(
            path, item["sha256"], f"09b input {item['name']}"
        )
    for item in checks_payload.get("source_snapshot_hash_checks", []):
        path = _root_path(item["path"])
        checks[f"09b_snapshot:{item['observation_id']}"] = _require_file_hash(
            path, item["sha256"], f"source snapshot {item['observation_id']}"
        )
    registry_path = source_audit_dir / "source_issue_registry.json"
    registry_expected = read_json(PATCH_DIR / "adjudication.json")[
        "historical_source_issue_registry"
    ]["sha256"]
    checks["historical_source_issue_registry"] = _require_file_hash(
        registry_path, registry_expected, "historical source issue registry"
    )
    return {"checks": checks, "checks_payload": checks_payload}


def _load_locked_modules(baseline_manifest: dict[str, Any]) -> tuple[Any, ...]:
    code = baseline_manifest.get("code_fingerprint", {})
    locked = code.get("locked_files", {})
    code_checks: dict[str, Any] = {}
    for relative, descriptor in sorted(locked.items()):
        expected = descriptor.get("expected") if isinstance(descriptor, dict) else descriptor
        if not expected:
            raise ValueError(f"Baseline code fingerprint is incomplete: {relative}")
        code_checks[relative] = _require_file_hash(ROOT / relative, expected, f"locked helper {relative}")
    for relative, expected in sorted(code.get("new_module", {}).items()):
        code_checks[relative] = _require_file_hash(ROOT / relative, expected, f"06c module {relative}")
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_luna_06c_full_f2_upgrade as base_runner
    from avm.modeling import feature_f1_adapter, reference_features, snapshot_features_v3, snapshot_protocol_v3

    if sha256_file(Path(base_runner.__file__).resolve()) != code.get("new_module", {}).get(
        "scripts/run_luna_06c_full_f2_upgrade.py"
    ):
        raise ValueError("Pinned 06c runner changed before import")
    if base_runner.code_fingerprint(read_json(base_runner.SELECTION_LOCK_PATH))["locked_code_mismatches"]:
        raise ValueError("A locked baseline helper no longer matches its selection lock")
    return base_runner, feature_f1_adapter, reference_features, snapshot_features_v3, snapshot_protocol_v3, code_checks


def _verify_inputs_and_load(run_id: str) -> dict[str, Any]:
    preflight = _verify_handoff_and_research()
    baseline_manifest_path = BASELINE_DIR / "manifest.json"
    baseline_manifest = read_json(baseline_manifest_path)
    if baseline_manifest.get("run_id") != "run_20261008T235959Z_retry5":
        raise ValueError("Unexpected pinned full-F2 run id")
    baseline_output_checks = _verify_baseline_outputs(baseline_manifest)
    patch_manifest = read_json(PATCH_DIR / "manifest.json")
    if patch_manifest.get("run_id") != "run_20261008T124453Z":
        raise ValueError("Unexpected pinned 09b run id")
    patch_checks = _verify_09b(patch_manifest)
    modules = _load_locked_modules(baseline_manifest)
    base_runner = modules[0]
    base_hash_checks = base_runner.verify_hashes()
    export_checks = base_runner.verify_input_export_map()
    if export_checks["sha256"] != "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291":
        raise ValueError("Pinned P0 input export map hash changed")
    source_lock = read_json(base_runner.SELECTION_LOCK_PATH)
    fingerprint = base_runner.code_fingerprint(source_lock)
    if fingerprint["locked_code_mismatches"]:
        raise ValueError("Locked baseline code fingerprint mismatch")

    fold_path = BASELINE_DIR / "fold_manifest.json"
    fold_manifest = read_json(fold_path)
    cohort = read_json(base_runner.CORE_COHORT_PATH)
    if sha256_file(fold_path) != PINNED["baseline_fold_manifest"]:
        raise ValueError("Pinned baseline fold manifest changed")
    rows, join_audit = base_runner.load_rows(include_test=False)
    split_audit = base_runner.check_split(rows, fold_manifest)
    if len(rows) != 5021 or split_audit["train_rows"] != 4072 or split_audit["validation_rows"] != 949:
        raise ValueError("Pinned train/validation row counts changed")
    if any(row.get("partition") == "test" for row in rows):
        raise ValueError("Test row entered the model plane")
    if any(row.get("asking_price_vnd") is None for row in rows):
        raise ValueError("Train or validation target missing after the pinned loader")
    train_ids = list(cohort["partitions"]["train"]["b_ids"])
    validation_ids = list(cohort["partitions"]["validation"]["b_ids"])
    test_ids = list(cohort["partitions"]["test"]["b_ids"])
    if len(test_ids) != 1242 or len(set(test_ids)) != 1242:
        raise ValueError("Pinned test membership count changed")
    if set(train_ids) != {str(r["observation_id"]) for r in rows if r["partition"] == "train"}:
        raise ValueError("Loaded train IDs differ from pinned B cohort")
    if set(validation_ids) != {str(r["observation_id"]) for r in rows if r["partition"] == "validation"}:
        raise ValueError("Loaded validation IDs differ from pinned B cohort")
    if set(test_ids) & (set(train_ids) | set(validation_ids)):
        raise ValueError("Pinned test IDs overlap model rows")

    baseline_oof_path = BASELINE_DIR / "train_oof_predictions.json"
    baseline_val_path = BASELINE_DIR / "validation_predictions.json"
    baseline_oof_payload = read_json(baseline_oof_path)
    baseline_val_payload = read_json(baseline_val_path)
    baseline_oof = [r for r in baseline_oof_payload["records"] if r.get("variant") == "U0"]
    baseline_validation = [r for r in baseline_val_payload["records"] if r.get("variant") == "U0"]
    if len(baseline_oof) != 4072 or len(baseline_validation) != 949:
        raise ValueError("Pinned U0 prediction row counts changed")
    if {str(r["observation_id"]) for r in baseline_oof} != set(train_ids):
        raise ValueError("Pinned U0 OOF IDs differ from train IDs")
    if {str(r["observation_id"]) for r in baseline_validation} != set(validation_ids):
        raise ValueError("Pinned U0 validation IDs differ from validation IDs")
    by_id = base_runner.rows_by_id(rows)
    for record in baseline_oof + baseline_validation:
        row = by_id[str(record["observation_id"])]
        if int(record["asking_price_vnd"]) != int(row["asking_price_vnd"]):
            raise ValueError(f"Pinned U0 target differs from train/validation row {record['observation_id']}")

    patch_payload = read_json(PATCH_DIR / "candidate_patch.json")
    adjudication = read_json(PATCH_DIR / "adjudication.json")
    evaluation_plan = read_json(PATCH_DIR / "evaluation_plan.json")
    unicode_checks = read_json(PATCH_DIR / "unicode_checks.json")
    unresolved = read_json(PATCH_DIR / "unresolved_queue.json")
    source_issue_registry = read_json(
        ROOT / "reports/avm/coordination_v115/luna_delivery/09_train_source_error_audit/run_20261008T101800Z/source_issue_registry.json"
    )
    if patch_payload.get("status") != "proposed_not_applied" or patch_payload.get("join_key") != "observation_id":
        raise ValueError("Unexpected 09b candidate patch contract")
    proposals = patch_payload.get("records", [])
    if len(proposals) != 17 or len({r["observation_id"] for r in proposals}) != 17:
        raise ValueError("09b patch proposal count or IDs changed")
    if any(r.get("partition") != "train" for r in proposals):
        raise ValueError("09b proposal outside train partition")
    classes = Counter(r["patch_classification"] for r in proposals)
    if classes != Counter({"feature_only": 11, "target_label": 2, "asset_scope": 4}):
        raise ValueError(f"09b patch class counts differ: {dict(classes)}")
    if adjudication.get("adjudicator_type") != "agent/rule evidence review; not a human gold standard":
        raise ValueError("09b adjudicator provenance changed")
    if adjudication["counts"].get("accept_for_candidate_review") != 17:
        raise ValueError("09b proposals are not all candidate-review proposals")
    if evaluation_plan.get("reference_baseline", {}).get("manifest_sha256") != PINNED["baseline_manifest"]:
        raise ValueError("09b evaluation plan points at a different full-F2 baseline")
    if evaluation_plan.get("reference_baseline", {}).get("fold_manifest_sha256") != PINNED["baseline_fold_manifest"]:
        raise ValueError("09b evaluation plan points at different folds")
    if "46317375:confirmed_unit" not in {r.get("observation_id") for r in unresolved.get("items", [])}:
        raise ValueError("Unresolved target 46317375 was not retained")
    if unicode_checks.get("status") != "passed" or unicode_checks.get("summary", {}).get("utf8_round_trip_failures") != 0:
        raise ValueError("09b Unicode evidence check is not clean")
    if source_issue_registry.get("schema_version") is None:
        raise ValueError("Historical source issue registry schema is missing")

    patch_ids = {str(item["observation_id"]) for item in patch_payload["records"]}
    requested_raw_fields = {
        str(change["field_path"]).split(".")[0]
        for proposal in patch_payload["records"]
        for change in proposal.get("changes", [])
        if change["field_path"] != "asking_price_vnd"
    }
    candidate_payload = read_json(base_runner.CANDIDATE_DATASET_PATH)
    candidate_by_id: dict[str, dict[str, Any]] = {}
    for item in candidate_payload.get("records", []):
        oid = str(item.get("observation_id"))
        if oid in patch_ids:
            candidate_by_id[oid] = {
                key: copy.deepcopy(value)
                for key, value in item.items()
                if key in {"observation_id", "source_listing_id", "property_cluster_id"} | requested_raw_fields
            }
    del candidate_payload
    if set(candidate_by_id) != patch_ids:
        raise ValueError("Pinned candidate is missing one or more patch IDs")
    trainval_by_id = by_id
    for proposal in proposals:
        oid = str(proposal["observation_id"])
        if oid not in candidate_by_id or oid not in trainval_by_id:
            raise ValueError(f"Patch ID not found in candidate and train/validation: {oid}")
        if str(candidate_by_id[oid].get("property_cluster_id")) != str(proposal["property_cluster_id"]):
            raise ValueError(f"Patch property_cluster_id mismatch: {oid}")
        if trainval_by_id[oid].get("partition") != "train":
            raise ValueError(f"Patch model row is not train: {oid}")

    # A source listing must remain inside one property cluster so both the
    # pinned outer grouping and the protocol's inner cluster folds isolate all
    # listing revisions together.
    listing_clusters: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        listing = str(row.get("source_listing_id") or "")
        if listing:
            listing_clusters[listing].add(str(row["property_cluster_id"]))
    cross_cluster_listings = {k: sorted(v) for k, v in listing_clusters.items() if len(v) > 1}
    if cross_cluster_listings:
        raise ValueError("A source listing spans property clusters; pinned folds cannot isolate all listing revisions")
    for fold in fold_manifest["folds"]:
        fit_set = set(map(str, fold["fit_ids"]))
        oof_set = set(map(str, fold["oof_ids"]))
        fit_rows = [by_id[x] for x in fold["fit_ids"]]
        oof_rows = [by_id[x] for x in fold["oof_ids"]]
        if fit_set & oof_set:
            raise ValueError(f"Outer fold ID overlap: {fold['fold']}")
        if {str(r["property_cluster_id"]) for r in fit_rows} & {str(r["property_cluster_id"]) for r in oof_rows}:
            raise ValueError(f"Outer fold property-cluster overlap: {fold['fold']}")
        if {str(r.get("source_listing_id")) for r in fit_rows} & {str(r.get("source_listing_id")) for r in oof_rows}:
            raise ValueError(f"Outer fold source-listing overlap: {fold['fold']}")

    input_hashes = {
        "wave_handoff": preflight["checks"]["handoff"],
        "results_available": preflight["checks"]["results_available"],
        "baseline_manifest": _require_file_hash(baseline_manifest_path, PINNED["baseline_manifest"], "baseline manifest"),
        "baseline_outputs": baseline_output_checks,
        "09b_manifest": _require_file_hash(PATCH_DIR / "manifest.json", PINNED["09b_manifest"], "09b manifest"),
        "09b_outputs_and_evidence": patch_checks["checks"],
        "06c_inputs": base_hash_checks,
        "p0_export_map": export_checks,
        "core_cohort": _require_file_hash(base_runner.CORE_COHORT_PATH, base_runner.EXPECTED_HASHES["cohort"], "core cohort"),
        "baseline_fold_manifest": _require_file_hash(fold_path, PINNED["baseline_fold_manifest"], "fold manifest"),
        "research_followup": preflight["checks"],
    }
    _ = run_id
    return {
        "handoff": preflight["handoff"],
        "results_available": preflight["results_available"],
        "research_addendum": preflight["research_addendum"],
        "baseline_manifest": baseline_manifest,
        "fold_manifest": fold_manifest,
        "cohort": cohort,
        "rows": rows,
        "by_id": by_id,
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "test_ids": test_ids,
        "baseline_oof": baseline_oof,
        "baseline_validation": baseline_validation,
        "patch_manifest": patch_manifest,
        "patch_payload": patch_payload,
        "adjudication": adjudication,
        "evaluation_plan": evaluation_plan,
        "unicode_checks": unicode_checks,
        "unresolved": unresolved,
        "source_issue_registry": source_issue_registry,
        "candidate_by_id": candidate_by_id,
        "input_hashes": input_hashes,
        "join_audit": join_audit,
        "split_audit": split_audit,
        "modules": modules,
    }


def _get_path(obj: dict[str, Any], dotted: str) -> Any:
    current: Any = obj
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _same_value(left: Any, right: Any, *, field: str = "") -> bool:
    if left is None or right is None:
        return left is None and right is None
    if field == "listing_floor":
        return str(left).strip().casefold() == str(right).strip().casefold()
    if isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, (int, float)) and not isinstance(right, bool):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-9)
    return left == right


def _model_value(row: dict[str, Any], field: str, snapshot_features_v3: Any) -> Any:
    if field in {"bedrooms", "bathrooms"}:
        return row.get(field)
    if field == "listing_floor":
        return snapshot_features_v3._adapted_value(row, "listing_floor")
    if field == "project_name_raw":
        return None
    return None


def _patch_changes(inputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    base_rows = inputs["rows"]
    by_id = inputs["by_id"]
    candidate_by_id = inputs["candidate_by_id"]
    patch_records = inputs["patch_payload"]["records"]
    base_runner, feature_f1_adapter, _ref, snapshot_features_v3, _protocol, _ = inputs["modules"]
    feature_rows = {oid: copy.deepcopy(row) for oid, row in by_id.items()}
    label_rows = {oid: copy.deepcopy(row) for oid, row in by_id.items()}
    candidate_copy: dict[str, dict[str, Any]] = {}
    audit_records: list[dict[str, Any]] = []
    feature_status = Counter()
    label_status = Counter()
    scope_status = Counter()
    evidence_cache: dict[str, str] = {}
    for proposal in patch_records:
        oid = str(proposal["observation_id"])
        source = proposal.get("source_evidence") or {}
        evidence_path = _root_path(source["path"])
        expected_evidence = str(source["sha256"])
        observed_evidence = evidence_cache.setdefault(str(evidence_path), sha256_file(evidence_path))
        evidence_match = observed_evidence == expected_evidence
        raw = candidate_by_id[oid]
        model_row = by_id[oid]
        raw_copy = {
            "observation_id": oid,
            "source_listing_id": raw.get("source_listing_id"),
            "property_cluster_id": raw.get("property_cluster_id"),
            "partition": "train",
            "fields": {},
        }
        proposal_audit = {
            "observation_id": oid,
            "property_cluster_id": proposal["property_cluster_id"],
            "partition": proposal["partition"],
            "patch_classification": proposal["patch_classification"],
            "historical_decision": proposal["decision"],
            "approval_status": "proposed",
            "adjudicator_type": inputs["adjudication"]["adjudicator_type"],
            "source_evidence": {
                "path": source.get("path"),
                "sha256_expected": expected_evidence,
                "sha256_observed": observed_evidence,
                "hash_match": evidence_match,
                "evidence_excerpt_redacted": (
                    next((c.get("source") for c in inputs["adjudication"]["cases"] if c["observation_id"] == oid), {})
                ),
            },
            "changes": [],
        }
        row_patch_failed = False
        for change in proposal.get("changes", []):
            field = str(change["field_path"])
            before = change.get("before")
            after = change.get("after")
            raw_before = _get_path(raw, field)
            if field == "model_eligibility.apartment_avm":
                raw_before = _get_path(raw, field)
            target_before = int(model_row["asking_price_vnd"]) if field == "asking_price_vnd" else None
            if field == "asking_price_vnd":
                # Candidate source data is target-scrubbed in this module;
                # the train-only core modeling row is the label before-value.
                raw_before = target_before
            source_before_match = _same_value(raw_before, before, field=field)
            model_before = (
                target_before
                if field == "asking_price_vnd"
                else _model_value(model_row, field, snapshot_features_v3)
            )
            if field in {"bedrooms", "bathrooms"}:
                source_before_match = source_before_match and _same_value(model_before, before, field=field)
            elif field == "listing_floor" and before is not None and model_before is not None:
                source_before_match = source_before_match and _same_value(model_before, before, field=field)
            elif field == "asking_price_vnd":
                source_before_match = source_before_match and _same_value(target_before, before, field=field)
            preconditions = evidence_match and source_before_match and proposal.get("decision") == "accept_for_candidate_review"
            status = "abstain_precondition_mismatch" if not preconditions else "candidate_copy_applied"
            lane_effect = "not_applicable"
            model_after = model_before
            reason = None
            if preconditions:
                _set_nested(raw_copy["fields"], field, after)
                if proposal["patch_classification"] == "feature_only":
                    model_after, lane_effect, reason = _apply_feature_change(
                        feature_rows[oid], field, after, source, feature_f1_adapter, snapshot_features_v3
                    )
                    if lane_effect == "u0_feature_changed":
                        feature_status["applied_to_u0"] += 1
                    else:
                        feature_status["noop_in_u0"] += 1
                elif proposal["patch_classification"] == "target_label":
                    label_rows[oid]["asking_price_vnd"] = after
                    lane_effect = "label_only"
                    label_status["applied"] += 1
                elif proposal["patch_classification"] == "asset_scope":
                    lane_effect = "eligibility_sidecar_only"
                    scope_status["applied"] += 1
                else:
                    status = "abstain_unknown_patch_class"
                    row_patch_failed = True
            else:
                row_patch_failed = True
                feature_status["abstain"] += proposal["patch_classification"] == "feature_only"
                label_status["abstain"] += proposal["patch_classification"] == "target_label"
                scope_status["abstain"] += proposal["patch_classification"] == "asset_scope"
                reason = "before value, evidence hash, or historical candidate-review status did not match"
            proposal_audit["changes"].append(
                {
                    "field_path": field,
                    "before": _jsonable(before),
                    "candidate_after": _jsonable(after) if status == "candidate_copy_applied" else _jsonable(before),
                    "raw_candidate_before": _jsonable(raw_before),
                    "model_input_before": _jsonable(model_before),
                    "model_input_after": _jsonable(model_after),
                    "application_status": status,
                    "u0_effect": lane_effect,
                    "confidence": change.get("confidence"),
                    "missing_reason": change.get("missing_reason"),
                    "formula": change.get("formula"),
                    "currency": change.get("currency"),
                    "target_unit": change.get("target_unit"),
                    "evidence_hash_match": evidence_match,
                    "prediction_used_for_adjudication": False,
                    "reason": reason,
                }
            )
        if proposal["patch_classification"] == "feature_only":
            feature_rows[oid]["_candidate_source_patch"] = {
                "status": "proposed",
                "source_snapshot_sha256": expected_evidence,
                "fields": [c["field_path"] for c in proposal["changes"]],
            }
        if proposal["patch_classification"] == "target_label":
            label_rows[oid]["_candidate_label_patch"] = {
                "status": "proposed",
                "source_snapshot_sha256": expected_evidence,
            }
        if row_patch_failed:
            proposal_audit["lane_status"] = "partial_or_abstained"
        else:
            proposal_audit["lane_status"] = "candidate_copy_ready"
        raw_copy["status"] = "proposed_candidate_copy"
        candidate_copy[oid] = raw_copy
        audit_records.append(proposal_audit)

    # Preserve the source contract's exact Unicode phrase and do not alter the
    # project identity key. The string remains outside the U0 feature allowlist.
    unicode_record = next(
        r for r in patch_records if r["observation_id"] == "46300093:confirmed_unit"
    )
    unicode_change = next(c for c in unicode_record["changes"] if c["field_path"] == "project_name_raw")
    if unicode_change.get("after") != unicode_change.get("after").encode("utf-8").decode("utf-8"):
        raise ValueError("Restored project name fails strict UTF-8 round trip")
    project_row = feature_rows["46300093:confirmed_unit"]
    if project_row.get("project_id") != by_id["46300093:confirmed_unit"].get("project_id"):
        raise ValueError("project_id changed while applying project_name_raw proposal")

    return (
        {"rows": feature_rows, "counts": dict(feature_status)},
        {"rows": label_rows, "counts": dict(label_status)},
        {
            "records": audit_records,
            "candidate_copy_records": [candidate_copy[k] for k in sorted(candidate_copy)],
            "scope_counts": dict(scope_status),
        },
    )


def _set_nested(target: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    current = target
    for part in parts[:-1]:
        next_value = current.get(part)
        if not isinstance(next_value, dict):
            next_value = {}
            current[part] = next_value
        current = next_value
    current[parts[-1]] = copy.deepcopy(value)


def _apply_feature_change(
    row: dict[str, Any], field: str, after: Any, source: dict[str, Any],
    feature_f1_adapter: Any, snapshot_features_v3: Any,
) -> tuple[Any, str, str | None]:
    before = _model_value(row, field, snapshot_features_v3)
    if field in {"bedrooms", "bathrooms"}:
        row[field] = after
    elif field == "listing_floor":
        values = row.setdefault("f1_values", {})
        provenance = row.setdefault("f1_provenance", {})
        adaptation = row.setdefault("f1_adaptation", {})
        feature_name = "listing_floor_claim"
        value_feature = provenance.setdefault(feature_name, {})
        adapted_feature = adaptation.setdefault(feature_name, {})
        evidence = value_feature.get("evidence") or {}
        if evidence.get("snapshot_sha256") != source.get("sha256"):
            return before, "abstain_evidence_lineage_mismatch", "F1 snapshot evidence differs from 09b evidence"
        if after is None:
            # The original accepted floor claim is nulled in this candidate copy;
            # the source issue reason stays in the patch overlay, without adding
            # a new semantic status to the locked adapter contract. Use the
            # adapter's existing unresolved-floor status so the candidate copy
            # still satisfies its provenance/value invariants.
            null_status = "unresolved_unsupported_floor_claim"
            values[feature_name] = None
            value_feature["value"] = None
            value_feature["resolution_status"] = null_status
            value_feature["confidence"] = "none"
            adapted_feature["resolution_status"] = null_status
            adapted_feature["confidence"] = "none"
            adapted_feature["treatment"] = "source_missing_or_unresolved"
        elif isinstance(after, str) and after.isdigit():
            accepted_status = "source_listing_floor_number"
            confidence, treatment = feature_f1_adapter.ACCEPTED[feature_name][accepted_status]
            values[feature_name] = after
            value_feature["value"] = after
            value_feature["resolution_status"] = accepted_status
            value_feature["confidence"] = confidence
            adapted_feature["resolution_status"] = accepted_status
            adapted_feature["confidence"] = confidence
            adapted_feature["treatment"] = treatment
        else:
            # Qualitative floor wording remains policy-filtered by the pinned
            # F1 contract (03c HOLD); the raw candidate copy can change while X
            # remains untouched.
            return before, "noop_in_u0", "The pinned F1 adapter filters qualitative floor bands"
    elif field == "project_name_raw":
        return before, "noop_in_u0", "Raw project name is not an allowlisted U0 field; project_id is preserved"
    else:
        return before, "abstain_unknown_feature_field", "Field is outside the registered U0 feature inputs"
    after_model = _model_value(row, field, snapshot_features_v3)
    if _same_value(before, after_model, field=field):
        return after_model, "noop_in_u0", "Candidate value maps to the same U0 input"
    return after_model, "u0_feature_changed", None


def _verify_patch_ready(audit: dict[str, Any]) -> None:
    for record in audit["records"]:
        for change in record["changes"]:
            if change["application_status"] != "candidate_copy_applied":
                raise ValueError(
                    f"Patch precondition failed; keep abstain and do not benchmark: {record['observation_id']} {change['field_path']}"
                )
            if str(change["u0_effect"]).startswith("abstain"):
                raise ValueError(
                    f"Patch derivation failed; keep abstain and do not benchmark: {record['observation_id']} {change['field_path']}"
                )


def _id_sha(ids: Iterable[str]) -> str:
    return canonical_sha256(sorted(map(str, ids)))


def _rows_in_order(ids: Iterable[str], by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [by_id[str(oid)] for oid in ids]


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _feature_contract(snapshot_features_v3: Any) -> dict[str, Any]:
    numeric, categorical = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    matrix_order = list(numeric) + ["district_missing"] + list(categorical)
    return {
        "schema_version": "luna-09c-u0-feature-contract-v1",
        "feature_set": F2_FEATURE_SET,
        "raw_feature_count": len(numeric) + len(categorical),
        "numeric_raw_columns": list(numeric),
        "categorical_raw_columns": list(categorical),
        "raw_feature_order": list(numeric) + list(categorical),
        "raw_feature_dtype": {name: ("float64" if name in numeric else "string_or_UNKNOWN") for name in list(numeric) + list(categorical)},
        "matrix_column_order_before_preprocessing": matrix_order,
        "matrix_dtype_before_preprocessing": {name: ("float64" if name in numeric or name == "district_missing" else "object_category") for name in matrix_order},
        "matrix_columns_before_preprocessing": len(matrix_order),
        "preprocessing": {
            "numeric": "median imputer fitted per outer fold; preserve empty columns; StandardScaler fitted per outer fold",
            "numeric_missing": "MissingIndicator(features=all) fitted per outer fold",
            "district_missing": "explicit passthrough flag from the locked F2 feature state",
            "categorical": "constant UNKNOWN imputer and OneHotEncoder(handle_unknown=ignore), fit per outer fold",
        },
        "model": {"family": MODEL_FAMILY, "target_transform": "natural_log(asking_price_vnd)", "inverse_transform": "exp to VND", "config": MODEL_CONFIG, "seed": 42},
        "reference": {
            "hierarchy": ["project", "city_district", "city", "global"],
            "smoothing_strength": 0,
            "train_features": "inner OOF with property_cluster_id held out; listing revisions checked to stay in the same property cluster",
            "validation_features": "outer train fit pool only",
            "representative": "locked reference_features representative cluster rule",
        },
        "forbidden_in_X": ["asking_price_vnd", "price_per_m2", "loan", "rent", "yield", "contact", "URL-price", "observation_id", "source_listing_id", "property_cluster_id", "project_name_raw"],
        "feature_contract_source": str((BASELINE_DIR / "feature_contract.json").relative_to(ROOT)),
    }


def _build_feature_view(
    lane_rows: dict[str, dict[str, Any]], train_ids: list[str], validation_ids: list[str],
    snapshot_features_v3: Any, reference_features: Any,
) -> dict[str, Any]:
    train_rows = _rows_in_order(train_ids, lane_rows)
    val_rows = _rows_in_order(validation_ids, lane_rows)
    state = snapshot_features_v3.SnapshotFeatureStateV3.fit(
        train_rows, F2_FEATURE_SET, smoothing_strength=0.0, seed=42
    )
    train_matrix = state.matrix(train_rows, training_features=True)
    val_matrix = state.matrix(val_rows, training_features=False)
    contract = _feature_contract(snapshot_features_v3)
    columns = contract["matrix_column_order_before_preprocessing"]
    if train_matrix.shape != (len(train_rows), len(columns)) or val_matrix.shape != (len(val_rows), len(columns)):
        raise ValueError("Fitted candidate feature matrix dimensions differ from U0 contract")

    inner_refs = reference_features.build_oof_features(
        snapshot_features_v3.reference_rows_for_model(train_rows),
        n_splits=5,
        seed=42,
        smoothing_strength=0.0,
    )
    inner_ref_by_id = {str(item["observation_id"]): item for item in inner_refs}
    inner_fold_by_cluster = reference_features._fold_by_cluster(
        {str(row["property_cluster_id"]) for row in train_rows}, n_splits=5, seed=42
    )
    inner_cluster_list = {
        cluster: fold for cluster, fold in inner_fold_by_cluster.items()
    }
    val_refs = reference_features.ReferenceIndex(
        snapshot_features_v3.reference_rows_for_model(train_rows), smoothing_strength=0.0
    ).transform(snapshot_features_v3.reference_rows_for_model(val_rows))
    val_ref_by_id = {str(item["observation_id"]): item for item in val_refs}

    records = []
    for group_rows, matrix, partition in (
        (train_rows, train_matrix, "train"),
        (val_rows, val_matrix, "validation"),
    ):
        for idx, row in enumerate(group_rows):
            oid = str(row["observation_id"])
            if partition == "train":
                ref = inner_ref_by_id[oid]
                inner_fold = int(ref["oof_fold"])
                query_cluster = str(row["property_cluster_id"])
                pool_rows = [
                    r for r in train_rows
                    if inner_cluster_list[str(r["property_cluster_id"])] != inner_fold
                ]
                role = "inner_oof_fit_pool"
                query_listing_overlap = any(
                    str(p.get("source_listing_id")) == str(row.get("source_listing_id"))
                    for p in pool_rows
                )
                reference = ref
            else:
                inner_fold = None
                query_cluster = str(row["property_cluster_id"])
                pool_rows = train_rows
                role = "outer_train_fit_pool"
                query_listing_overlap = any(
                    str(p.get("source_listing_id")) == str(row.get("source_listing_id"))
                    for p in pool_rows
                )
                reference = val_ref_by_id[oid]
            if query_listing_overlap:
                raise ValueError(f"Reference pool contains same source listing as query {oid}")
            values = {name: _json_scalar(matrix[idx, j]) for j, name in enumerate(columns)}
            missing_status = {}
            for name, value in values.items():
                if value is not None:
                    continue
                if name.startswith("reference_") or name == "area_times_reference_price_log":
                    missing_status[name] = "no_reference_support_in_fit_pool"
                elif name in snapshot_features_v3.geo_features_v3.ALL_FIELDS:
                    coordinate = row.get("_geo_coordinate") or {}
                    missing_status[name] = str(
                        coordinate.get("coordinate_resolution_status") or "geo_field_missing"
                    )
                else:
                    missing_status[name] = "source_or_fit_scope_missing"
            records.append(
                {
                    "observation_id": oid,
                    "property_cluster_id": row["property_cluster_id"],
                    "source_listing_id": row.get("source_listing_id"),
                    "partition": partition,
                    "feature_values": values,
                    "feature_missing_status_by_field": missing_status,
                    "target_included": False,
                    "reference_provenance": {
                        "pool_role": role,
                        "fit_row_count": len(pool_rows),
                        "fit_ids_sha256": _id_sha(r["observation_id"] for r in pool_rows),
                        "inner_oof_fold": inner_fold,
                        "query_property_cluster_id": query_cluster,
                        "query_cluster_in_fit_pool": any(
                            str(r["property_cluster_id"]) == query_cluster for r in pool_rows
                        ),
                        "query_source_listing_in_fit_pool": query_listing_overlap,
                        "fallback_level": reference.get("fallback_level"),
                        "support_cluster_count": int(reference.get("support_cluster_count", 0)),
                        "smoothing_strength": 0,
                    },
                }
            )
    return {
        "schema_version": "luna-09c-candidate-feature-view-v1",
        "lane": "F_feature_only",
        "target_included": False,
        "join_key": "observation_id",
        "one_to_one": True,
        "audit_only_not_used_for_outer_predictions": True,
        "feature_contract": contract,
        "fit_scope": {"train_rows": len(train_rows), "validation_rows": len(val_rows), "train_ids_sha256": _id_sha(train_ids), "validation_ids_sha256": _id_sha(validation_ids)},
        "records": records,
    }


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    threshold = quantile * float(np.sum(sorted_weights))
    index = min(int(np.searchsorted(cumulative, threshold, side="left")), len(sorted_values) - 1)
    return float(sorted_values[index])


def _metric_dict(rows: list[dict[str, Any]], predictions: np.ndarray, truths: np.ndarray) -> dict[str, Any]:
    estimated = np.asarray(predictions, dtype=float)
    target = np.asarray(truths, dtype=float)
    if len(rows) != len(estimated) or len(rows) != len(target):
        raise ValueError("Metric arrays are not aligned")
    if not np.isfinite(target).all() or (target <= 0).any() or not np.isfinite(estimated).all():
        raise ValueError("Metrics require finite predictions and positive targets")
    absolute = np.abs(estimated - target)
    ape = absolute / target * 100.0
    clusters: dict[str, int] = Counter(str(row["property_cluster_id"]) for row in rows)
    weights = np.asarray([1.0 / clusters[str(row["property_cluster_id"])] for row in rows], dtype=float)
    weights /= np.mean(weights)

    def one_set(w: np.ndarray, *, row_weighted: bool) -> dict[str, Any]:
        total_w = float(np.sum(w))
        mean_target = float(np.average(target, weights=w))
        total_var = float(np.sum(w * np.square(target - mean_target)))
        residual = float(np.sum(w * np.square(estimated - target)))
        quantile = (
            (lambda values, q: float(np.quantile(values, q)))
            if row_weighted
            else (lambda values, q: _weighted_quantile(values, w, q))
        )
        return {
            "N": int(len(rows)),
            "clusters": int(len(clusters)),
            "MAPE_pct": float(np.average(ape, weights=w)),
            "MdAPE_pct": float(np.median(ape)) if row_weighted else quantile(ape, 0.5),
            "MAE_vnd": float(np.average(absolute, weights=w)),
            "MdAE_vnd": float(np.median(absolute)) if row_weighted else quantile(absolute, 0.5),
            "R2": float(1.0 - residual / total_var) if len(rows) >= 2 and total_var > 0 else None,
            "p90_APE_pct": quantile(ape, 0.90),
            "p95_APE_pct": quantile(ape, 0.95),
            "p99_APE_pct": quantile(ape, 0.99),
            "max_APE_pct": float(np.max(ape)),
            "within_10_pct": float(np.average(ape <= 10.0, weights=w) * 100.0),
            "within_20_pct": float(np.average(ape <= 20.0, weights=w) * 100.0),
            "within_30_pct": float(np.average(ape <= 30.0, weights=w) * 100.0),
            "weight_sum": total_w,
        }

    return {
        "row_weighted": one_set(np.ones(len(rows), dtype=float), row_weighted=True),
        "cluster_weighted": one_set(weights, row_weighted=False),
    }


def _paired_metrics(
    rows: list[dict[str, Any]], baseline: np.ndarray, candidate: np.ndarray,
    truths: np.ndarray,
) -> dict[str, Any]:
    base_metrics = _metric_dict(rows, baseline, truths)
    candidate_metrics = _metric_dict(rows, candidate, truths)
    delta = {}
    for weighting in ("row_weighted", "cluster_weighted"):
        delta[weighting] = {
            key: (
                None
                if base_metrics[weighting][key] is None or candidate_metrics[weighting][key] is None
                else candidate_metrics[weighting][key] - base_metrics[weighting][key]
            )
            for key in (
                "MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "R2",
                "p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct",
                "within_10_pct", "within_20_pct", "within_30_pct",
            )
        }
    return {"baseline": base_metrics, "candidate": candidate_metrics, "delta_candidate_minus_U0": delta}


def _paired_cluster_bootstrap(
    rows: list[dict[str, Any]], baseline: np.ndarray, candidate: np.ndarray,
    truths: np.ndarray, *, seed: int = BOOTSTRAP_SEED, n_bootstrap: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    clusters: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        clusters[str(row["property_cluster_id"])].append(index)
    keys = sorted(clusters)
    if not keys:
        raise ValueError("Cannot bootstrap an empty row set")
    rng = np.random.default_rng(seed)
    row_deltas: list[float] = []
    cluster_deltas: list[float] = []
    for _ in range(n_bootstrap):
        sample = rng.choice(keys, size=len(keys), replace=True)
        sampled_indices: list[int] = []
        sample_rows = []
        for draw, cluster in enumerate(sample):
            for index in clusters[str(cluster)]:
                sampled_indices.append(index)
                pseudo = dict(rows[index])
                pseudo["property_cluster_id"] = f"{cluster}::bootstrap_draw_{draw}"
                sample_rows.append(pseudo)
        idx = np.asarray(sampled_indices, dtype=int)
        base_metric = _metric_dict(sample_rows, baseline[idx], truths[idx])
        candidate_metric = _metric_dict(sample_rows, candidate[idx], truths[idx])
        row_deltas.append(candidate_metric["row_weighted"]["MAPE_pct"] - base_metric["row_weighted"]["MAPE_pct"])
        cluster_deltas.append(candidate_metric["cluster_weighted"]["MAPE_pct"] - base_metric["cluster_weighted"]["MAPE_pct"])
    paired = _paired_metrics(rows, baseline, candidate, truths)
    return {
        "N": len(rows),
        "clusters": len(keys),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "pairing": "same property_cluster resample for U0 and candidate; partition populations kept separate",
        "paired_metrics": paired,
        "delta_ci_95": {
            "row_weighted_MAPE_pct": [float(np.quantile(row_deltas, 0.025)), float(np.quantile(row_deltas, 0.975))],
            "cluster_weighted_MAPE_pct": [float(np.quantile(cluster_deltas, 0.025)), float(np.quantile(cluster_deltas, 0.975))],
        },
    }


def _fit_lane(
    lane: str, lane_rows: dict[str, dict[str, Any]], train_ids: list[str],
    validation_ids: list[str], fold_manifest: dict[str, Any], baseline_oof: dict[str, dict[str, Any]],
    baseline_validation: dict[str, dict[str, Any]], original_labels: dict[str, float],
    candidate_labels: dict[str, float], retained_train_ids: set[str], base_runner: Any,
    snapshot_protocol_v3: Any,
) -> dict[str, Any]:
    all_train_rows = _rows_in_order(train_ids, lane_rows)
    val_rows = _rows_in_order(validation_ids, lane_rows)
    allowed_train = [row for row in all_train_rows if str(row["observation_id"]) in retained_train_ids]
    train_by_id = {str(row["observation_id"]): row for row in allowed_train}
    oof_records: list[dict[str, Any]] = []
    refit_audit = []
    for fold in fold_manifest["folds"]:
        fold_fit_ids = [str(oid) for oid in fold["fit_ids"] if str(oid) in retained_train_ids]
        fold_oof_ids = [str(oid) for oid in fold["oof_ids"] if str(oid) in retained_train_ids]
        if not fold_fit_ids or not fold_oof_ids:
            raise ValueError(f"Empty retained fit or OOF IDs in original fold {fold['fold']}")
        fit_rows = [train_by_id[oid] for oid in fold_fit_ids]
        query_rows = [train_by_id[oid] for oid in fold_oof_ids]
        fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
        query_clusters = {str(row["property_cluster_id"]) for row in query_rows}
        fit_listings = {str(row.get("source_listing_id")) for row in fit_rows}
        query_listings = {str(row.get("source_listing_id")) for row in query_rows}
        cluster_overlap = fit_clusters & query_clusters
        listing_overlap = fit_listings & query_listings
        if cluster_overlap or listing_overlap:
            raise ValueError(f"Fold {fold['fold']} violates cluster/listing isolation")
        model = snapshot_protocol_v3.fit_snapshot_model_v3(
            MODEL_FAMILY, F2_FEATURE_SET, fit_rows, seed=42, config=MODEL_CONFIG,
            reference_smoothing_strength=0.0,
        )
        estimates = model.predict(query_rows)
        support = base_runner.reference_support(fit_rows, query_rows)
        fit_ids_sha = _id_sha(fold_fit_ids)
        for row, prediction in zip(query_rows, estimates, strict=True):
            oid = str(row["observation_id"])
            ref = support.get(oid, {})
            oof_records.append(
                _prediction_record(
                    lane, row, float(prediction), baseline_oof[oid], int(fold["fold"]),
                    fit_ids_sha, len(fit_rows), ref, original_labels[oid], candidate_labels[oid],
                )
            )
        refit_audit.append(
            {
                "fold": int(fold["fold"]),
                "fit_ids_sha256": fit_ids_sha,
                "oof_ids_sha256": _id_sha(fold_oof_ids),
                "fit_rows_before_scope": len(fold["fit_ids"]),
                "fit_rows_after_scope": len(fit_rows),
                "oof_rows_before_scope": len(fold["oof_ids"]),
                "oof_rows_after_scope": len(query_rows),
                "fit_property_clusters": len(fit_clusters),
                "oof_property_clusters": len(query_clusters),
                "cluster_overlap": len(cluster_overlap),
                "source_listing_overlap": len(listing_overlap),
                "outer_holdout_references_from_outer_fit_only": True,
            }
        )
    if {str(r["observation_id"]) for r in oof_records} != retained_train_ids:
        raise ValueError(f"{lane} OOF IDs do not equal its declared train cohort")
    # Preserve the baseline full-train row order for refit; S passes only its
    # retained train IDs while keeping the full pinned validation set.
    fit_rows_val = [row for row in all_train_rows if str(row["observation_id"]) in retained_train_ids]
    if len(fit_rows_val) != len(retained_train_ids):
        raise ValueError("Validation fit pool contains unexpected IDs")
    model = snapshot_protocol_v3.fit_snapshot_model_v3(
        MODEL_FAMILY, F2_FEATURE_SET, fit_rows_val, seed=42, config=MODEL_CONFIG,
        reference_smoothing_strength=0.0,
    )
    val_estimates = model.predict(val_rows)
    val_support = base_runner.reference_support(fit_rows_val, val_rows)
    val_fit_sha = _id_sha(str(r["observation_id"]) for r in fit_rows_val)
    validation_records = []
    for row, prediction in zip(val_rows, val_estimates, strict=True):
        oid = str(row["observation_id"])
        validation_records.append(
            _prediction_record(
                lane, row, float(prediction), baseline_validation[oid], None,
                val_fit_sha, len(fit_rows_val), val_support.get(oid, {}),
                original_labels[oid], candidate_labels[oid],
            )
        )
    return {
        "lane": lane,
        "oof_records": oof_records,
        "validation_records": validation_records,
        "fold_fit_audit": refit_audit,
        "validation_fit_pool": {"rows": len(fit_rows_val), "ids_sha256": val_fit_sha, "validation_rows": len(val_rows)},
    }


def _prediction_record(
    lane: str, row: dict[str, Any], prediction: float, baseline: dict[str, Any],
    fold: int | None, fit_ids_sha: str, fit_row_count: int, reference: dict[str, Any],
    original_target: float, candidate_target: float,
) -> dict[str, Any]:
    return {
        "observation_id": str(row["observation_id"]),
        "property_cluster_id": str(row["property_cluster_id"]),
        "source_listing_id": row.get("source_listing_id"),
        "partition": row["partition"],
        "lane": lane,
        "fold": fold,
        "original_target_vnd": float(original_target),
        "candidate_target_vnd": float(candidate_target),
        "candidate_prediction_vnd": float(prediction),
        "U0_pinned_prediction_vnd": float(baseline["prediction_vnd"]),
        "reference_provenance": {
            "scope": "outer_fit_reference_pool",
            "fit_rows": int(fit_row_count),
            "fit_ids_sha256": fit_ids_sha,
            "fallback_level": reference.get("fallback_level"),
            "support_clusters": int(reference.get("support_cluster_count", 0)),
            "query_cluster_in_outer_fit": False,
            "query_listing_in_outer_fit": False,
            "smoothing_strength": 0,
        },
    }


def _id_maps(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for item in records:
        oid = str(item["observation_id"])
        if oid in result:
            raise ValueError(f"Duplicate prediction ID: {oid}")
        result[oid] = item
    return result


def _lane_metrics(
    lane: str, prediction_data: dict[str, Any], rows_by_id: dict[str, dict[str, Any]],
    original_labels: dict[str, float], candidate_labels: dict[str, float],
    baseline_oof: dict[str, dict[str, Any]], baseline_validation: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    def evaluate(records: list[dict[str, Any]], target_map: dict[str, float], base_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
        ids = [str(r["observation_id"]) for r in records]
        rows = [rows_by_id[oid] for oid in ids]
        candidate = np.asarray([r["candidate_prediction_vnd"] for r in records], dtype=float)
        baseline = np.asarray([float(base_map[oid]["prediction_vnd"]) for oid in ids], dtype=float)
        truth = np.asarray([target_map[oid] for oid in ids], dtype=float)
        return {"N": len(rows), **_paired_metrics(rows, baseline, candidate, truth)}

    oof = prediction_data["oof_records"]
    validation = prediction_data["validation_records"]
    if lane == "L_label_only":
        return {
            "train_oof_scored_under_original_labels": evaluate(oof, original_labels, baseline_oof),
            "train_oof_scored_under_candidate_labels": evaluate(oof, candidate_labels, baseline_oof),
            "validation_scored_under_unchanged_labels": evaluate(validation, original_labels, baseline_validation),
            "comparison_note": "Label lane predictions are trained on candidate labels; old/new OOF ground truths are separate and are not a feature-gain comparison.",
        }
    # F and S preserve the historical asking-price labels. Only L may score
    # against the candidate label version.
    targets = original_labels
    return {
        "train_oof": evaluate(oof, targets, baseline_oof),
        "validation": evaluate(validation, targets, baseline_validation),
    }


def _bootstrap_for_lane(
    lane: str, prediction_data: dict[str, Any], rows_by_id: dict[str, dict[str, Any]],
    original_labels: dict[str, float], candidate_labels: dict[str, float],
) -> dict[str, Any]:
    def run(records: list[dict[str, Any]], target_map: dict[str, float], population: str) -> dict[str, Any]:
        ids = [str(r["observation_id"]) for r in records]
        rows = [rows_by_id[oid] for oid in ids]
        baseline = np.asarray([r["U0_pinned_prediction_vnd"] for r in records], dtype=float)
        candidate = np.asarray([r["candidate_prediction_vnd"] for r in records], dtype=float)
        truths = np.asarray([target_map[oid] for oid in ids], dtype=float)
        return {"population": population, **_paired_cluster_bootstrap(rows, baseline, candidate, truths)}

    if lane == "L_label_only":
        return {
            "train_oof_scored_under_original_labels": run(prediction_data["oof_records"], original_labels, "train_oof"),
            "train_oof_scored_under_candidate_labels": run(prediction_data["oof_records"], candidate_labels, "train_oof"),
            "validation_scored_under_unchanged_labels": run(prediction_data["validation_records"], original_labels, "validation"),
        }
    return {
        "train_oof": run(prediction_data["oof_records"], original_labels, "train_oof"),
        "validation": run(prediction_data["validation_records"], original_labels, "validation"),
    }


def _slice_metrics(
    lane: str, prediction_data: dict[str, Any], rows_by_id: dict[str, dict[str, Any]],
    baseline_oof: dict[str, dict[str, Any]], baseline_validation: dict[str, dict[str, Any]],
    train_rows: list[dict[str, Any]], train_ids_by_fold: dict[int, list[str]],
    truth_versions: dict[str, dict[str, float]], snapshot_features_v3: Any,
) -> dict[str, Any]:
    areas = np.asarray([float(r["area_m2"]) for r in train_rows], dtype=float)
    p05, p95 = float(np.quantile(areas, 0.05)), float(np.quantile(areas, 0.95))
    result: dict[str, Any] = {"area_tail_thresholds_train_only_m2": {"p05": p05, "p95": p95}}

    def classify(records: list[dict[str, Any]], baseline_map: dict[str, dict[str, Any]], target_map: dict[str, float]) -> dict[str, Any]:
        groups: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            oid = str(record["observation_id"])
            row = rows_by_id[oid]
            base = baseline_map[oid]
            groups[f"city:{row.get('city') or 'UNKNOWN'}"].append(index)
            groups[f"reference_level:{base.get('reference_fallback_level') or 'unavailable'}"].append(index)
            support = int(base.get("reference_support_clusters") or 0)
            groups["reference_support:support_ge5" if support >= 5 else "reference_support:support_lt5"].append(index)
            groups[f"geo_scope:{base.get('geo_scope') or 'GEO_missing'}"].append(index)
            area = float(row["area_m2"])
            tail = "area_low_tail" if area <= p05 else "area_high_tail" if area >= p95 else "area_middle"
            groups[tail].append(index)
            project_id = snapshot_features_v3._trusted_project_id(row)
            fold = record.get("fold")
            fit_ids = train_ids_by_fold.get(int(fold), []) if fold is not None else [str(r["observation_id"]) for r in train_rows]
            fit_projects = {
                snapshot_features_v3._trusted_project_id(rows_by_id[fit_id])
                for fit_id in fit_ids if fit_id in rows_by_id
            }
            if not project_id:
                seen = "project_unverified_or_missing"
            elif project_id in fit_projects:
                seen = "project_seen_in_fit_pool"
            else:
                seen = "project_unseen_in_fit_pool"
            groups[seen].append(index)
        output = {}
        for name, indices in sorted(groups.items()):
            subset = [records[i] for i in indices]
            ids = [str(r["observation_id"]) for r in subset]
            rows = [rows_by_id[oid] for oid in ids]
            baseline = np.asarray([baseline_map[oid]["prediction_vnd"] for oid in ids], dtype=float)
            candidate = np.asarray([r["candidate_prediction_vnd"] for r in subset], dtype=float)
            truths = np.asarray([target_map[oid] for oid in ids], dtype=float)
            pair = _paired_metrics(rows, baseline, candidate, truths)
            n = len(rows)
            output[name] = {
                "N": n,
                "baseline_row_MAPE_pct": pair["baseline"]["row_weighted"]["MAPE_pct"],
                "candidate_row_MAPE_pct": pair["candidate"]["row_weighted"]["MAPE_pct"],
                "delta_row_MAPE_pct": pair["delta_candidate_minus_U0"]["row_weighted"]["MAPE_pct"],
                "cluster_weighted_delta_MAPE_pct": pair["delta_candidate_minus_U0"]["cluster_weighted"]["MAPE_pct"],
                "caveat": "descriptive_only_N_below_30" if n < 30 else ("small_slice_N_below_100" if n < 100 else None),
            }
        return output

    partitions = {
        "train_oof": (prediction_data["oof_records"], baseline_oof),
        "validation": (prediction_data["validation_records"], baseline_validation),
    }
    for partition, (records, base_map) in partitions.items():
        target_output = {}
        versions = ("old", "new") if lane == "L_label_only" and partition == "train_oof" else ("current",)
        for version in versions:
            target_map = truth_versions[version]
            target_output[version] = classify(records, base_map, target_map)
        result[partition] = target_output
    return result


def _candidate_labels(rows_by_id: dict[str, dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    original = {oid: float(row["asking_price_vnd"]) for oid, row in rows_by_id.items()}
    candidate = dict(original)
    return original, candidate


def _make_lane_contracts(
    inputs: dict[str, Any], feature_audit: dict[str, Any], label_rows: dict[str, dict[str, Any]],
    scope_ids: set[str],
) -> dict[str, Any]:
    train_ids = inputs["train_ids"]
    validation_ids = inputs["validation_ids"]
    test_ids = inputs["test_ids"]
    candidate_labels = {
        str(oid): float(row["asking_price_vnd"]) for oid, row in label_rows.items()
    }
    original_labels = {str(oid): float(row["asking_price_vnd"]) for oid, row in inputs["by_id"].items()}
    return {
        "schema_version": "luna-09c-lane-contracts-v1",
        "shared_baseline": {
            "run": str(BASELINE_DIR.relative_to(ROOT)),
            "manifest_sha256": PINNED["baseline_manifest"],
            "fold_manifest_sha256": PINNED["baseline_fold_manifest"],
            "variant": "U0",
            "model_family": MODEL_FAMILY,
            "feature_set": F2_FEATURE_SET,
            "config": MODEL_CONFIG,
            "reference_smoothing_strength": 0,
        },
        "F_feature_only": {
            "cohort_version": "pinned_B_same_ids_v1",
            "train_rows": len(train_ids),
            "validation_rows": len(validation_ids),
            "train_ids_sha256": _id_sha(train_ids),
            "validation_ids_sha256": _id_sha(validation_ids),
            "label_version": canonical_sha256(sorted(original_labels.items())),
            "feature_view_audit_sha256": canonical_sha256(feature_audit["records"]),
            "expected_outer_fold_ids_preserved": True,
            "comparison": "same-ID paired U0; no feature gains assigned to no-op patches",
        },
        "L_label_only": {
            "cohort_version": "pinned_B_same_ids_v1",
            "train_rows": len(train_ids),
            "validation_rows": len(validation_ids),
            "train_ids_sha256": _id_sha(train_ids),
            "validation_ids_sha256": _id_sha(validation_ids),
            "old_label_version": canonical_sha256(sorted(original_labels.items())),
            "candidate_label_version": canonical_sha256(sorted(candidate_labels.items())),
            "changed_train_labels": sum(original_labels[k] != candidate_labels[k] for k in original_labels),
            "validation_labels_unchanged": all(original_labels[k] == candidate_labels[k] for k in validation_ids),
            "comparison": "report candidate predictions against old and new OOF ground truth separately; never call label delta feature gain",
        },
        "S_scope_only": {
            "cohort_version": "candidate_B_excluding_4_proposed_asset_scope_ids_v1",
            "train_rows": len(train_ids) - len(scope_ids),
            "validation_rows": len(validation_ids),
            "test_rows": len(test_ids),
            "core_rows": len(train_ids) + len(validation_ids) + len(test_ids) - len(scope_ids),
            "train_ids_sha256": _id_sha(set(train_ids) - scope_ids),
            "validation_ids_sha256": _id_sha(validation_ids),
            "test_ids_sha256": _id_sha(test_ids),
            "excluded_train_ids": sorted(scope_ids),
            "expected_train_property_clusters": 3917,
            "comparison": "scope-only; U0 baseline OOF restricted to common retained IDs and all validation IDs retained",
        },
    }


def _scope_sidecar(inputs: dict[str, Any], scope_proposals: list[dict[str, Any]],
                   audit_records: list[dict[str, Any]]) -> dict[str, Any]:
    audit_by_id = {r["observation_id"]: r for r in audit_records}
    records = []
    for proposal in scope_proposals:
        oid = str(proposal["observation_id"])
        change = proposal["changes"][0]
        evidence = proposal["source_evidence"]
        audit_change = audit_by_id[oid]["changes"][0]
        if audit_change["application_status"] != "candidate_copy_applied":
            raise ValueError(f"Asset-scope proposal remains abstained: {oid}")
        records.append(
            {
                "observation_id": oid,
                "property_cluster_id": proposal["property_cluster_id"],
                "partition": "train",
                "model_eligibility": {
                    "apartment_avm": copy.deepcopy(change["after"]),
                },
                "source_snapshot": {"path": evidence["path"], "sha256": evidence["sha256"]},
                "decision_status": "proposed_not_approved",
                "historical_approval_changed": False,
            }
        )
    all_ids = set(inputs["train_ids"] + inputs["validation_ids"] + inputs["test_ids"])
    if len(records) != 4 or any(r["observation_id"] not in all_ids for r in records):
        raise ValueError("Scope sidecar must contain exactly four pinned cohort IDs")
    return {
        "schema_version": "candidate_model_eligibility_v1",
        "target_included": False,
        "join_key": "observation_id",
        "one_to_one": True,
        "model_family": "apartment_avm",
        "records": sorted(records, key=lambda item: item["observation_id"]),
    }


def _candidate_feature_rows(feature_rows: dict[str, dict[str, Any]], ids: list[str],
                            audit_records: list[dict[str, Any]]) -> dict[str, Any]:
    per_id = {r["observation_id"]: r for r in audit_records}
    records = []
    for oid in sorted(ids):
        row = feature_rows[oid]
        changes = per_id.get(oid, {}).get("changes", [])
        records.append(
            {
                "observation_id": oid,
                "property_cluster_id": row["property_cluster_id"],
                "source_listing_id": row.get("source_listing_id"),
                "partition": row["partition"],
                "feature_patch_status": "proposed_candidate_copy" if changes else "unchanged",
                "area_m2": row.get("area_m2"),
                "bedrooms": row.get("bedrooms"),
                "bathrooms": row.get("bathrooms"),
                "listing_floor_claim": (row.get("f1_values") or {}).get("listing_floor_claim"),
                "listing_furniture_claim": (row.get("f1_values") or {}).get("listing_furnishing_claim"),
                "listing_legal_claim": (row.get("f1_values") or {}).get("listing_legal_claim"),
                "listing_house_orientation": (row.get("f1_values") or {}).get("listing_entrance_orientation"),
                "listing_balcony_orientation": (row.get("f1_values") or {}).get("listing_balcony_orientation"),
                "area_basis": (row.get("f1_values") or {}).get("area_basis"),
                "project_id": (row.get("f1_values") or {}).get("project_id"),
                "geo_values": copy.deepcopy(row.get("_geo_values") or {}),
                "target_included": False,
                "lineage": [
                    {"field_path": c["field_path"], "model_input_before": c["model_input_before"], "model_input_after": c["model_input_after"], "u0_effect": c["u0_effect"]}
                    for c in changes
                ],
            }
        )
    return {"schema_version": "luna-09c-candidate-feature-copy-v1", "target_included": False, "join_key": "observation_id", "one_to_one": True, "records": records}


def _candidate_label_rows(label_rows: dict[str, dict[str, Any]], ids: list[str],
                          old_labels: dict[str, float], new_labels: dict[str, float]) -> dict[str, Any]:
    records = []
    for oid in sorted(ids):
        row = label_rows[oid]
        records.append(
            {
                "observation_id": oid,
                "property_cluster_id": row["property_cluster_id"],
                "partition": row["partition"],
                "asking_price_vnd_old_label": int(old_labels[oid]),
                "asking_price_vnd_candidate_label": int(new_labels[oid]),
                "label_changed": old_labels[oid] != new_labels[oid],
                "candidate_status": "proposed_not_approved",
                "features_unchanged": True,
            }
        )
    return {
        "schema_version": "luna-09c-candidate-label-copy-v1",
        "target_field": "asking_price_vnd",
        "target_semantics": "asking price, not transaction price",
        "partition_scope": ["train", "validation"],
        "test_targets_included": False,
        "records": records,
    }


def _evaluation_gate(metrics: dict[str, Any], slice_metrics: dict[str, Any]) -> dict[str, Any]:
    oof_delta = metrics["train_oof"]["delta_candidate_minus_U0"]["row_weighted"]["MAPE_pct"]
    oof_ci = metrics["bootstrap_train_oof_ci95"]
    val_delta = metrics["validation"]["delta_candidate_minus_U0"]["row_weighted"]["MAPE_pct"]
    val_p95_delta = (
        metrics["validation"]["candidate"]["row_weighted"]["p95_APE_pct"]
        - metrics["validation"]["baseline"]["row_weighted"]["p95_APE_pct"]
    )
    city_violations = []
    for name, data in slice_metrics.get("validation", {}).get("current", {}).items():
        if name.startswith("city:") and data["N"] >= 100 and data["delta_row_MAPE_pct"] > 1.0:
            city_violations.append({"slice": name, "N": data["N"], "delta_MAPE_pct": data["delta_row_MAPE_pct"]})
    checks = {
        "oof_mape_improved_by_at_least_0_10_point": oof_delta <= -0.10,
        "oof_paired_cluster_ci95_upper_below_zero": oof_ci[1] < 0,
        "validation_mape_delta_nonpositive": val_delta <= 0,
        "validation_p95_delta_no_more_than_1_point": val_p95_delta <= 1.0,
        "city_N_at_least_100_no_worse_than_1_point": not city_violations,
    }
    return {
        "status": "candidate_review_gate_pass" if all(checks.values()) else "hold_or_review_tradeoff",
        "checks": checks,
        "evidence": {
            "oof_delta_MAPE_pct": oof_delta,
            "oof_paired_cluster_ci95_delta_MAPE_pct": oof_ci,
            "validation_delta_MAPE_pct": val_delta,
            "validation_p95_delta_APE_pct": val_p95_delta,
            "city_violations": city_violations,
        },
        "official_model_adoption": False,
        "validation_was_not_used_for_config_selection": True,
    }


def _runtime_packages() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "scikit-learn", "lightgbm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


def _write_text(path: Path, value: str) -> None:
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def _output_manifest(run_id: str, inputs: dict[str, Any], code_checks: dict[str, Any],
                     status: str) -> dict[str, Any]:
    out = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID / run_id
    outputs = {}
    for path in sorted(out.iterdir()):
        if path.name in {"manifest.json"} or path.is_dir() or path.suffix in {".pyc"}:
            continue
        outputs[path.name] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    return {
        "schema_version": "luna-09c-correction-evaluation-manifest-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "status": status,
        "input_hashes": inputs["input_hashes"],
        "code_hashes": code_checks,
        "baseline_manifest_sha256": PINNED["baseline_manifest"],
        "fold_manifest_sha256": PINNED["baseline_fold_manifest"],
        "09b_manifest_sha256": PINNED["09b_manifest"],
        "test_target_used": False,
        "official_model_changed": False,
        "historical_approval_changed": False,
        "outputs": outputs,
        "manifest_self_hash_excluded": True,
    }


def run(run_id: str, command_line: str) -> dict[str, Any]:
    if not run_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in run_id):
        raise ValueError("run_id may contain only letters, numbers, underscore, and hyphen")
    out = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID / run_id
    if out.exists():
        raise FileExistsError(f"Run output already exists: {out}")

    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    inputs = _verify_inputs_and_load(run_id)
    base_runner, feature_f1_adapter, reference_features, snapshot_features_v3, snapshot_protocol_v3, code_checks = inputs["modules"]
    task_module_path = Path(__file__).resolve()
    task_cli_path = ROOT / "scripts/run_luna_09c_correction_evaluation.py"
    task_module_start_sha = sha256_file(task_module_path)
    task_cli_start_sha = sha256_file(task_cli_path)
    patch_ready_f, patch_ready_l, patch_audit = _patch_changes(inputs)
    _verify_patch_ready(patch_audit)

    patch_records = inputs["patch_payload"]["records"]
    feature_proposals = [p for p in patch_records if p["patch_classification"] == "feature_only"]
    label_proposals = [p for p in patch_records if p["patch_classification"] == "target_label"]
    scope_proposals = [p for p in patch_records if p["patch_classification"] == "asset_scope"]
    scope_ids = {str(p["observation_id"]) for p in scope_proposals}
    if len(feature_proposals) != 11 or len(label_proposals) != 2 or len(scope_ids) != 4:
        raise ValueError("Registered F/L/S proposal counts changed")

    original_labels, candidate_labels = _candidate_labels(inputs["by_id"])
    for proposal in label_proposals:
        oid = str(proposal["observation_id"])
        change = proposal["changes"][0]
        if original_labels[oid] != float(change["before"]):
            raise ValueError(f"Target proposal before value mismatch: {oid}")
        candidate_labels[oid] = float(change["after"])
        patch_ready_l["rows"][oid]["asking_price_vnd"] = candidate_labels[oid]
    if sum(original_labels[k] != candidate_labels[k] for k in original_labels) != 2:
        raise ValueError("Label lane must apply exactly two verified target changes")
    if any(original_labels[k] != candidate_labels[k] for k in inputs["validation_ids"]):
        raise ValueError("Validation target changed in label lane")
    if original_labels["46317375:confirmed_unit"] != candidate_labels["46317375:confirmed_unit"]:
        raise ValueError("Unresolved 46317375 target must remain unchanged")

    original_by_id = inputs["by_id"]
    feature_by_id = patch_ready_f["rows"]
    label_by_id = patch_ready_l["rows"]
    train_ids = inputs["train_ids"]
    loader_train_ids = [str(row["observation_id"]) for row in inputs["rows"] if row["partition"] == "train"]
    validation_ids = inputs["validation_ids"]
    test_ids = inputs["test_ids"]
    train_rows = [original_by_id[oid] for oid in train_ids]
    feature_train_rows = [feature_by_id[oid] for oid in train_ids]
    label_train_rows = [label_by_id[oid] for oid in train_ids]
    validation_rows = [original_by_id[oid] for oid in validation_ids]

    # Scope lane has only evidence-backed asset eligibility changes. No labels
    # or feature corrections are applied in this lane.
    scope_train_ids = set(train_ids) - scope_ids
    scope_train_rows = [original_by_id[oid] for oid in train_ids if oid in scope_train_ids]
    if len(scope_train_rows) != 4068:
        raise ValueError("Scope lane train count is not the pinned 4,068 projection")
    scope_clusters = {str(row["property_cluster_id"]) for row in scope_train_rows}
    if len(scope_clusters) != 3917:
        raise ValueError("Scope lane property cluster count differs from 3,917 projection")
    if not scope_ids.issubset(set(train_ids)) or scope_ids & set(validation_ids) or scope_ids & set(test_ids):
        raise ValueError("Asset scope proposals do not match train-only IDs")
    if len(validation_ids) != 949 or len(test_ids) != 1242:
        raise ValueError("Scope lane must preserve all validation/test membership counts")

    # Before any fitting, verify the precise fold membership contract and all
    # imported helper/source pins again. This catches concurrent workspace edits.
    _verify_inputs_and_load(run_id)

    baseline_oof_records = inputs["baseline_oof"]
    baseline_val_records = inputs["baseline_validation"]
    baseline_oof_map = _id_maps(baseline_oof_records)
    baseline_val_map = _id_maps(baseline_val_records)
    baseline_oof_predictions = np.asarray([baseline_oof_map[oid]["prediction_vnd"] for oid in train_ids], dtype=float)
    baseline_train_truth = np.asarray([original_labels[oid] for oid in train_ids], dtype=float)
    baseline_train_metrics = _metric_dict(train_rows, baseline_oof_predictions, baseline_train_truth)
    baseline_val_predictions = np.asarray([baseline_val_map[oid]["prediction_vnd"] for oid in validation_ids], dtype=float)
    baseline_val_truth = np.asarray([original_labels[oid] for oid in validation_ids], dtype=float)
    baseline_val_metrics = _metric_dict(validation_rows, baseline_val_predictions, baseline_val_truth)
    if abs(baseline_train_metrics["row_weighted"]["MAPE_pct"] - EXPECTED_BASELINE_METRICS["train_OOF_MAPE_pct"]) > 1e-8:
        raise ValueError("Pinned baseline train OOF MAPE does not reproduce its declared metric")
    if abs(baseline_val_metrics["row_weighted"]["MAPE_pct"] - EXPECTED_BASELINE_METRICS["validation_MAPE_pct"]) > 1e-8:
        raise ValueError("Pinned baseline validation MAPE does not reproduce its declared metric")

    feature_view_audit = _build_feature_view(
        feature_by_id, train_ids, validation_ids, snapshot_features_v3, reference_features
    )
    lane_contracts = _make_lane_contracts(inputs, feature_view_audit, label_by_id, scope_ids)

    fold_train_ids = {
        int(f["fold"]): [str(x) for x in f["fit_ids"]] for f in inputs["fold_manifest"]["folds"]
    }
    all_train_set = set(train_ids)
    predictions = {}
    F = _fit_lane(
        "F_feature_only", feature_by_id, loader_train_ids, validation_ids, inputs["fold_manifest"],
        baseline_oof_map, baseline_val_map, original_labels, original_labels, all_train_set,
        base_runner, snapshot_protocol_v3,
    )
    predictions["F_feature_only"] = F
    _verify_inputs_and_load(run_id)
    L = _fit_lane(
        "L_label_only", label_by_id, loader_train_ids, validation_ids, inputs["fold_manifest"],
        baseline_oof_map, baseline_val_map, original_labels, candidate_labels, all_train_set,
        base_runner, snapshot_protocol_v3,
    )
    predictions["L_label_only"] = L
    _verify_inputs_and_load(run_id)
    S = _fit_lane(
        "S_scope_only", original_by_id, loader_train_ids, validation_ids, inputs["fold_manifest"],
        baseline_oof_map, baseline_val_map, original_labels, original_labels, scope_train_ids,
        base_runner, snapshot_protocol_v3,
    )
    predictions["S_scope_only"] = S
    _verify_inputs_and_load(run_id)

    # Prove that each lane used the pinned outer fold ID lists. In S, each
    # list is intersected with retained IDs in place; fold assignment and
    # ordering are otherwise inherited from the locked manifest.
    retained_by_lane = {
        "F_feature_only": all_train_set,
        "L_label_only": all_train_set,
        "S_scope_only": scope_train_ids,
    }
    for lane_name, prediction_data in predictions.items():
        retained = retained_by_lane[lane_name]
        audits = {int(item["fold"]): item for item in prediction_data["fold_fit_audit"]}
        if set(audits) != {int(fold["fold"]) for fold in inputs["fold_manifest"]["folds"]}:
            raise ValueError(f"{lane_name} outer fold numbers differ from pinned manifest")
        oof_by_fold: dict[int, set[str]] = defaultdict(set)
        for record in prediction_data["oof_records"]:
            oof_by_fold[int(record["fold"])].add(str(record["observation_id"]))
        for fold in inputs["fold_manifest"]["folds"]:
            fold_id = int(fold["fold"])
            expected_fit = [str(oid) for oid in fold["fit_ids"] if str(oid) in retained]
            expected_oof = [str(oid) for oid in fold["oof_ids"] if str(oid) in retained]
            audit = audits[fold_id]
            if (
                audit["fit_ids_sha256"] != _id_sha(expected_fit)
                or audit["oof_ids_sha256"] != _id_sha(expected_oof)
                or oof_by_fold.get(fold_id, set()) != set(expected_oof)
            ):
                raise ValueError(f"{lane_name} fold {fold_id} IDs differ from pinned manifest")
            if audit["cluster_overlap"] != 0 or audit["source_listing_overlap"] != 0:
                raise ValueError(f"{lane_name} fold {fold_id} violates cluster/listing isolation")

    # Align all metric arrays to the emitted prediction order, preserving the
    # partition and candidate denominator for each lane.
    metrics = {}
    bootstraps = {}
    slices = {}
    for lane_name, prediction_data in predictions.items():
        metrics[lane_name] = _lane_metrics(
            lane_name, prediction_data, original_by_id, original_labels, candidate_labels,
            baseline_oof_map, baseline_val_map,
        )
        bootstraps[lane_name] = _bootstrap_for_lane(
            lane_name, prediction_data, original_by_id, original_labels, candidate_labels
        )
        truth_versions = {
            "old": original_labels,
            "new": candidate_labels,
            "current": candidate_labels if lane_name == "L_label_only" else original_labels,
        }
        slices[lane_name] = _slice_metrics(
            lane_name, prediction_data, original_by_id, baseline_oof_map, baseline_val_map,
            train_rows, fold_train_ids, truth_versions, snapshot_features_v3,
        )

    F_metrics = metrics["F_feature_only"]
    F_bootstrap = bootstraps["F_feature_only"]
    F_slices = slices["F_feature_only"]
    for population, expected in (
        ("train_oof", EXPECTED_BASELINE_METRICS["train_OOF_MAPE_pct"]),
        ("validation", EXPECTED_BASELINE_METRICS["validation_MAPE_pct"]),
    ):
        observed = F_metrics[population]["baseline"]["row_weighted"]["MAPE_pct"]
        if abs(observed - expected) > 1e-8:
            raise ValueError(
                f"F lane did not preserve the pinned U0 label denominator for {population}: {observed}"
            )
    F_gate = _evaluation_gate(
        {
            "train_oof": F_metrics["train_oof"],
            "validation": F_metrics["validation"],
            "bootstrap_train_oof_ci95": F_bootstrap["train_oof"]["delta_ci_95"]["row_weighted_MAPE_pct"],
        },
        F_slices,
    )

    out.mkdir(parents=True, exist_ok=False)
    feature_candidate_view = _candidate_feature_rows(
        feature_by_id, train_ids + validation_ids, patch_audit["records"]
    )
    label_candidate_view = _candidate_label_rows(
        label_by_id, train_ids + validation_ids, original_labels, candidate_labels
    )
    scope_sidecar = _scope_sidecar(inputs, scope_proposals, patch_audit["records"])
    baseline_contract = read_json(BASELINE_DIR / "feature_contract.json")
    if baseline_contract.get("base_bundle", {}).get("feature_set") != F2_FEATURE_SET:
        raise ValueError("Pinned baseline feature contract differs from full F2 U0")

    all_oof = [record for lane in predictions.values() for record in lane["oof_records"]]
    all_validation = [record for lane in predictions.values() for record in lane["validation_records"]]
    write_json(out / "candidate_patch_application.json", {
        "schema_version": "luna-09c-patch-application-audit-v1",
        "source_patch_status": "proposed_not_applied",
        "target_included": "train_only_for_target_label_patch_records",
        "join_key": "observation_id",
        "one_to_one": True,
        "historical_approval_changed": False,
        "proposals": patch_audit["records"],
        "candidate_copy_records": patch_audit["candidate_copy_records"],
        "counts": {
            "proposals": len(patch_audit["records"]),
            "feature_proposals": len(feature_proposals),
            "target_label_proposals": len(label_proposals),
            "asset_scope_proposals": len(scope_proposals),
            "feature_u0_changes": sum(1 for r in patch_audit["records"] if r["patch_classification"] == "feature_only" for c in r["changes"] if c["u0_effect"] == "u0_feature_changed"),
            "feature_u0_noops": sum(1 for r in patch_audit["records"] if r["patch_classification"] == "feature_only" for c in r["changes"] if c["u0_effect"] == "noop_in_u0"),
            "abstentions": sum(1 for r in patch_audit["records"] for c in r["changes"] if c["application_status"] != "candidate_copy_applied"),
        },
    })
    write_json(out / "candidate_feature_view.json", feature_view_audit)
    write_json(out / "feature_lane_candidate_copy.json", feature_candidate_view)
    write_json(out / "label_lane_candidate_copy.json", label_candidate_view)
    write_json(out / "scope_lane_model_eligibility.json", scope_sidecar)
    write_json(out / "lane_contracts.json", lane_contracts)
    write_json(out / "metrics.json", {
        "schema_version": "luna-09c-metrics-v1",
        "metric_definitions": {
            "MAPE": "mean(abs(prediction-target)/target)*100; target positive, uncapped APE",
            "MdAPE": "median APE percent",
            "MAE": "mean absolute error VND",
            "MdAE": "median absolute error VND",
            "R2": "coefficient of determination; null for fewer than two rows or constant target",
            "p90_p95_p99_max": "uncapped absolute percentage error percentiles and maximum",
            "within_10_20_30": "share of rows with uncapped APE at or below threshold, percent",
            "cluster_weighted": "each property cluster contributes equal total weight; rows within cluster split that weight equally",
        },
        "baseline_U0": {"train_oof": baseline_train_metrics, "validation": baseline_val_metrics},
        "lanes": metrics,
        "feature_lane_candidate_gate": F_gate,
        "label_lane_adoption_gate": "not_applicable_label_ground_truth_changed",
        "scope_lane_adoption_gate": "not_applicable_cohort_version_changed",
        "official_model_adoption": False,
    })
    write_json(out / "train_oof_predictions.json", {
        "schema_version": "luna-09c-train-oof-predictions-v1",
        "partition_scope": ["train"],
        "test_target_used": False,
        "records": all_oof,
    })
    write_json(out / "validation_predictions.json", {
        "schema_version": "luna-09c-validation-predictions-v1",
        "partition_scope": ["validation"],
        "validation_target_used_for_config_selection": False,
        "records": all_validation,
    })
    write_json(out / "paired_cluster_bootstrap.json", {
        "schema_version": "luna-09c-paired-cluster-bootstrap-v1",
        "n_bootstrap": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "populations_not_mixed": True,
        "lanes": bootstraps,
    })
    write_json(out / "slice_metrics.json", {
        "schema_version": "luna-09c-slice-metrics-v1",
        "slice_reference": "original U0 pinned prediction reference level/support and GEO scope; area thresholds fit from train only",
        "slices": slices,
    })

    noop_reasons = Counter(
        c["reason"] or c["u0_effect"]
        for r in patch_audit["records"] if r["patch_classification"] == "feature_only"
        for c in r["changes"] if c["u0_effect"] == "noop_in_u0"
    )
    write_json(out / "noop_dictionary.json", {
        "schema_version": "luna-09c-noop-dictionary-v1",
        "noops": [{"reason": key, "field_changes": value} for key, value in sorted(noop_reasons.items())],
        "all_noops_have_no_feature_gain_claim": True,
    })
    write_json(out / "fold_fit_audit.json", {
        "schema_version": "luna-09c-fold-fit-audit-v1",
        "fold_manifest_sha256": PINNED["baseline_fold_manifest"],
        "exact_outer_fold_id_lists_reused": True,
        "lanes": {lane: data["fold_fit_audit"] for lane, data in predictions.items()},
        "validation_fit_pools": {lane: data["validation_fit_pool"] for lane, data in predictions.items()},
    })
    end_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    elapsed = time.perf_counter() - started
    write_json(out / "runtime.json", {
        "started_at_utc": started_utc,
        "finished_at_utc": end_utc,
        "elapsed_seconds": elapsed,
        "environment": _runtime_packages(),
        "lane_fit_count": 18,
        "bootstrap_replicates_per_population": BOOTSTRAP_REPLICATES,
    })
    _write_text(out / "command_log.txt", f"command: {command_line}\nrun_id: {run_id}\nstatus: candidate research run completed\ntest target used: false")
    _write_text(out / "changes.txt", "Added task-owned 09c module and CLI. Applied 09b proposals to candidate copies only. Evaluated feature-only, label-only, and scope-only lanes independently. Shared pipeline, frozen artifacts, core labels, baseline, and official model were not modified.")
    _write_text(out / "evaluation_notes.txt", "F: 11 feature-only proposals were checked against candidate before-values and source snapshot hashes; candidate fields that do not map to U0 remain no-op. U0 predictions are paired on identical pinned train/validation IDs.\nL: exactly two train asking_price_vnd proposals are applied to a separate candidate label version; scores are reported under old and new train ground truth, while validation labels remain unchanged. This is not feature gain.\nS: four evidence-backed asset-scope proposals are represented by a candidate model_eligibility sidecar; outer folds are intersected with the retained train IDs, validation/test memberships are preserved, and OOF metrics use the common 4,068 retained rows.\nAll corrections remain proposed. The adjudicator is an agent/rule evidence review, not a human gold standard. Research followup documents supply hypotheses only and do not guarantee benefit in Vietnam. No test target or test prediction was used.")

    checks = {
        "schema_version": "luna-09c-checks-v1",
        "status": "passed",
        "input_hash_checks_passed": True,
        "code_hash_checks_passed": True,
        "test_rows_returned_by_loader": 0,
        "test_targets_used": False,
        "test_predictions_created": False,
        "train_rows": len(train_ids),
        "validation_rows": len(validation_ids),
        "test_membership_rows": len(test_ids),
        "train_property_clusters": len({str(r["property_cluster_id"]) for r in train_rows}),
        "validation_property_clusters": len({str(r["property_cluster_id"]) for r in validation_rows}),
        "train_validation_cluster_overlap": inputs["split_audit"]["train_validation_cluster_overlap"],
        "baseline_prediction_id_counts": {"train_oof": len(baseline_oof_map), "validation": len(baseline_val_map)},
        "fold_manifest_sha256": PINNED["baseline_fold_manifest"],
        "fold_fit_audit_exact_outer_ids": True,
        "source_listing_to_property_cluster_unique": True,
        "patch_application_counts": {
            "proposals": len(patch_audit["records"]),
            "candidate_copy_fields": sum(len(x["changes"]) for x in patch_audit["records"]),
            "abstentions": sum(1 for r in patch_audit["records"] for c in r["changes"] if c["application_status"] != "candidate_copy_applied"),
            "F_u0_effective_fields": sum(1 for r in patch_audit["records"] if r["patch_classification"] == "feature_only" for c in r["changes"] if c["u0_effect"] == "u0_feature_changed"),
            "F_noop_fields": sum(1 for r in patch_audit["records"] if r["patch_classification"] == "feature_only" for c in r["changes"] if c["u0_effect"] == "noop_in_u0"),
        },
        "label_lane_changed_exactly_two_train_targets": sum(original_labels[k] != candidate_labels[k] for k in original_labels) == 2,
        "unresolved_46317375_target_preserved": original_labels["46317375:confirmed_unit"] == candidate_labels["46317375:confirmed_unit"],
        "scope_lane": {"train": len(scope_train_rows), "train_clusters": len(scope_clusters), "validation": len(validation_ids), "test": len(test_ids), "excluded_ids": sorted(scope_ids)},
        "validation_labels_unchanged": all(original_labels[k] == candidate_labels[k] for k in validation_ids),
        "feature_lane_scored_under_original_labels": True,
        "scope_lane_scored_under_original_labels": True,
        "feature_lane_baseline_reproduces_pinned_metrics": True,
        "official_model_changed": False,
        "historical_approval_changed": False,
        "strict_json_allow_nan_false": True,
        "output_hashes_checked_after_write": "manifest.json outputs map; manifest self hash excluded",
        "join_audit": inputs["join_audit"],
        "split_audit": inputs["split_audit"],
    }
    write_json(out / "checks.json", checks)
    limitations = {
        "schema_version": "luna-09c-limitations-v1",
        "items": [
            "17 proposals were selected from a 100-row reviewed sample and a pinned 57-ID tail queue; they do not estimate a population source-error rate.",
            "09b adjudication is agent/rule evidence review, not a human gold standard; historical registry and approvals remain unchanged.",
            "The validation cohort has been viewed in earlier work and is used only for the pre-registered paired report/gate, not configuration selection.",
            "The historical test partition was exposed; this run does not load test predictions or use test targets.",
            "The unresolved asking_price_vnd for 46317375 remains unchanged; no unit-price multiplication is used.",
            "Raw project_name_raw does not create a canonical project_id and has no U0 X effect.",
            "Scope lane has a changed cohort denominator and cannot be compared as a same-cohort improvement.",
            "Label lane changes train ground truth and cannot be called feature gain.",
            "Research followup material is a hypothesis source and does not guarantee predictive benefit in Vietnam.",
            "No official model adoption or independent deployment-relevant holdout is established.",
        ],
    }
    write_json(out / "limitations.json", limitations)
    summary = {
        "schema_version": "luna-09c-summary-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "completed_candidate_research_only",
        "output_dir": str(out.relative_to(ROOT)).replace("\\", "/"),
        "baseline": {"manifest_sha256": PINNED["baseline_manifest"], "fold_manifest_sha256": PINNED["baseline_fold_manifest"], "validation_MAPE_pct": baseline_val_metrics["row_weighted"]["MAPE_pct"], "train_OOF_MAPE_pct": baseline_train_metrics["row_weighted"]["MAPE_pct"]},
        "proposal_counts": {"feature_only": len(feature_proposals), "target_label": len(label_proposals), "asset_scope": len(scope_proposals)},
        "feature_lane": {"effective_U0_fields": checks["patch_application_counts"]["F_u0_effective_fields"], "no_op_fields": checks["patch_application_counts"]["F_noop_fields"], "gate": F_gate},
        "label_lane": {"changed_train_labels": checks["label_lane_changed_exactly_two_train_targets"], "validation_labels_unchanged": checks["validation_labels_unchanged"], "official_model_adoption": False},
        "scope_lane": checks["scope_lane"],
        "official_model_changed": False,
        "historical_approval_changed": False,
        "test_target_used": False,
    }
    write_json(out / "summary.json", summary)
    handoff = {
        "schema_version": "luna-09c-handoff-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "candidate_research_complete_review_required",
        "run_dir": str(out.relative_to(ROOT)).replace("\\", "/"),
        "manifest_path": str((out / "manifest.json").relative_to(ROOT)).replace("\\", "/"),
        "baseline_manifest_sha256": PINNED["baseline_manifest"],
        "fold_manifest_sha256": PINNED["baseline_fold_manifest"],
        "09b_manifest_sha256": PINNED["09b_manifest"],
        "lanes": {"F": "same-ID feature-only candidate", "L": "two proposed train label changes; separate label version", "S": "four proposed out-of-scope train asset IDs; separate cohort version"},
        "official_model_changed": False,
        "historical_approval_changed": False,
        "test_target_used": False,
        "outputs_before_manifest": {},
    }
    write_json(out / "handoff.json", handoff)
    handoff["outputs_before_manifest"] = {
        path.name: sha256_file(path)
        for path in sorted(out.iterdir())
        if path.is_file() and path.name not in {"handoff.json", "manifest.json"}
    }
    write_json(out / "handoff.json", handoff)

    # Recheck every pinned input/helper immediately before finalizing the run.
    final_inputs = _verify_inputs_and_load(run_id)
    if sha256_file(task_module_path) != task_module_start_sha or sha256_file(task_cli_path) != task_cli_start_sha:
        raise ValueError("Task-owned code changed during evaluation; discard candidate comparisons")
    code_checks["src/avm/modeling/luna_09c_correction_evaluation.py"] = {
        "path": "src/avm/modeling/luna_09c_correction_evaluation.py",
        "expected_sha256": task_module_start_sha,
        "observed_sha256": sha256_file(task_module_path),
        "match": True,
    }
    cli_path = ROOT / "scripts/run_luna_09c_correction_evaluation.py"
    code_checks["scripts/run_luna_09c_correction_evaluation.py"] = {
        "path": str(cli_path.relative_to(ROOT)).replace("\\", "/"),
        "expected_sha256": task_cli_start_sha,
        "observed_sha256": sha256_file(cli_path),
        "match": True,
    }
    manifest = _output_manifest(run_id, final_inputs, code_checks, "candidate_research_only")
    write_json(out / "manifest.json", manifest)
    final_hash_checks = {}
    for name, descriptor in manifest["outputs"].items():
        final_hash_checks[name] = sha256_file(_root_path(descriptor["path"])) == descriptor["sha256"]
    if not all(final_hash_checks.values()):
        raise ValueError("A generated output hash differs from its final manifest")
    manifest["final_output_hash_check"] = {"all_match": True, "checked_outputs": len(final_hash_checks)}
    write_json(out / "manifest.json", manifest)
    # The final manifest differs only by its validation summary; its output map
    # hashes remain correct and are checked once more against disk.
    for name, descriptor in manifest["outputs"].items():
        if sha256_file(_root_path(descriptor["path"])) != descriptor["sha256"]:
            raise ValueError(f"Final output hash mismatch: {name}")
    return {
        "run_dir": str(out),
        "manifest_sha256": sha256_file(out / "manifest.json"),
        "summary": summary,
        "output_count": len(manifest["outputs"]),
        "elapsed_seconds": time.perf_counter() - started,
    }


def _set_nested_for_audit(target: dict[str, Any], dotted: str, value: Any) -> None:
    _set_nested(target, dotted, value)
