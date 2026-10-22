"""Frozen-source preflight and gated train-OOF runner for D1's L1 objective."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from avm.data.lineage import load_anchor, verify_anchor
from avm.diagnostics.phase2d_data import TARGET_FIELD_ALIASES, load_training_labels
from avm.experiments.round2_l1log_objective import (
    registered_l1_estimator,
    registered_l1_pipeline,
)
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import (
    build_fit_matrix,
    historical_matrix_hash,
)
from avm.modeling.models import model_config
from avm.modeling.splits import load_split_manifest
from scripts import run_round2_relative_donor_iqr as c1

RUN_REL = Path(
    "reports/avm/autonomous_research_round2/run_20261012/branch_D/"
    "d1_log_absolute_error_objective"
)
PROTOCOL_REL = Path("configs/protocols/round2_d1_log_absolute_error_objective_v1.toml")
RATIONALE_REL = RUN_REL / "research_rationale_record.json"
ANALYSIS_PLAN_REL = RUN_REL / "analysis_plan_v1.json"
VALIDATION_REL = RUN_REL / "validation_receipt_v1.json"
OBJECTIVE_SCREEN_REL = Path(
    "reports/avm/autonomous_research_round2/run_20261012/planning/"
    "t00_log_objective_hypothesis_screen_v1.json"
)
PHASE2B = Path("reports/avm/phase2_research_basis/run_20261011/oof")
C1_SNAPSHOT = c1.RUN_REL / "source_snapshot_v7/snapshot_manifest.json"
C1_PREFIT = c1.RUN_REL / "preflight_attempt_006/prefit_evidence.json"
C1_MANIFEST = c1.RUN_REL / "candidate_attempt_001/manifest.json"
SOURCE_FILES = (
    PROTOCOL_REL,
    RATIONALE_REL,
    ANALYSIS_PLAN_REL,
    VALIDATION_REL,
    OBJECTIVE_SCREEN_REL,
    Path("scripts/run_round2_d1_l1log_objective.py"),
    Path("scripts/run_round2_relative_donor_iqr.py"),
    Path("src/avm/experiments/round2_l1log_objective.py"),
    Path("tests/test_round2_l1log_objective.py"),
    Path("src/avm/modeling/models.py"),
    Path("src/avm/modeling/preprocessing.py"),
    Path("src/avm/modeling/features/contracts.py"),
    Path("src/avm/modeling/historical_t00.py"),
    Path("src/avm/modeling/reference_features.py"),
    Path("src/avm/modeling/splits.py"),
    Path("src/avm/data/lineage.py"),
    Path("src/avm/diagnostics/phase2d_data.py"),
    Path("src/avm/diagnostics/round2_paired_oof.py"),
    Path("scripts/analyze_round2_paired_oof.py"),
    Path("tests/test_round2_paired_oof.py"),
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _hash_value(value: Any) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def _sha_ids(values: Any) -> str:
    return c1._canonical_ids_sha256(list(map(str, values)))


def _verify_protocol_inputs(root: Path, protocol: dict[str, Any]) -> None:
    if (
        protocol.get("analysis_plan_path") != ANALYSIS_PLAN_REL.as_posix()
        or _sha256_file(root / ANALYSIS_PLAN_REL)
        != protocol.get("analysis_plan_sha256")
        or protocol.get("rationale_path") != RATIONALE_REL.as_posix()
        or _sha256_file(root / RATIONALE_REL) != protocol.get("rationale_sha256")
    ):
        raise ValueError("d1_rationale_or_plan_pin_mismatch")
    control = protocol["control"]
    pinned = {
        "anchor_sha256": control["anchor_path"],
        "phase2b_oof_sha256": control["phase2b_oof_path"],
        "phase2b_fold_audit_sha256": control["phase2b_fold_audit_path"],
        "phase2b_fold_states_sha256": control["phase2b_fold_states_path"],
        "phase2b_manifest_sha256": control["phase2b_manifest_path"],
        "c1_source_snapshot_sha256": control["c1_source_snapshot_path"],
        "c1_prefit_evidence_sha256": control["c1_prefit_evidence_path"],
        "c1_candidate_manifest_sha256": control["c1_candidate_manifest_path"],
        "a1_analysis_sha256": protocol["input_evidence"]["a1_analysis_path"],
        "a1_candidate_manifest_sha256": protocol["input_evidence"][
            "a1_candidate_manifest_path"
        ],
        "objective_screen_sha256": protocol["input_evidence"]["objective_screen_path"],
        "a1_decision_sha256": protocol["input_evidence"]["a1_decision_path"],
    }
    for field, path in pinned.items():
        actual = _sha256_file(root / path)
        if actual != control.get(field, protocol["input_evidence"].get(field)):
            raise ValueError(f"d1_input_pin_mismatch:{field}")
    if (
        _sha256_file(root / control["anchor_path"]) != control["anchor_sha256"]
        or _sha256_file(root / protocol["input_evidence"]["model_builder_path"])
        != protocol["input_evidence"]["model_builder_sha256"]
    ):
        raise ValueError("d1_anchor_or_model_builder_pin_mismatch")
    plan = _read_json(root / ANALYSIS_PLAN_REL)
    for path, pin in plan["input_pins"].items():
        expected = pin["sha256"] if isinstance(pin, dict) else pin
        if _sha256_file(root / path) != expected:
            raise ValueError(f"d1_analysis_plan_input_pin_mismatch:{path}")


def capture_snapshot(root: Path) -> dict[str, Any]:
    destination = root / RUN_REL / "source_snapshot_v1"
    manifest_path = destination / "snapshot_manifest.json"
    if destination.exists():
        raise FileExistsError("d1_source_snapshot_already_exists")
    c1_manifest = c1._verify_snapshot(root, root / C1_SNAPSHOT)
    input_pins = c1._base_pins(root)
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    _verify_protocol_inputs(root, protocol)
    files = []
    for relative in SOURCE_FILES:
        source = (root / relative).resolve()
        if not source.is_relative_to(root.resolve()) or not source.is_file():
            raise ValueError(f"d1_snapshot_source_invalid:{relative.as_posix()}")
        snapshot_path = destination / "files" / relative
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, snapshot_path)
        digest = _sha256_file(source)
        if _sha256_file(snapshot_path) != digest:
            raise ValueError(f"d1_snapshot_copy_hash_mismatch:{relative.as_posix()}")
        files.append(
            {
                "source_path": relative.as_posix(),
                "sha256": digest,
                "snapshot_path": snapshot_path.relative_to(root).as_posix(),
                "snapshot_sha256": _sha256_file(snapshot_path),
            }
        )
    manifest = {
        "schema_version": "avm.autonomous-research.round2-d1-source-snapshot.v1",
        "status": "IMMUTABLE_PREFIT_SOURCE_SNAPSHOT",
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "source_revision": c1_manifest["source_revision"],
        "runtime_environment": c1._runtime_environment(root),
        "file_count": len(files),
        "files": files,
        "protocol_path": PROTOCOL_REL.as_posix(),
        "protocol_sha256": _sha256_file(root / PROTOCOL_REL),
        "rationale_path": RATIONALE_REL.as_posix(),
        "rationale_sha256": _sha256_file(root / RATIONALE_REL),
        "analysis_plan_path": ANALYSIS_PLAN_REL.as_posix(),
        "analysis_plan_sha256": _sha256_file(root / ANALYSIS_PLAN_REL),
        "c1_source_snapshot_path": C1_SNAPSHOT.as_posix(),
        "c1_source_snapshot_sha256": _sha256_file(root / C1_SNAPSHOT),
        "c1_prefit_evidence_sha256": _sha256_file(root / C1_PREFIT),
        "c1_candidate_manifest_sha256": _sha256_file(root / C1_MANIFEST),
        "input_pins": input_pins,
        "input_pins_sha256": _hash_value(input_pins),
        "train_rows": 4072,
        "train_clusters": 3921,
        "fit_count": 0,
        "validation_or_test_targets_opened": False,
    }
    _write_json(manifest_path, manifest)
    return manifest


def _verify_snapshot(root: Path, snapshot_path: Path) -> dict[str, Any]:
    manifest = _read_json(snapshot_path)
    if manifest.get("status") != "IMMUTABLE_PREFIT_SOURCE_SNAPSHOT":
        raise ValueError("d1_source_snapshot_status_invalid")
    for item in manifest["files"]:
        live = root / item["source_path"]
        saved = root / item["snapshot_path"]
        if (
            _sha256_file(live) != item["sha256"]
            or _sha256_file(saved) != item["snapshot_sha256"]
            or item["sha256"] != item["snapshot_sha256"]
        ):
            raise ValueError(f"d1_source_snapshot_pin_mismatch:{item['source_path']}")
    if c1._runtime_environment(root) != manifest["runtime_environment"]:
        raise ValueError("d1_runtime_environment_changed_since_snapshot")
    c1._verify_snapshot(root, root / C1_SNAPSHOT)
    if (
        _sha256_file(root / C1_SNAPSHOT) != manifest["c1_source_snapshot_sha256"]
        or _sha256_file(root / C1_PREFIT) != manifest["c1_prefit_evidence_sha256"]
        or _sha256_file(root / C1_MANIFEST) != manifest["c1_candidate_manifest_sha256"]
    ):
        raise ValueError("d1_c1_source_or_candidate_pin_mismatch")
    if c1._base_pins(root) != manifest["input_pins"]:
        raise ValueError("d1_source_input_pins_changed_since_snapshot")
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    _verify_protocol_inputs(root, protocol)
    return manifest


def _model_config_diff(
    baseline: dict[str, Any], treatment: dict[str, Any]
) -> dict[str, tuple[Any, Any]]:
    if baseline.keys() != treatment.keys():
        raise ValueError("d1_model_config_key_set_changed")
    return {
        key: (baseline[key], treatment[key])
        for key in baseline
        if baseline[key] != treatment[key]
    }


def _load_fold_inputs(root: Path) -> tuple[Any, Any, Any, Any, Any]:
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    control = protocol["control"]
    anchor = load_anchor(root / control["anchor_path"], repo_root=root)
    verification = verify_anchor(anchor, required_scope="metadata")
    c1._assert_anchor_metadata_verified(anchor, verification)
    labels = load_training_labels(root)
    if (
        labels.decoded_target_count != 4072
        or labels.observation_ids_sha256 != c1.TRAIN_IDS_SHA256
        or labels.query_source_opened
    ):
        raise ValueError("d1_train_label_scope_invalid")
    rows_by_id = c1._load_train_cache(root)
    if set(rows_by_id) != set(labels.labels):
        raise ValueError("d1_cache_train_label_ids_mismatch")
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"),
        expected_sha256=control["fold_manifest_sha256"],
    )
    if len(split.payload["folds"]) != 5:
        raise ValueError("d1_fold_count_mismatch")
    states = joblib.load(root / control["phase2b_fold_states_path"])
    audit = _read_json(root / control["phase2b_fold_audit_path"])["folds"]
    baseline_rows = _read_jsonl(root / control["phase2b_oof_path"])
    baseline_by_id = {str(row["observation_id"]): row for row in baseline_rows}
    if (
        len(states) != 5
        or len(audit) != 5
        or len(baseline_by_id) != 4072
        or len(baseline_rows) != 4072
    ):
        raise ValueError("d1_control_oof_or_saved_states_coverage_mismatch")
    return anchor, labels, rows_by_id, (split, states, audit, baseline_by_id), protocol


def _fold_scope(
    *,
    anchor: Any,
    labels: Any,
    rows_by_id: dict[str, dict[str, Any]],
    spec: dict[str, Any],
    saved_state: dict[str, Any],
    audit: dict[str, Any],
    expected_contract: Any,
) -> tuple[list[str], list[str], list[dict[str, Any]], list[dict[str, Any]], Any, Any]:
    if saved_state.get("feature_contract") != expected_contract:
        raise ValueError(f"d1_saved_feature_contract_mismatch:{audit['fold']}")
    fit_ids = list(map(str, spec["fit_ids"]))
    query_ids = list(map(str, spec["oof_ids"]))
    if (
        _sha_ids(fit_ids) != audit["fit_observation_ids_sha256"]
        or _sha_ids(query_ids) != audit["query_observation_ids_sha256"]
        or list(map(str, saved_state["query_ids"])) != query_ids
        or len(query_ids) != int(audit["query_observation_count"])
        or len(fit_ids) != int(audit["fit_observation_count"])
        or int(audit["fit_query_cluster_overlap_count"]) != 0
        or int(audit["max_reference_donor_overlap_count"]) != 0
        or not audit["query_clusters_excluded_from_model_preprocessor_reference"]
    ):
        raise ValueError(f"d1_frozen_fold_scope_mismatch:{audit['fold']}")
    fit_rows = []
    for observation_id in fit_ids:
        row = dict(rows_by_id[observation_id])
        row["asking_price_vnd"] = float(labels.labels[observation_id])
        fit_rows.append(row)
    query_rows = [c1._without_targets(rows_by_id[key]) for key in query_ids]
    if any(set(TARGET_FIELD_ALIASES) & row.keys() for row in query_rows):
        raise ValueError(f"d1_query_target_present:{audit['fold']}")
    fit_bundle = build_fit_matrix(fit_rows, expected_contract)
    fit_raw = fit_bundle.matrix
    saved_query = saved_state["query_raw_matrix"]
    fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
    query_clusters = {str(row["property_cluster_id"]) for row in query_rows}
    if (
        historical_matrix_hash(fit_raw) != audit["fit_raw_matrix_sha256"]
        or historical_matrix_hash(saved_query) != audit["query_raw_matrix_sha256"]
        or len(fit_bundle.references) != len(fit_ids)
        or any(
            str(reference["observation_id"]) != observation_id
            for reference, observation_id in zip(
                fit_bundle.references, fit_ids, strict=True
            )
        )
        or fit_clusters.intersection(query_clusters)
        or [str(row["observation_id"]) for row in saved_state["query_references"]]
        != query_ids
    ):
        raise ValueError(f"d1_raw_matrix_hash_mismatch:{audit['fold']}")
    return fit_ids, query_ids, fit_rows, query_rows, fit_raw, saved_query


def _encoded_scope(
    *,
    saved_pipeline: Pipeline,
    fit_raw: Any,
    query_raw: Any,
    audit: dict[str, Any],
) -> tuple[Any, Any, list[str]]:
    preprocessor = saved_pipeline.named_steps["preprocess"]
    fit_encoded = preprocessor.transform(fit_raw)
    query_encoded = preprocessor.transform(query_raw)
    names = list(map(str, preprocessor.get_feature_names_out()))
    names_hash = _hash_value(names)
    if (
        historical_matrix_hash(fit_encoded) != audit["fit_encoded_matrix_sha256"]
        or historical_matrix_hash(query_encoded) != audit["query_encoded_matrix_sha256"]
        or names_hash != audit["encoded_feature_names_sha256"]
        or names
        != list(
            map(str, saved_pipeline.named_steps["preprocess"].get_feature_names_out())
        )
        or int(fit_encoded.shape[1]) != len(names)
        or int(query_encoded.shape[1]) != len(names)
    ):
        raise ValueError(f"d1_encoded_matrix_or_names_mismatch:{audit['fold']}")
    return fit_encoded, query_encoded, names


def _number_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _context_value_matches(field: str, left: Any, right: Any) -> bool:
    if field in {"area_m2", "bedrooms"}:
        return _number_or_none(left) == _number_or_none(right)
    return str(left) == str(right)


def _decode_count(value: Any) -> int | None:
    number = _number_or_none(value)
    if number is None:
        return None
    count = int(round(float(np.expm1(number))))
    return count if count >= 0 else None


def _query_context_rows(
    *,
    contract: Any,
    rows_by_id: dict[str, dict[str, Any]],
    saved_state: dict[str, Any],
    query_ids: list[str],
    fold: int,
) -> list[dict[str, Any]]:
    raw = saved_state["query_raw_matrix"]
    raw_names = list(contract.logical_order)
    project_index = raw_names.index("project_id")
    city_index = raw_names.index("city")
    support_index = raw_names.index("project_cluster_count_log1p")
    fallback_index = raw_names.index("reference_fallback_level")
    reference_support_index = raw_names.index("reference_support_clusters_log1p")
    project_category_index = list(contract.categorical_columns).index("project_id")
    encoder = (
        saved_state["pipeline"]
        .named_steps["preprocess"]
        .named_transformers_["categorical"]
        .named_steps["one_hot"]
    )
    project_categories = set(map(str, encoder.categories_[project_category_index]))
    result = []
    for row_index, observation_id in enumerate(query_ids):
        source_row = rows_by_id[observation_id]
        model_project_value = str(raw[row_index, project_index])
        source_project_value = source_row.get("project_id")
        project_value = (
            str(source_project_value)
            if source_project_value not in (None, "")
            else None
        )
        if project_value is None or project_value in {"UNKNOWN", "MISSING", "None", ""}:
            project_ohe_status = "missing_or_unknown_pid"
        elif model_project_value in project_categories:
            project_ohe_status = "outer_fit_ohe_category_seen"
        else:
            project_ohe_status = "outer_fit_ohe_category_unseen"
        project_support = _decode_count(raw[row_index, support_index])
        if project_support is None:
            project_support_status = "unknown"
        elif project_support == 0:
            project_support_status = "no_outer_fit_project_support"
        else:
            project_support_status = "outer_fit_project_supported"
        bedrooms = _number_or_none(source_row.get("bedrooms"))
        if bedrooms is None:
            bedroom_status = "missing_or_nonfinite"
        elif bedrooms == 0:
            bedroom_status = "zero"
        elif bedrooms >= 1:
            bedroom_status = "finite_at_least_one"
        else:
            bedroom_status = "positive_below_one"
        result.append(
            {
                "observation_id": observation_id,
                "fold": fold,
                "city": str(raw[row_index, city_index]),
                "area_m2": _number_or_none(source_row.get("area_m2")),
                "bedrooms": bedrooms,
                "bedroom_state": bedroom_status,
                "project_id": project_value,
                "project_model_category": model_project_value,
                "project_ohe_category_status": project_ohe_status,
                "project_support_status": project_support_status,
                "project_cluster_count_log1p": _number_or_none(
                    raw[row_index, support_index]
                ),
                "project_cluster_count": project_support,
                "reference_fallback_level": str(raw[row_index, fallback_index]),
                "reference_support_cluster_count": _decode_count(
                    raw[row_index, reference_support_index]
                ),
                "target_fields_present": [],
            }
        )
    return result


def preflight(root: Path, snapshot_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError("d1_preflight_attempt_already_exists")
    snapshot = _verify_snapshot(root, snapshot_path)
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    _verify_protocol_inputs(root, protocol)
    if protocol["status"] != "FROZEN_PREFIT_REVIEW_REQUIRED":
        raise ValueError("d1_protocol_not_frozen")
    anchor, labels, rows_by_id, loaded, _ = _load_fold_inputs(root)
    split, states, baseline_audit, baseline_by_id = loaded
    base_contract = feature_contract(anchor.payload)
    if (
        len(base_contract.logical_order) != 34
        or base_contract.logical_order.index("project_cluster_count_log1p") != 3
        or set(rows_by_id) != set(labels.labels)
        or set(rows_by_id) != set(baseline_by_id)
    ):
        raise ValueError("d1_base_contract_or_cohort_mismatch")
    _, model_diff = registered_l1_pipeline(base_contract, anchor.payload)
    baseline_model_config = model_config(anchor.payload)
    candidate_model_config = dict(baseline_model_config)
    candidate_model_config["objective"] = "regression_l1"
    if _model_config_diff(baseline_model_config, candidate_model_config) != {
        "objective": ("regression", "regression_l1")
    }:
        raise ValueError("d1_model_config_diff_not_exactly_objective")
    output_dir.mkdir(parents=True, exist_ok=False)
    folds = []
    contexts = []
    for spec in split.payload["folds"]:
        fold = int(spec["fold"])
        saved_state = states[str(fold)]
        audit = baseline_audit[fold]
        fit_ids, query_ids, _, _, fit_raw, query_raw = _fold_scope(
            anchor=anchor,
            labels=labels,
            rows_by_id=rows_by_id,
            spec=spec,
            saved_state=saved_state,
            audit=audit,
            expected_contract=base_contract,
        )
        control_pipeline = saved_state["pipeline"]
        fit_encoded, query_encoded, names = _encoded_scope(
            saved_pipeline=control_pipeline,
            fit_raw=fit_raw,
            query_raw=query_raw,
            audit=audit,
        )
        context_rows = _query_context_rows(
            contract=base_contract,
            rows_by_id=rows_by_id,
            saved_state=saved_state,
            query_ids=query_ids,
            fold=fold,
        )
        contexts.extend(context_rows)
        folds.append(
            {
                "fold": fold,
                "fit_rows": len(fit_ids),
                "query_rows": len(query_ids),
                "fit_ids_sha256": _sha_ids(fit_ids),
                "query_ids_sha256": _sha_ids(query_ids),
                "fit_cluster_count": len(
                    {str(rows_by_id[key]["property_cluster_id"]) for key in fit_ids}
                ),
                "query_cluster_count": len(
                    {str(rows_by_id[key]["property_cluster_id"]) for key in query_ids}
                ),
                "fit_cluster_ids_sha256": _sha_ids(
                    {str(rows_by_id[key]["property_cluster_id"]) for key in fit_ids}
                ),
                "query_cluster_ids_sha256": _sha_ids(
                    {str(rows_by_id[key]["property_cluster_id"]) for key in query_ids}
                ),
                "fit_raw_matrix_sha256": historical_matrix_hash(fit_raw),
                "query_raw_matrix_sha256": historical_matrix_hash(query_raw),
                "fit_encoded_matrix_sha256": historical_matrix_hash(fit_encoded),
                "query_encoded_matrix_sha256": historical_matrix_hash(query_encoded),
                "encoded_names_sha256": _hash_value(names),
                "encoded_width": int(fit_encoded.shape[1]),
                "raw_width": int(fit_raw.shape[1]),
                "baseline_fit_raw_matrix_sha256": audit["fit_raw_matrix_sha256"],
                "baseline_query_raw_matrix_sha256": audit["query_raw_matrix_sha256"],
                "baseline_fit_encoded_matrix_sha256": audit[
                    "fit_encoded_matrix_sha256"
                ],
                "baseline_query_encoded_matrix_sha256": audit[
                    "query_encoded_matrix_sha256"
                ],
                "model_parameter_diff": model_diff,
                "fit_query_cluster_overlap_count": audit[
                    "fit_query_cluster_overlap_count"
                ],
                "max_reference_donor_overlap_count": audit[
                    "max_reference_donor_overlap_count"
                ],
                "saved_query_raw_matrix_reused": True,
                "preprocessor_fit": False,
                "estimator_fit": False,
            }
        )
    if (
        len(contexts) != 4072
        or len({row["observation_id"] for row in contexts}) != 4072
        or len(folds) != 5
        or any(row["raw_width"] != 34 for row in folds)
        or [row["encoded_width"] for row in folds] != [387, 374, 381, 380, 383]
        or any(
            row["fit_query_cluster_overlap_count"] != 0
            or row["max_reference_donor_overlap_count"] != 0
            for row in folds
        )
    ):
        raise ValueError("d1_prefit_fold_or_matrix_parity_failed")
    if set(baseline_by_id) != {row["observation_id"] for row in contexts}:
        raise ValueError("d1_prefit_query_context_ids_mismatch")
    for context in contexts:
        control_row = baseline_by_id[context["observation_id"]]
        if int(control_row["fold"]) != int(context["fold"]) or any(
            not _context_value_matches(
                field, control_row.get(field), context.get(field)
            )
            for field in ("city", "area_m2", "bedrooms", "project_id")
        ):
            raise ValueError(
                f"d1_prefit_context_parity_mismatch:{context['observation_id']}"
            )
        if str(control_row.get("fallback_level")) != context[
            "reference_fallback_level"
        ] or int(control_row.get("support_cluster_count") or 0) != int(
            context["reference_support_cluster_count"] or 0
        ):
            raise ValueError(
                f"d1_prefit_reference_context_parity_mismatch:{context['observation_id']}"
            )
    context_path = output_dir / "candidate_query_context.jsonl"
    _write_jsonl(context_path, contexts)
    evidence = {
        "schema_version": "avm.r2-d1-l1log-objective-prefit-evidence.v1",
        "status": "PASS_PREFIT_ONLY_REVIEW_REQUIRED",
        "experiment_id": protocol["experiment_id"],
        "source_snapshot_path": snapshot_path.relative_to(root).as_posix(),
        "source_snapshot_sha256": _sha256_file(snapshot_path),
        "protocol_path": PROTOCOL_REL.as_posix(),
        "protocol_sha256": _sha256_file(root / PROTOCOL_REL),
        "rationale_path": RATIONALE_REL.as_posix(),
        "rationale_sha256": _sha256_file(root / RATIONALE_REL),
        "analysis_plan_path": ANALYSIS_PLAN_REL.as_posix(),
        "analysis_plan_sha256": _sha256_file(root / ANALYSIS_PLAN_REL),
        "input_pins": snapshot["input_pins"],
        "input_pins_sha256": snapshot["input_pins_sha256"],
        "runtime_environment": c1._runtime_environment(root),
        "anchor_sha256": _sha256_file(root / protocol["control"]["anchor_path"]),
        "phase2b_oof_sha256": _sha256_file(
            root / protocol["control"]["phase2b_oof_path"]
        ),
        "phase2b_fold_audit_sha256": _sha256_file(
            root / protocol["control"]["phase2b_fold_audit_path"]
        ),
        "phase2b_fold_states_sha256": _sha256_file(
            root / protocol["control"]["phase2b_fold_states_path"]
        ),
        "fold_manifest_sha256": split.sha256,
        "train_rows": 4072,
        "train_clusters": 3921,
        "train_ids_sha256": c1.TRAIN_IDS_SHA256,
        "base_logical_slots": 34,
        "candidate_logical_slots": 34,
        "baseline_model_config": baseline_model_config,
        "candidate_model_config": candidate_model_config,
        "model_config_diff": _model_config_diff(
            baseline_model_config, candidate_model_config
        ),
        "model_config_sha256": _hash_value(candidate_model_config),
        "folds": folds,
        "candidate_preprocessor_fit_count": 0,
        "candidate_estimator_fit_count": 0,
        "fit_count": 0,
        "query_context_rows": len(contexts),
        "query_context_path": context_path.relative_to(root).as_posix(),
        "query_context_sha256": _sha256_file(context_path),
        "query_target_fields_present": False,
        "query_source_opened": False,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "heldout_targets_opened": False,
        "train_label_scope": (
            "train labels are available for outer-fit estimators; query labels "
            "are joined for scoring only after all OOF predictions are frozen"
        ),
    }
    _write_json(output_dir / "prefit_evidence.json", evidence)
    return evidence


def _verify_fit_gate(path: Path, expected: dict[str, str]) -> dict[str, Any]:
    gate = _read_json(path)
    if gate.get("status") != "PASS":
        raise ValueError("d1_reviewer_or_root_gate_not_pass")
    for key, value in expected.items():
        if gate.get(key) != value:
            raise ValueError(f"d1_gate_pin_mismatch:{key}")
    return gate


def fit_candidate(
    root: Path,
    *,
    snapshot_path: Path,
    evidence_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError("d1_candidate_attempt_already_exists")
    snapshot = _verify_snapshot(root, snapshot_path)
    evidence = _read_json(evidence_path)
    evidence_sha = _sha256_file(evidence_path)
    snapshot_sha = _sha256_file(snapshot_path)
    protocol_sha = _sha256_file(root / PROTOCOL_REL)
    expected_gate = {
        "prefit_evidence_sha256": evidence_sha,
        "source_snapshot_sha256": snapshot_sha,
        "protocol_sha256": protocol_sha,
    }
    reviewer_gate_sha = _sha256_file(reviewer_gate_path)
    root_gate_sha = _sha256_file(root_gate_path)
    _verify_fit_gate(reviewer_gate_path, expected_gate)
    root_gate = _verify_fit_gate(root_gate_path, expected_gate)
    if root_gate.get("independent_reviewer_gate_sha256") != _sha256_file(
        reviewer_gate_path
    ):
        raise ValueError("d1_root_gate_reviewer_link_mismatch")
    if (
        evidence.get("status") != "PASS_PREFIT_ONLY_REVIEW_REQUIRED"
        or evidence.get("fit_count") != 0
        or evidence.get("candidate_preprocessor_fit_count") != 0
        or evidence.get("candidate_estimator_fit_count") != 0
        or evidence.get("source_snapshot_sha256") != snapshot_sha
        or evidence.get("protocol_sha256") != protocol_sha
        or evidence.get("model_config_diff")
        != {"objective": ["regression", "regression_l1"]}
    ):
        raise ValueError("d1_prefit_evidence_not_pass")
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    _verify_protocol_inputs(root, protocol)
    anchor, labels, rows_by_id, loaded, _ = _load_fold_inputs(root)
    split, states, baseline_audit, baseline_by_id = loaded
    base_contract = feature_contract(anchor.payload)
    context_path = root / evidence["query_context_path"]
    if _sha256_file(context_path) != evidence["query_context_sha256"]:
        raise ValueError("d1_query_context_pin_mismatch")
    query_context = {row["observation_id"]: row for row in _read_jsonl(context_path)}
    if len(query_context) != 4072:
        raise ValueError("d1_query_context_coverage_mismatch")
    output_dir.mkdir(parents=True, exist_ok=False)
    output_dir = output_dir.resolve()
    predictions_by_id: dict[str, dict[str, Any]] = {}
    fold_audit = []
    fitted_pipelines: dict[str, Pipeline] = {}
    query_raw_by_fold = {}
    fit_seconds_total = 0.0
    candidate_config = dict(model_config(anchor.payload))
    candidate_config["objective"] = "regression_l1"
    for spec in split.payload["folds"]:
        snapshot = _verify_snapshot(root, snapshot_path)
        if (
            _sha256_file(evidence_path) != evidence_sha
            or _sha256_file(context_path) != evidence["query_context_sha256"]
            or c1._base_pins(root) != snapshot["input_pins"]
        ):
            raise ValueError("d1_source_or_evidence_changed_before_fold")
        _verify_fit_gate(reviewer_gate_path, expected_gate)
        current_root_gate = _verify_fit_gate(root_gate_path, expected_gate)
        if (
            _sha256_file(reviewer_gate_path) != reviewer_gate_sha
            or _sha256_file(root_gate_path) != root_gate_sha
            or current_root_gate.get("independent_reviewer_gate_sha256")
            != reviewer_gate_sha
        ):
            raise ValueError("d1_root_gate_reviewer_link_changed_before_fold")
        fold = int(spec["fold"])
        approved_fold = evidence["folds"][fold]
        baseline_fold = baseline_audit[fold]
        saved_state = states[str(fold)]
        fit_ids, query_ids, fit_rows, _, fit_raw, query_raw = _fold_scope(
            anchor=anchor,
            labels=labels,
            rows_by_id=rows_by_id,
            spec=spec,
            saved_state=saved_state,
            audit=baseline_fold,
            expected_contract=base_contract,
        )
        if (
            _sha_ids(fit_ids) != approved_fold["fit_ids_sha256"]
            or _sha_ids(query_ids) != approved_fold["query_ids_sha256"]
            or historical_matrix_hash(fit_raw) != approved_fold["fit_raw_matrix_sha256"]
            or historical_matrix_hash(query_raw)
            != approved_fold["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"d1_prefit_raw_scope_changed_before_fit:{fold}")
        control_pipeline = saved_state["pipeline"]
        fit_encoded, query_encoded, names = _encoded_scope(
            saved_pipeline=control_pipeline,
            fit_raw=fit_raw,
            query_raw=query_raw,
            audit=baseline_fold,
        )
        if (
            historical_matrix_hash(fit_encoded)
            != approved_fold["fit_encoded_matrix_sha256"]
            or historical_matrix_hash(query_encoded)
            != approved_fold["query_encoded_matrix_sha256"]
            or _hash_value(names) != approved_fold["encoded_names_sha256"]
        ):
            raise ValueError(f"d1_prefit_encoded_scope_changed_before_fit:{fold}")
        candidate_estimator = registered_l1_estimator(
            control_pipeline.named_steps["model"]
        )
        model_diff = _model_config_diff(
            control_pipeline.named_steps["model"].get_params(deep=True),
            candidate_estimator.get_params(deep=True),
        )
        if model_diff != {"objective": ("regression", "regression_l1")}:
            raise ValueError(f"d1_estimator_parameter_diff_invalid:{fold}")
        pipeline = Pipeline(
            [
                (
                    "preprocess",
                    copy.deepcopy(control_pipeline.named_steps["preprocess"]),
                ),
                ("model", candidate_estimator),
            ]
        )
        checkpoint = output_dir / f"fold_{fold}_fit_started.json"
        _write_json(
            checkpoint,
            {
                "status": "ESTIMATOR_FIT_STARTED",
                "fold": fold,
                "prefit_evidence_sha256": evidence_sha,
                "reviewer_gate_sha256": _sha256_file(reviewer_gate_path),
                "root_gate_sha256": _sha256_file(root_gate_path),
                "source_snapshot_sha256": snapshot_sha,
                "protocol_sha256": protocol_sha,
                "fit_raw_matrix_sha256": historical_matrix_hash(fit_raw),
                "query_raw_matrix_sha256": historical_matrix_hash(query_raw),
                "fit_encoded_matrix_sha256": historical_matrix_hash(fit_encoded),
                "query_encoded_matrix_sha256": historical_matrix_hash(query_encoded),
            },
        )
        y_fit = np.log([float(row["asking_price_vnd"]) for row in fit_rows])
        fit_started = time.perf_counter()
        pipeline.named_steps["model"].fit(fit_encoded, y_fit)
        fit_seconds = time.perf_counter() - fit_started
        fit_seconds_total += fit_seconds
        with np.errstate(over="ignore", invalid="ignore"):
            query_prediction = np.exp(
                pipeline.named_steps["model"].predict(query_encoded)
            )
        if (
            not np.isfinite(query_prediction).all()
            or (query_prediction <= 0).any()
            or len(query_prediction) != len(query_ids)
        ):
            raise ValueError(f"d1_prediction_guard_failed:{fold}")
        for observation_id, value in zip(query_ids, query_prediction, strict=True):
            predictions_by_id[observation_id] = {
                "observation_id": observation_id,
                "fold": fold,
                "prediction_vnd": float(value),
            }
        model = pipeline.named_steps["model"]
        booster = model.booster_
        split_importance = booster.feature_importance(importance_type="split")
        gain_importance = booster.feature_importance(importance_type="gain")
        tree_info = booster.dump_model()["tree_info"]
        leaf_counts = [
            sum(1 for node in _tree_leaves(tree["tree_structure"]))
            for tree in tree_info
        ]
        fitted_pipelines[str(fold)] = pipeline
        query_raw_by_fold[str(fold)] = query_raw
        fold_audit.append(
            {
                "fold": fold,
                "fit_rows": len(fit_ids),
                "query_rows": len(query_ids),
                "fit_ids_sha256": _sha_ids(fit_ids),
                "query_ids_sha256": _sha_ids(query_ids),
                "fit_cluster_count": len(
                    {str(row["property_cluster_id"]) for row in fit_rows}
                ),
                "query_cluster_count": len(
                    {str(rows_by_id[key]["property_cluster_id"]) for key in query_ids}
                ),
                "fit_cluster_ids_sha256": _sha_ids(
                    {str(row["property_cluster_id"]) for row in fit_rows}
                ),
                "query_cluster_ids_sha256": _sha_ids(
                    {str(rows_by_id[key]["property_cluster_id"]) for key in query_ids}
                ),
                "fit_query_cluster_overlap_count": baseline_fold[
                    "fit_query_cluster_overlap_count"
                ],
                "max_reference_donor_overlap_count": baseline_fold[
                    "max_reference_donor_overlap_count"
                ],
                "fit_raw_matrix_sha256": historical_matrix_hash(fit_raw),
                "query_raw_matrix_sha256": historical_matrix_hash(query_raw),
                "fit_encoded_matrix_sha256": historical_matrix_hash(fit_encoded),
                "query_encoded_matrix_sha256": historical_matrix_hash(query_encoded),
                "encoded_feature_names_sha256": _hash_value(names),
                "encoded_width": int(fit_encoded.shape[1]),
                "model_parameter_diff": model_diff,
                "candidate_model_config": candidate_config,
                "estimator_fit_seconds": fit_seconds,
                "tree_count": len(tree_info),
                "leaf_count_total": sum(leaf_counts),
                "leaf_count_mean": (
                    float(np.mean(leaf_counts)) if leaf_counts else 0.0
                ),
                "leaf_count_max": max(leaf_counts, default=0),
                "feature_usage": {
                    name: {
                        "split_count": int(split_importance[index]),
                        "gain_importance": float(gain_importance[index]),
                    }
                    for index, name in enumerate(names)
                },
                "estimator_fit_completed": True,
            }
        )
        _write_json(
            output_dir / f"fold_{fold}_fit_complete.json",
            {
                "status": "ESTIMATOR_FIT_COMPLETE",
                "fold": fold,
                "estimator_fit_completed": True,
                "estimator_fit_seconds": fit_seconds,
            },
        )
    if len(predictions_by_id) != 4072 or set(predictions_by_id) != set(baseline_by_id):
        raise ValueError("d1_oof_coverage_mismatch")
    states_path = output_dir / "candidate_fold_states.joblib"
    joblib.dump(
        {
            fold: {
                "pipeline": pipeline,
                "query_raw_matrix": query_raw_by_fold[fold],
                "query_ids": [
                    key
                    for key, row in predictions_by_id.items()
                    if row["fold"] == int(fold)
                ],
                "encoded_names": list(
                    map(
                        str,
                        pipeline.named_steps["preprocess"].get_feature_names_out(),
                    )
                ),
            }
            for fold, pipeline in fitted_pipelines.items()
        },
        states_path,
    )
    saved_states = joblib.load(states_path)
    replay_rows = []
    for fold, saved in saved_states.items():
        replay_prediction = np.exp(saved["pipeline"].predict(saved["query_raw_matrix"]))
        for observation_id, prediction in zip(
            saved["query_ids"], replay_prediction, strict=True
        ):
            original = predictions_by_id[observation_id]["prediction_vnd"]
            replay_rows.append(
                {
                    "observation_id": observation_id,
                    "fold": int(fold),
                    "prediction_vnd": float(prediction),
                }
            )
            if float(prediction) != original:
                raise ValueError(f"d1_saved_pipeline_replay_mismatch:{observation_id}")
    canonical_replay = _json_bytes(
        sorted(replay_rows, key=lambda row: row["observation_id"])
    )
    replay_path = output_dir / "prediction_replay_v1.json"
    replay = {
        "schema_version": "avm.r2-d1-prediction-replay.v1",
        "status": "SAVED_PIPELINE_REPLAY_COMPLETE",
        "fit_count": 0,
        "preprocessor_fit_count": 0,
        "prediction_rows": len(replay_rows),
        "unique_ids": len({row["observation_id"] for row in replay_rows}),
        "exact_all_predictions_match": True,
        "max_abs_prediction_delta_vnd": 0.0,
        "replayed_predictions_sha256": hashlib.sha256(canonical_replay).hexdigest(),
        "candidate_fold_states_sha256": _sha256_file(states_path),
    }
    _write_json(replay_path, replay)
    context_by_id = {
        row["observation_id"]: row
        for row in _read_jsonl(root / evidence["query_context_path"])
    }
    candidate_rows = []
    for observation_id, prediction in predictions_by_id.items():
        control_row = baseline_by_id[observation_id]
        context = context_by_id[observation_id]
        for field in ("city", "area_m2", "bedrooms", "project_id"):
            if not _context_value_matches(
                field, control_row.get(field), context.get(field)
            ):
                raise ValueError(
                    f"d1_postfreeze_context_mismatch:{field}:{observation_id}"
                )
        if (
            float(control_row["target_vnd"]) != float(labels.labels[observation_id])
            or int(control_row["fold"]) != int(prediction["fold"])
            or context_by_id[observation_id]["fold"] != int(prediction["fold"])
        ):
            raise ValueError(f"d1_postfreeze_control_join_mismatch:{observation_id}")
        candidate_rows.append(
            {
                **control_row,
                **context,
                **prediction,
                "asking_price_vnd": float(control_row["target_vnd"]),
                "reference_fallback_level": context["reference_fallback_level"],
                "reference_support_cluster_count": context[
                    "reference_support_cluster_count"
                ],
            }
        )
    candidate_rows.sort(key=lambda row: row["observation_id"])
    predictions_path = output_dir / "candidate_oof_predictions.jsonl"
    audit_path = output_dir / "fold_audit.json"
    _write_jsonl(predictions_path, candidate_rows)
    _write_json(audit_path, {"folds": fold_audit})
    control = protocol["control"]
    manifest = {
        "schema_version": "avm.r2-d1-l1log-objective-run-manifest.v1",
        "status": "CANDIDATE_TRAIN_OOF_COMPLETE_METRICS_PENDING_INDEPENDENT_ANALYSIS",
        "experiment_id": protocol["experiment_id"],
        "prefit_evidence_path": evidence_path.relative_to(root).as_posix(),
        "prefit_evidence_sha256": evidence_sha,
        "reviewer_gate_sha256": _sha256_file(reviewer_gate_path),
        "root_gate_sha256": _sha256_file(root_gate_path),
        "source_snapshot_path": snapshot_path.relative_to(root).as_posix(),
        "source_snapshot_sha256": snapshot_sha,
        "protocol_path": PROTOCOL_REL.as_posix(),
        "protocol_sha256": protocol_sha,
        "rationale_sha256": _sha256_file(root / RATIONALE_REL),
        "analysis_plan_sha256": _sha256_file(root / ANALYSIS_PLAN_REL),
        "train_rows": 4072,
        "prediction_rows": len(candidate_rows),
        "fit_count": 5,
        "total_estimator_fit_seconds": fit_seconds_total,
        "candidate_model_config": candidate_config,
        "model_config_diff": _model_config_diff(
            model_config(anchor.payload), candidate_config
        ),
        "model_config_sha256": _hash_value(candidate_config),
        "base_logical_slots": 34,
        "candidate_logical_slots": 34,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "query_source_opened": False,
        "runtime_environment": c1._runtime_environment(root),
        "fold_manifest_sha256": split.sha256,
        "phase2b_oof_path": control["phase2b_oof_path"],
        "phase2b_oof_sha256": _sha256_file(root / control["phase2b_oof_path"]),
        "phase2b_fold_audit_path": control["phase2b_fold_audit_path"],
        "phase2b_fold_audit_sha256": _sha256_file(
            root / control["phase2b_fold_audit_path"]
        ),
        "phase2b_fold_states_path": control["phase2b_fold_states_path"],
        "phase2b_fold_states_sha256": _sha256_file(
            root / control["phase2b_fold_states_path"]
        ),
        "candidate_oof_predictions_path": predictions_path.relative_to(root).as_posix(),
        "candidate_oof_predictions_sha256": _sha256_file(predictions_path),
        "fold_audit_path": audit_path.relative_to(root).as_posix(),
        "fold_audit_sha256": _sha256_file(audit_path),
        "candidate_fold_states_path": states_path.relative_to(root).as_posix(),
        "candidate_fold_states_sha256": _sha256_file(states_path),
        "prediction_replay_path": replay_path.relative_to(root).as_posix(),
        "prediction_replay_sha256": _sha256_file(replay_path),
        "replayed_predictions_sha256": replay["replayed_predictions_sha256"],
        "source_validation_path": c1.R2_0_SOURCE_VALIDATION.as_posix(),
        "source_validation_sha256": _sha256_file(root / c1.R2_0_SOURCE_VALIDATION),
        "train_target_join": (
            "labels decoded within train-only fit scope; paired scoring targets "
            "attached only after all five OOF predictions are generated"
        ),
    }
    _write_json(output_dir / "manifest.json", manifest)
    manifest["manifest_sha256"] = _sha256_file(output_dir / "manifest.json")
    return manifest


def _tree_leaves(node: dict[str, Any]) -> list[dict[str, Any]]:
    if "leaf_index" in node:
        return [node]
    return [
        leaf
        for child in ("left_child", "right_child")
        if child in node
        for leaf in _tree_leaves(node[child])
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("snapshot", "preflight", "fit"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--reviewer-gate", type=Path)
    parser.add_argument("--root-gate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "snapshot":
        result = capture_snapshot(root)
    elif args.mode == "preflight":
        if args.snapshot is None or args.output is None:
            parser.error("preflight requires --snapshot and --output")
        result = preflight(root, args.snapshot, args.output)
    else:
        required = (
            args.snapshot,
            args.evidence,
            args.reviewer_gate,
            args.root_gate,
            args.output,
        )
        if any(value is None for value in required):
            parser.error(
                "fit requires snapshot/evidence/reviewer-gate/root-gate/output"
            )
        result = fit_candidate(
            root,
            snapshot_path=args.snapshot.resolve(),
            evidence_path=args.evidence.resolve(),
            reviewer_gate_path=args.reviewer_gate.resolve(),
            root_gate_path=args.root_gate.resolve(),
            output_dir=args.output.resolve(),
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
