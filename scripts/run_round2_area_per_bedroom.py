"""Immutable-snapshot preflight for the R2 A1 area/recorded-bedroom feature."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.data.lineage import load_anchor, verify_anchor
from avm.diagnostics.phase2d_data import TARGET_FIELD_ALIASES, load_training_labels
from avm.experiments.round2_area_per_bedroom import (
    FEATURE_NAME,
    append_feature,
    candidate_contract,
    coverage_summary,
)
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import (
    build_scope_matrices,
    historical_matrix_hash,
)
from avm.modeling.models import model_config
from avm.modeling.preprocessing import (
    build_historical_preprocessor,
    fit_transform_scope,
)
from avm.modeling.splits import load_split_manifest
from scripts import run_round2_relative_donor_iqr as c1

RUN_REL = Path(
    "reports/avm/autonomous_research_round2/run_20261012/branch_A/"
    "a1_recorded_area_per_recorded_bedroom"
)
PROTOCOL_REL = Path(
    "configs/protocols/round2_a1_recorded_area_per_recorded_bedroom_v1.toml"
)
RATIONALE_REL = RUN_REL / "research_rationale_record.json"
ANALYSIS_PLAN_REL = RUN_REL / "analysis_plan_v1.json"
VALIDATION_REL = RUN_REL / "validation_receipt_v1.json"
RANK_REL = Path(
    "reports/avm/autonomous_research_round2/run_20261012/planning/branch_a_rank_v2.json"
)
C1_SNAPSHOT = c1.RUN_REL / "source_snapshot_v7/snapshot_manifest.json"
C1_PREFIT = c1.RUN_REL / "preflight_attempt_006/prefit_evidence.json"
C1_MANIFEST = c1.RUN_REL / "candidate_attempt_001/manifest.json"
FOLD_STATES = c1.PHASE2B / "fold_states.joblib"
SOURCE_FILES = (
    PROTOCOL_REL,
    RATIONALE_REL,
    ANALYSIS_PLAN_REL,
    VALIDATION_REL,
    RANK_REL,
    Path("scripts/run_round2_area_per_bedroom.py"),
    Path("src/avm/experiments/round2_area_per_bedroom.py"),
    Path("tests/test_round2_area_per_bedroom.py"),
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
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_protocol(root: Path, protocol: dict[str, Any]) -> None:
    if (
        protocol.get("analysis_plan_path") != ANALYSIS_PLAN_REL.as_posix()
        or _sha256_file(root / ANALYSIS_PLAN_REL)
        != protocol.get("analysis_plan_sha256")
        or _sha256_file(root / ANALYSIS_PLAN_REL)
        != "e8738a1e1c6b129763516616045e73e2e0f1f29cc99278e2fcc22d75b23f77fd"
    ):
        raise ValueError("a1_analysis_plan_pin_mismatch")
    expected = {
        "anchor_sha256": root / protocol["source_control"]["anchor_path"],
        "cache_sha256": root / protocol["source_control"]["cache_path"],
        "cache_manifest_sha256": root
        / protocol["source_control"]["cache_manifest_path"],
        "control_oof_sha256": root / protocol["source_control"]["control_oof_path"],
        "control_fold_audit_sha256": root
        / protocol["source_control"]["control_fold_audit_path"],
        "control_fold_states_sha256": root / FOLD_STATES,
        "control_manifest_sha256": root
        / "reports/avm/phase2_research_basis/run_20261011/oof/manifest.json",
        "fold_manifest_sha256": root / "configs/anchors/corrected_t00_20261010.toml",
        "c1_source_snapshot_sha256": root / C1_SNAPSHOT,
        "c1_prefit_evidence_sha256": root / C1_PREFIT,
        "c1_candidate_manifest_sha256": root / C1_MANIFEST,
    }
    for field, path in expected.items():
        if field == "fold_manifest_sha256":
            actual = c1.FOLD_MANIFEST_SHA256
        else:
            actual = _sha256_file(path)
        if protocol["source_control"].get(field) != actual:
            raise ValueError(f"a1_protocol_source_pin_mismatch:{field}")


def capture_snapshot(root: Path) -> dict[str, Any]:
    destination = root / RUN_REL / "source_snapshot_v1"
    manifest_path = destination / "snapshot_manifest.json"
    if destination.exists():
        raise FileExistsError("a1_source_snapshot_already_exists")
    c1_manifest = c1._verify_snapshot(root, root / C1_SNAPSHOT)
    input_pins = c1._base_pins(root)
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    _validate_protocol(root, protocol)
    files = []
    for relative in SOURCE_FILES:
        source = (root / relative).resolve()
        if not source.is_relative_to(root.resolve()) or not source.is_file():
            raise ValueError(f"a1_snapshot_source_invalid:{relative.as_posix()}")
        snapshot_path = destination / "files" / relative
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, snapshot_path)
        digest = _sha256_file(source)
        if _sha256_file(snapshot_path) != digest:
            raise ValueError(f"a1_snapshot_copy_hash_mismatch:{relative.as_posix()}")
        files.append(
            {
                "source_path": relative.as_posix(),
                "sha256": digest,
                "snapshot_path": snapshot_path.relative_to(root).as_posix(),
                "snapshot_sha256": _sha256_file(snapshot_path),
            }
        )
    manifest = {
        "schema_version": "avm.autonomous-research.round2-a1-source-snapshot.v1",
        "status": "IMMUTABLE_PREFIT_SOURCE_SNAPSHOT",
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "source_revision": c1_manifest["source_revision"],
        "runtime_environment": c1._runtime_environment(root),
        "file_count": len(files),
        "files": files,
        "c1_source_snapshot_path": C1_SNAPSHOT.as_posix(),
        "c1_source_snapshot_sha256": _sha256_file(root / C1_SNAPSHOT),
        "c1_prefit_evidence_path": C1_PREFIT.as_posix(),
        "c1_prefit_evidence_sha256": _sha256_file(root / C1_PREFIT),
        "c1_candidate_manifest_path": C1_MANIFEST.as_posix(),
        "c1_candidate_manifest_sha256": _sha256_file(root / C1_MANIFEST),
        "input_pins": input_pins,
    }
    _write_json(manifest_path, manifest)
    return manifest


def _verify_snapshot(root: Path, snapshot_path: Path) -> dict[str, Any]:
    manifest = _read_json(snapshot_path)
    if manifest.get("status") != "IMMUTABLE_PREFIT_SOURCE_SNAPSHOT":
        raise ValueError("a1_source_snapshot_status_invalid")
    for item in manifest["files"]:
        live = root / item["source_path"]
        saved = root / item["snapshot_path"]
        if (
            _sha256_file(live) != item["sha256"]
            or _sha256_file(saved) != item["snapshot_sha256"]
            or item["sha256"] != item["snapshot_sha256"]
        ):
            raise ValueError(f"a1_source_snapshot_pin_mismatch:{item['source_path']}")
    if c1._runtime_environment(root) != manifest["runtime_environment"]:
        raise ValueError("a1_runtime_environment_changed_since_snapshot")
    c1._verify_snapshot(root, root / C1_SNAPSHOT)
    if (
        _sha256_file(root / C1_SNAPSHOT) != manifest["c1_source_snapshot_sha256"]
        or _sha256_file(root / C1_PREFIT) != manifest["c1_prefit_evidence_sha256"]
        or _sha256_file(root / C1_MANIFEST) != manifest["c1_candidate_manifest_sha256"]
    ):
        raise ValueError("a1_c1_source_or_candidate_pin_mismatch")
    if c1._base_pins(root) != manifest["input_pins"]:
        raise ValueError("a1_source_input_pins_changed_since_snapshot")
    return manifest


def _candidate_encoded_parity(
    candidate: Any,
    candidate_names: list[str],
    base: Any,
    base_names: list[str],
    *,
    numeric_index: int,
) -> dict[str, Any]:
    # Reuse the independently tested C1 slot/name alignment guard, unchanged.
    return c1._assert_base_encoded_parity(
        candidate,
        candidate_names,
        base,
        base_names,
        numeric_index=numeric_index,
    )


def preflight(root: Path, snapshot_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError("a1_preflight_attempt_already_exists")
    snapshot = _verify_snapshot(root, snapshot_path)
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    _validate_protocol(root, protocol)
    if protocol.get("status") != "FROZEN_PREFIT_REVIEW_REQUIRED":
        raise ValueError("a1_protocol_not_frozen")
    if protocol.get(
        "experiment_id"
    ) != "R2-A1-recorded-area-per-recorded-bedroom-v1" or _sha256_file(
        root / RATIONALE_REL
    ) != next(
        item["sha256"]
        for item in snapshot["files"]
        if item["source_path"] == RATIONALE_REL.as_posix()
    ):
        raise ValueError("a1_protocol_or_rationale_identity_invalid")
    anchor_path = root / protocol["source_control"]["anchor_path"]
    anchor = load_anchor(anchor_path, repo_root=root)
    verification = verify_anchor(anchor, required_scope="metadata")
    c1._assert_anchor_metadata_verified(anchor, verification)
    labels = load_training_labels(root)
    if (
        labels.decoded_target_count != 4072
        or labels.observation_ids_sha256 != c1.TRAIN_IDS_SHA256
        or labels.query_source_opened
    ):
        raise ValueError("a1_train_label_scope_invalid")
    rows_by_id = c1._load_train_cache(root)
    if set(rows_by_id) != set(labels.labels):
        raise ValueError("a1_cache_train_label_ids_mismatch")
    if set(rows_by_id) != set(c1._load_control(root)[2]):
        raise ValueError("a1_cache_control_oof_ids_mismatch")
    rows = [rows_by_id[key] for key in sorted(rows_by_id)]
    coverage = coverage_summary(rows)
    expected_coverage = {
        "rows": 4072,
        "eligible": 3675,
        "area_positive": 4072,
        "bedroom_known": 3679,
        "bedroom_zero": 4,
    }
    if coverage != expected_coverage:
        raise ValueError(f"a1_feature_coverage_mismatch:{coverage}")
    cluster_count = len({str(row["property_cluster_id"]) for row in rows})
    if cluster_count != 3921:
        raise ValueError("a1_train_cluster_count_mismatch")

    control_audit, control_folds, control_by_id = c1._load_control(root)
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"),
        expected_sha256=c1.FOLD_MANIFEST_SHA256,
    )
    if len(split.payload["folds"]) != 5:
        raise ValueError("a1_outer_fold_count_mismatch")
    base_contract = feature_contract(anchor.payload)
    candidate_feature_contract = candidate_contract(base_contract)
    if len(base_contract.logical_order) != 34:
        raise ValueError("a1_base_logical_width_not_34")
    if (
        base_contract.logical_order.index("project_cluster_count_log1p") != 3
        or protocol["source_control"]["project_support_context_slot"]
        != "project_cluster_count_log1p"
        or protocol["source_control"]["project_support_context_logical_index"] != 3
    ):
        raise ValueError("a1_project_support_context_slot_mismatch")
    fold_states = joblib.load(root / FOLD_STATES)
    output_dir.mkdir(parents=True, exist_ok=False)
    fold_results = []
    query_feature_rows = []
    for spec in split.payload["folds"]:
        fold = int(spec["fold"])
        fit_ids = list(map(str, spec["fit_ids"]))
        query_ids = list(map(str, spec["oof_ids"]))
        locked = control_folds[fold]
        if (
            len(fit_ids) != int(locked["fit_observation_count"])
            or len(query_ids) != int(locked["query_observation_count"])
            or c1._canonical_ids_sha256(fit_ids) != locked["fit_observation_ids_sha256"]
            or c1._canonical_ids_sha256(query_ids)
            != locked["query_observation_ids_sha256"]
        ):
            raise ValueError(f"a1_frozen_fold_ids_mismatch:{fold}")
        if int(locked.get("max_reference_donor_overlap_count", -1)) != 0:
            raise ValueError(f"a1_reference_donor_overlap_detected:{fold}")
        fit_rows = []
        for observation_id in fit_ids:
            row = dict(rows_by_id[observation_id])
            row["asking_price_vnd"] = float(labels.labels[observation_id])
            fit_rows.append(row)
        query_rows = [c1._without_targets(rows_by_id[key]) for key in query_ids]
        if any(set(TARGET_FIELD_ALIASES) & row.keys() for row in query_rows):
            raise ValueError(f"a1_query_target_present:{fold}")
        scope = build_scope_matrices(fit_rows, query_rows, anchor=anchor)
        if (
            historical_matrix_hash(scope.fit.matrix) != locked["fit_raw_matrix_sha256"]
            or historical_matrix_hash(scope.query.matrix)
            != locked["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"a1_base_raw_parity_failed:{fold}")
        candidate_fit = append_feature(
            scope.fit, rows_by_id, candidate_feature_contract
        )
        candidate_query = append_feature(
            scope.query, rows_by_id, candidate_feature_contract
        )
        feature_index = len(base_contract.numeric_columns)
        fit_projection = c1._base_projection(candidate_fit.matrix, 34, feature_index)
        query_projection = c1._base_projection(
            candidate_query.matrix, 34, feature_index
        )
        if (
            historical_matrix_hash(fit_projection) != locked["fit_raw_matrix_sha256"]
            or historical_matrix_hash(query_projection)
            != locked["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"a1_candidate_raw_projection_mismatch:{fold}")

        control_state = fold_states[str(fold)]
        control_preprocessor = control_state["pipeline"].named_steps["preprocess"]
        base_encoded_fit = control_preprocessor.transform(scope.fit.matrix)
        base_encoded_query = control_preprocessor.transform(scope.query.matrix)
        candidate_preprocessor = build_historical_preprocessor(
            candidate_feature_contract
        )
        candidate_encoded_fit, candidate_encoded_query = fit_transform_scope(
            candidate_preprocessor, candidate_fit.matrix, candidate_query.matrix
        )
        candidate_names = list(map(str, candidate_preprocessor.get_feature_names_out()))
        base_names = list(map(str, control_preprocessor.get_feature_names_out()))
        fit_parity = _candidate_encoded_parity(
            candidate_encoded_fit,
            candidate_names,
            base_encoded_fit,
            base_names,
            numeric_index=feature_index,
        )
        query_parity = _candidate_encoded_parity(
            candidate_encoded_query,
            candidate_names,
            base_encoded_query,
            base_names,
            numeric_index=feature_index,
        )
        fold_coverage = {
            "fit": coverage_summary(fit_rows),
            "query": coverage_summary(query_rows),
        }
        encoded_name_hash = _hash_value(candidate_names)
        fold_results.append(
            {
                "fold": fold,
                "fit_rows": len(fit_ids),
                "query_rows": len(query_ids),
                "fit_ids_sha256": c1._canonical_ids_sha256(fit_ids),
                "query_ids_sha256": c1._canonical_ids_sha256(query_ids),
                "fit_cluster_count": len(
                    {str(row["property_cluster_id"]) for row in fit_rows}
                ),
                "query_cluster_count": len(
                    {str(row["property_cluster_id"]) for row in query_rows}
                ),
                "fit_cluster_ids_sha256": c1._canonical_ids_sha256(
                    {str(row["property_cluster_id"]) for row in fit_rows}
                ),
                "query_cluster_ids_sha256": c1._canonical_ids_sha256(
                    {str(row["property_cluster_id"]) for row in query_rows}
                ),
                "fit_query_cluster_overlap_count": scope.isolation["overlap_counts"][
                    "property_cluster_id"
                ],
                "fit_query_source_listing_overlap_count": scope.isolation[
                    "overlap_counts"
                ]["source_listing_id"],
                "max_reference_donor_overlap_count": int(
                    locked["max_reference_donor_overlap_count"]
                ),
                "query_clusters_excluded_from_reference": bool(
                    locked["query_clusters_excluded_from_model_preprocessor_reference"]
                ),
                "query_targets_present": False,
                "base_fit_raw_matrix_sha256": historical_matrix_hash(scope.fit.matrix),
                "base_query_raw_matrix_sha256": historical_matrix_hash(
                    scope.query.matrix
                ),
                "candidate_fit_raw_matrix_sha256": historical_matrix_hash(
                    candidate_fit.matrix
                ),
                "candidate_query_raw_matrix_sha256": historical_matrix_hash(
                    candidate_query.matrix
                ),
                "candidate_raw_projection_fit_sha256": historical_matrix_hash(
                    fit_projection
                ),
                "candidate_raw_projection_query_sha256": historical_matrix_hash(
                    query_projection
                ),
                "candidate_encoded_fit_matrix_sha256": historical_matrix_hash(
                    candidate_encoded_fit
                ),
                "candidate_encoded_query_matrix_sha256": historical_matrix_hash(
                    candidate_encoded_query
                ),
                "base_encoded_fit_matrix_sha256": historical_matrix_hash(
                    base_encoded_fit
                ),
                "base_encoded_query_matrix_sha256": historical_matrix_hash(
                    base_encoded_query
                ),
                "candidate_encoded_feature_names_sha256": encoded_name_hash,
                "base_encoded_feature_names_sha256": _hash_value(base_names),
                "candidate_encoded_projection_fit_sha256": fit_parity[
                    "candidate_encoded_projection_sha256"
                ],
                "candidate_encoded_projection_query_sha256": query_parity[
                    "candidate_encoded_projection_sha256"
                ],
                "feature_coverage": fold_coverage,
                "candidate_encoded_width": int(candidate_encoded_fit.shape[1]),
                "base_encoded_width": int(base_encoded_fit.shape[1]),
                "encoded_fit_base_projection_exact": fit_parity[
                    "base_encoded_projection_sha256"
                ]
                == fit_parity["candidate_encoded_projection_sha256"],
                "encoded_query_base_projection_exact": query_parity[
                    "base_encoded_projection_sha256"
                ]
                == query_parity["candidate_encoded_projection_sha256"],
                "removed_candidate_encoded_names": fit_parity[
                    "removed_candidate_encoded_names"
                ],
                "candidate_preprocessor_fit": True,
                "candidate_estimator_fit": False,
            }
        )
        for row_index, observation_id in enumerate(query_ids):
            raw_context = {
                name: scope.query.matrix[row_index, index]
                for index, name in enumerate(base_contract.logical_order)
            }
            project_value = str(raw_context["project_id"])
            if project_value == "UNKNOWN":
                project_support_status = "unknown"
            elif project_value == "RARE_PROJECT":
                project_support_status = "rare_or_unseen_in_fit"
            else:
                project_support_status = "supported_project"
            query_feature_rows.append(
                {
                    "observation_id": observation_id,
                    "fold": fold,
                    "feature_name": FEATURE_NAME,
                    "value": _json_number(
                        float(candidate_query.matrix[row_index, feature_index])
                    ),
                    "area_m2": _json_number(
                        _optional_number(rows_by_id[observation_id].get("area_m2"))
                    ),
                    "recorded_bedrooms": _json_number(
                        _optional_number(rows_by_id[observation_id].get("bedrooms"))
                    ),
                    "bedroom_state": _bedroom_state(
                        rows_by_id[observation_id].get("bedrooms")
                    ),
                    "city": str(raw_context["city"]),
                    "project_feature_value": project_value,
                    "project_support_status": project_support_status,
                    "project_cluster_count_log1p": _json_number(
                        _optional_number(raw_context["project_cluster_count_log1p"])
                    ),
                    "project_cluster_count": _decode_log1p_count(
                        raw_context["project_cluster_count_log1p"]
                    ),
                    "reference_fallback_level": str(
                        raw_context["reference_fallback_level"]
                    ),
                    "reference_support_clusters_log1p": _json_number(
                        _optional_number(
                            raw_context["reference_support_clusters_log1p"]
                        )
                    ),
                    "reference_support_cluster_count": _decode_log1p_count(
                        raw_context["reference_support_clusters_log1p"]
                    ),
                    "target_fields_present": [],
                }
            )
    if (
        len(query_feature_rows) != 4072
        or len({r["observation_id"] for r in query_feature_rows}) != 4072
    ):
        raise ValueError("a1_query_feature_oof_coverage_mismatch")
    if len(fold_results) != 5 or any(
        not row["encoded_fit_base_projection_exact"]
        or not row["encoded_query_base_projection_exact"]
        or row["candidate_encoded_width"] != row["base_encoded_width"] + 2
        for row in fold_results
    ):
        raise ValueError("a1_encoded_base_projection_parity_failed")
    _write_jsonl(output_dir / "candidate_query_features.jsonl", query_feature_rows)
    query_features_sha = _sha256_file(output_dir / "candidate_query_features.jsonl")
    evidence = {
        "schema_version": "avm.r2-a1-recorded-area-bedroom-prefit-evidence.v1",
        "status": "PASS_PREFIT_ONLY_REVIEW_REQUIRED",
        "experiment_id": protocol["experiment_id"],
        "source_snapshot_path": snapshot_path.relative_to(root).as_posix(),
        "source_snapshot_sha256": _sha256_file(snapshot_path),
        "protocol_path": PROTOCOL_REL.as_posix(),
        "protocol_sha256": _sha256_file(root / PROTOCOL_REL),
        "rationale_path": RATIONALE_REL.as_posix(),
        "rationale_sha256": _sha256_file(root / RATIONALE_REL),
        "input_pins_sha256": hashlib.sha256(
            _json_bytes(snapshot["input_pins"])
        ).hexdigest(),
        "train_rows": 4072,
        "train_clusters": 3921,
        "feature_coverage": coverage,
        "fold_manifest_sha256": split.sha256,
        "anchor_sha256": _sha256_file(anchor_path),
        "control_oof_sha256": _sha256_file(
            root / protocol["source_control"]["control_oof_path"]
        ),
        "control_fold_audit_sha256": _sha256_file(
            root / protocol["source_control"]["control_fold_audit_path"]
        ),
        "control_fold_states_sha256": _sha256_file(root / FOLD_STATES),
        "model_config": model_config(anchor.payload),
        "model_config_sha256": _hash_value(model_config(anchor.payload)),
        "runtime_environment": c1._runtime_environment(root),
        "input_pins": snapshot["input_pins"],
        "base_logical_slots": 34,
        "candidate_logical_slots": 35,
        "candidate_feature": FEATURE_NAME,
        "folds": fold_results,
        "candidate_preprocessor_fit_count": 5,
        "candidate_estimator_fit_count": 0,
        "fit_count": 0,
        "query_feature_rows": len(query_feature_rows),
        "query_features_path": (output_dir / "candidate_query_features.jsonl")
        .relative_to(root)
        .as_posix(),
        "query_features_sha256": query_features_sha,
        "query_source_opened": False,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "heldout_targets_opened": False,
        "heldout_label_scope": "validation/test target values unopened",
    }
    _write_json(output_dir / "prefit_evidence.json", evidence)
    return evidence


def _verify_fit_gate(path: Path, expected: dict[str, str]) -> dict[str, Any]:
    gate = _read_json(path)
    if gate.get("status") != "PASS":
        raise ValueError("a1_reviewer_or_root_gate_not_pass")
    for key, value in expected.items():
        if gate.get(key) != value:
            raise ValueError(f"a1_gate_pin_mismatch:{key}")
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
    """Run the one frozen five-fold candidate only after both hash-linked gates."""
    if output_dir.exists():
        raise FileExistsError("a1_candidate_attempt_already_exists")
    snapshot = _verify_snapshot(root, snapshot_path)
    evidence = _read_json(evidence_path)
    evidence_sha = _sha256_file(evidence_path)
    protocol_sha = _sha256_file(root / PROTOCOL_REL)
    snapshot_sha = _sha256_file(snapshot_path)
    expected_gate = {
        "prefit_evidence_sha256": evidence_sha,
        "source_snapshot_sha256": snapshot_sha,
        "protocol_sha256": protocol_sha,
    }
    _verify_fit_gate(reviewer_gate_path, expected_gate)
    root_gate = _verify_fit_gate(root_gate_path, expected_gate)
    if root_gate.get("independent_reviewer_gate_sha256") != _sha256_file(
        reviewer_gate_path
    ):
        raise ValueError("a1_root_gate_reviewer_link_mismatch")
    if (
        evidence.get("status") != "PASS_PREFIT_ONLY_REVIEW_REQUIRED"
        or evidence.get("fit_count") != 0
        or evidence.get("candidate_estimator_fit_count") != 0
        or evidence.get("candidate_preprocessor_fit_count") != 5
        or len(evidence.get("folds", [])) != 5
        or evidence.get("source_snapshot_sha256") != snapshot_sha
        or evidence.get("protocol_sha256") != protocol_sha
        or evidence.get("model_config_sha256")
        != _hash_value(
            model_config(
                load_anchor(
                    root / "configs/anchors/corrected_t00_20261010.toml",
                    repo_root=root,
                ).payload
            )
        )
    ):
        raise ValueError("a1_prefit_evidence_not_pass")
    # Confirm all current pins still equal the evidence captured before review.
    if c1._base_pins(root) != snapshot["input_pins"]:
        raise ValueError("a1_inputs_changed_after_prefit")
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    _validate_protocol(root, protocol)
    anchor = load_anchor(
        root / protocol["source_control"]["anchor_path"], repo_root=root
    )
    labels = load_training_labels(root)
    rows_by_id = c1._load_train_cache(root)
    control_audit, control_folds, control_by_id = c1._load_control(root)
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"), expected_sha256=c1.FOLD_MANIFEST_SHA256
    )
    base_contract = feature_contract(anchor.payload)
    extended_contract = candidate_contract(base_contract)
    fold_states = joblib.load(root / FOLD_STATES)
    query_features_path = root / evidence["query_features_path"]
    if _sha256_file(query_features_path) != evidence["query_features_sha256"]:
        raise ValueError("a1_query_features_pin_mismatch_before_fit")
    query_context = {
        row["observation_id"]: row
        for row in (
            json.loads(line)
            for line in query_features_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    if len(query_context) != 4072:
        raise ValueError("a1_query_features_id_coverage_mismatch_before_fit")
    output_dir.mkdir(parents=True, exist_ok=False)
    output_dir = output_dir.resolve()
    predictions = []
    fold_audit = []
    fitted_pipelines = {}
    fit_seconds_total = 0.0
    for spec in split.payload["folds"]:
        # Repeat authorization and source/runtime/data checks immediately before
        # rebuilding this fold's matrices and fitting its estimator.
        snapshot = _verify_snapshot(root, snapshot_path)
        if _sha256_file(evidence_path) != evidence_sha:
            raise ValueError("a1_prefit_evidence_changed_before_fold_fit")
        _verify_fit_gate(reviewer_gate_path, expected_gate)
        _verify_fit_gate(root_gate_path, expected_gate)
        if c1._base_pins(root) != snapshot["input_pins"]:
            raise ValueError("a1_input_pins_changed_before_fold_fit")

        fold = int(spec["fold"])
        approved_fold = evidence["folds"][fold]
        fit_ids = list(map(str, spec["fit_ids"]))
        query_ids = list(map(str, spec["oof_ids"]))
        locked = control_folds[fold]
        if (
            len(fit_ids) != int(locked["fit_observation_count"])
            or len(query_ids) != int(locked["query_observation_count"])
            or c1._canonical_ids_sha256(fit_ids) != locked["fit_observation_ids_sha256"]
            or c1._canonical_ids_sha256(query_ids)
            != locked["query_observation_ids_sha256"]
            or c1._canonical_ids_sha256(fit_ids) != approved_fold["fit_ids_sha256"]
            or c1._canonical_ids_sha256(query_ids) != approved_fold["query_ids_sha256"]
            or int(locked.get("max_reference_donor_overlap_count", -1)) != 0
        ):
            raise ValueError(f"a1_frozen_fold_ids_mismatch_before_fit:{fold}")
        fit_rows = []
        for observation_id in fit_ids:
            row = dict(rows_by_id[observation_id])
            row["asking_price_vnd"] = float(labels.labels[observation_id])
            fit_rows.append(row)
        query_rows = [c1._without_targets(rows_by_id[key]) for key in query_ids]
        scope = build_scope_matrices(fit_rows, query_rows, anchor=anchor)
        candidate_fit = append_feature(scope.fit, rows_by_id, extended_contract)
        candidate_query = append_feature(scope.query, rows_by_id, extended_contract)
        feature_index = len(base_contract.numeric_columns)
        raw_fit = c1._base_projection(candidate_fit.matrix, 34, feature_index)
        raw_query = c1._base_projection(candidate_query.matrix, 34, feature_index)
        if (
            historical_matrix_hash(scope.fit.matrix) != locked["fit_raw_matrix_sha256"]
            or historical_matrix_hash(scope.query.matrix)
            != locked["query_raw_matrix_sha256"]
            or historical_matrix_hash(raw_fit) != locked["fit_raw_matrix_sha256"]
            or historical_matrix_hash(raw_query) != locked["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"a1_raw_base_projection_changed_before_fit:{fold}")
        control_preprocessor = fold_states[str(fold)]["pipeline"].named_steps[
            "preprocess"
        ]
        base_encoded_fit = control_preprocessor.transform(scope.fit.matrix)
        base_encoded_query = control_preprocessor.transform(scope.query.matrix)
        pipeline = c1.build_historical_pipeline(extended_contract, anchor.payload)
        candidate_preprocessor = pipeline.named_steps["preprocess"]
        candidate_encoded_fit, candidate_encoded_query = fit_transform_scope(
            candidate_preprocessor, candidate_fit.matrix, candidate_query.matrix
        )
        candidate_names = list(map(str, candidate_preprocessor.get_feature_names_out()))
        base_names = list(map(str, control_preprocessor.get_feature_names_out()))
        parity_fit = _candidate_encoded_parity(
            candidate_encoded_fit,
            candidate_names,
            base_encoded_fit,
            base_names,
            numeric_index=feature_index,
        )
        parity_query = _candidate_encoded_parity(
            candidate_encoded_query,
            candidate_names,
            base_encoded_query,
            base_names,
            numeric_index=feature_index,
        )
        if (
            parity_fit["base_encoded_projection_sha256"]
            != parity_fit["candidate_encoded_projection_sha256"]
            or parity_query["base_encoded_projection_sha256"]
            != parity_query["candidate_encoded_projection_sha256"]
            or int(candidate_encoded_fit.shape[1])
            != int(approved_fold["candidate_encoded_width"])
            or historical_matrix_hash(raw_fit)
            != approved_fold["candidate_raw_projection_fit_sha256"]
            or historical_matrix_hash(raw_query)
            != approved_fold["candidate_raw_projection_query_sha256"]
            or historical_matrix_hash(candidate_fit.matrix)
            != approved_fold["candidate_fit_raw_matrix_sha256"]
            or historical_matrix_hash(candidate_query.matrix)
            != approved_fold["candidate_query_raw_matrix_sha256"]
            or historical_matrix_hash(candidate_encoded_fit)
            != approved_fold["candidate_encoded_fit_matrix_sha256"]
            or historical_matrix_hash(candidate_encoded_query)
            != approved_fold["candidate_encoded_query_matrix_sha256"]
            or historical_matrix_hash(base_encoded_fit)
            != approved_fold["base_encoded_fit_matrix_sha256"]
            or historical_matrix_hash(base_encoded_query)
            != approved_fold["base_encoded_query_matrix_sha256"]
            or _hash_value(candidate_names)
            != approved_fold["candidate_encoded_feature_names_sha256"]
            or parity_fit["candidate_encoded_projection_sha256"]
            != approved_fold["candidate_encoded_projection_fit_sha256"]
            or parity_query["candidate_encoded_projection_sha256"]
            != approved_fold["candidate_encoded_projection_query_sha256"]
        ):
            raise ValueError(f"a1_encoded_or_raw_evidence_changed_before_fit:{fold}")
        checkpoint_path = output_dir / f"fold_{fold}_fit_started.json"
        _write_json(
            checkpoint_path,
            {
                "status": "ESTIMATOR_FIT_STARTED",
                "fold": fold,
                "prefit_evidence_sha256": evidence_sha,
                "reviewer_gate_sha256": _sha256_file(reviewer_gate_path),
                "root_gate_sha256": _sha256_file(root_gate_path),
                "source_snapshot_sha256": snapshot_sha,
                "protocol_sha256": protocol_sha,
                "raw_projection_fit_sha256": historical_matrix_hash(raw_fit),
                "raw_projection_query_sha256": historical_matrix_hash(raw_query),
                "base_encoded_projection_fit_sha256": parity_fit[
                    "candidate_encoded_projection_sha256"
                ],
                "base_encoded_projection_query_sha256": parity_query[
                    "candidate_encoded_projection_sha256"
                ],
            },
        )
        y_fit = np.log([float(row["asking_price_vnd"]) for row in fit_rows])
        fit_started = time.perf_counter()
        pipeline.named_steps["model"].fit(candidate_encoded_fit, y_fit)
        fit_seconds = time.perf_counter() - fit_started
        fit_seconds_total += fit_seconds
        with np.errstate(over="ignore", invalid="ignore"):
            yhat = np.exp(
                pipeline.named_steps["model"].predict(candidate_encoded_query)
            )
        if not np.isfinite(yhat).all() or (yhat <= 0).any():
            raise ValueError(f"a1_prediction_guard_failed:{fold}")
        for observation_id, prediction in zip(query_ids, yhat, strict=True):
            control_row = control_by_id[observation_id]
            context = query_context[observation_id]
            if int(control_row["fold"]) != fold:
                raise ValueError(f"a1_control_query_fold_mismatch:{observation_id}")
            predictions.append(
                {
                    "observation_id": observation_id,
                    "property_cluster_id": control_row["property_cluster_id"],
                    "fold": fold,
                    "prediction_vnd": float(prediction),
                    "city": context["city"],
                    "area_m2": context["area_m2"],
                    "bedrooms": context["recorded_bedrooms"],
                    "bedroom_state": context["bedroom_state"],
                    "recorded_area_per_recorded_bedroom_log_ratio": context["value"],
                    "project_id": control_row["project_id"],
                    "project_cluster_count_log1p": context[
                        "project_cluster_count_log1p"
                    ],
                    "project_cluster_count": context["project_cluster_count"],
                    "reference_fallback_level": context["reference_fallback_level"],
                    "reference_support_cluster_count": context[
                        "reference_support_cluster_count"
                    ],
                }
            )
        model = pipeline.named_steps["model"]
        split_importance = model.booster_.feature_importance(importance_type="split")
        gain_importance = model.booster_.feature_importance(importance_type="gain")
        feature_usage = {}
        for feature_name in (
            f"numeric__x{feature_index}",
            f"numeric_missing__missingindicator_x{feature_index}",
        ):
            encoded_index = candidate_names.index(feature_name)
            feature_usage[feature_name] = {
                "encoded_index": encoded_index,
                "split_count": int(split_importance[encoded_index]),
                "gain_importance": float(gain_importance[encoded_index]),
            }
        fitted_pipelines[str(fold)] = pipeline
        fold_audit.append(
            {
                "fold": fold,
                "fit_rows": len(fit_ids),
                "query_rows": len(query_ids),
                "fit_ids_sha256": c1._canonical_ids_sha256(fit_ids),
                "query_ids_sha256": c1._canonical_ids_sha256(query_ids),
                "fit_cluster_count": len(
                    {str(row["property_cluster_id"]) for row in fit_rows}
                ),
                "query_cluster_count": len(
                    {str(row["property_cluster_id"]) for row in query_rows}
                ),
                "fit_cluster_ids_sha256": c1._canonical_ids_sha256(
                    {str(row["property_cluster_id"]) for row in fit_rows}
                ),
                "query_cluster_ids_sha256": c1._canonical_ids_sha256(
                    {str(row["property_cluster_id"]) for row in query_rows}
                ),
                "fit_query_cluster_overlap_count": scope.isolation["overlap_counts"][
                    "property_cluster_id"
                ],
                "candidate_encoded_width": int(candidate_encoded_fit.shape[1]),
                "candidate_fit_raw_matrix_sha256": historical_matrix_hash(
                    candidate_fit.matrix
                ),
                "candidate_query_raw_matrix_sha256": historical_matrix_hash(
                    candidate_query.matrix
                ),
                "candidate_encoded_fit_matrix_sha256": historical_matrix_hash(
                    candidate_encoded_fit
                ),
                "candidate_encoded_query_matrix_sha256": historical_matrix_hash(
                    candidate_encoded_query
                ),
                "candidate_encoded_feature_names_sha256": _hash_value(candidate_names),
                "fit_projection_exact": True,
                "query_projection_exact": True,
                "query_targets_excluded_from_feature_and_model_fit": True,
                "max_reference_donor_overlap_count": int(
                    locked["max_reference_donor_overlap_count"]
                ),
                "candidate_feature_usage": feature_usage,
                "estimator_fit_seconds": fit_seconds,
                "estimator_fit_completed": True,
            }
        )
        _write_json(
            output_dir / f"fold_{fold}_fit_complete.json",
            {
                "status": "ESTIMATOR_FIT_COMPLETE",
                "fold": fold,
                "fit_rows": len(fit_ids),
                "query_rows": len(query_ids),
                "estimator_fit_completed": True,
            },
        )
    if (
        len(predictions) != 4072
        or len({p["observation_id"] for p in predictions}) != 4072
    ):
        raise ValueError("a1_candidate_oof_coverage_mismatch")
    # Attach train OOF labels for the paired scorer only after every prediction
    # has been generated and frozen in memory. These targets are never model
    # inputs for their own outer query rows.
    for row in predictions:
        row["target_vnd"] = float(labels.labels[row["observation_id"]])
    predictions_path = output_dir / "candidate_oof_predictions.jsonl"
    audit_path = output_dir / "fold_audit.json"
    states_path = output_dir / "candidate_fold_states.joblib"
    _write_jsonl(predictions_path, predictions)
    _write_json(audit_path, {"folds": fold_audit})
    joblib.dump(fitted_pipelines, states_path)
    control_oof_path = root / protocol["source_control"]["control_oof_path"]
    control_fold_audit_path = (
        root / protocol["source_control"]["control_fold_audit_path"]
    )
    control_fold_states_path = root / FOLD_STATES
    manifest = {
        "schema_version": "avm.r2-a1-recorded-area-bedroom-run-manifest.v1",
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
        "train_rows": 4072,
        "prediction_rows": len(predictions),
        "fit_count": 5,
        "total_estimator_fit_seconds": fit_seconds_total,
        "candidate_feature": FEATURE_NAME,
        "base_logical_slots": 34,
        "candidate_logical_slots": 35,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "query_source_opened": False,
        "runtime_environment": c1._runtime_environment(root),
        "model_config_sha256": _hash_value(model_config(anchor.payload)),
        "fold_manifest_sha256": split.sha256,
        "control_oof_path": control_oof_path.relative_to(root).as_posix(),
        "control_oof_sha256": _sha256_file(control_oof_path),
        "control_fold_audit_path": control_fold_audit_path.relative_to(root).as_posix(),
        "control_fold_audit_sha256": _sha256_file(control_fold_audit_path),
        "control_fold_states_path": control_fold_states_path.relative_to(
            root
        ).as_posix(),
        "control_fold_states_sha256": _sha256_file(control_fold_states_path),
        "candidate_oof_predictions_path": predictions_path.relative_to(root).as_posix(),
        "candidate_oof_predictions_sha256": _sha256_file(predictions_path),
        "fold_audit_path": audit_path.relative_to(root).as_posix(),
        "fold_audit_sha256": _sha256_file(audit_path),
        "candidate_fold_states_path": states_path.relative_to(root).as_posix(),
        "candidate_fold_states_sha256": _sha256_file(states_path),
        "source_validation_path": c1.R2_0_SOURCE_VALIDATION.as_posix(),
        "source_validation_sha256": _sha256_file(root / c1.R2_0_SOURCE_VALIDATION),
    }
    _write_json(output_dir / "manifest.json", manifest)
    manifest["manifest_sha256"] = _sha256_file(output_dir / "manifest.json")
    return manifest


def _json_number(value: float) -> float | None:
    return value if np.isfinite(value) else None


def _optional_number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _bedroom_state(value: Any) -> str:
    number = _optional_number(value)
    if not np.isfinite(number):
        return "missing_or_nonfinite"
    if number == 0:
        return "zero"
    if number < 0:
        return "negative_invalid"
    return "positive_recorded"


def _decode_log1p_count(value: Any) -> int | None:
    number = _optional_number(value)
    if not np.isfinite(number):
        return None
    count = int(round(float(np.expm1(number))))
    return count if count >= 0 else None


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
