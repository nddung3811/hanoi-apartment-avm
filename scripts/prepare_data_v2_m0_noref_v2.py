"""No-fit M0 v2 preflight including an ID-first fit-target loader probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import sklearn

from avm.data.lineage import load_anchor
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import historical_matrix_hash
from avm.modeling.m0_no_reference_v1 import (
    M0_EXCLUDED_RAW_FEATURES_V1,
    build_m0_preprocessor_v1,
    m0_feature_contract_v1,
    select_m0_raw_matrix_v1,
)
from avm.modeling.m0_target_loader_v2 import read_fit_targets as read_fit_targets_v2
from avm.modeling.models import model_config

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_004"
CONTROL = RUN / "baseline_quality_exclusion_attempt_002/candidate_attempt_001"
CHECKPOINT = RUN / "root_resume_review_attempt_001/current_checkpoint.json"
FIT_MANIFEST = CONTROL / "fit_manifest.json"
ANCHOR = Path("configs/anchors/corrected_t00_20261010.toml")
PREPARED_BY = "scripts.prepare_data_v2_m0_noref_v2"
ASSIGNMENT_FIELDS = {
    "observation_id",
    "source_listing_id",
    "property_cluster_id",
    "fold_component_sha256",
    "fold_id",
}
EXPECTED_ROWS = 8035


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "joblib": joblib.__version__,
    }


def _same_matrix(left: Any, right: Any) -> bool:
    a = np.asarray(left, dtype=object)
    b = np.asarray(right, dtype=object)
    if a.shape != b.shape:
        return False
    for x, y in zip(a.flat, b.flat, strict=True):
        x_nan = isinstance(x, (float, np.floating)) and np.isnan(x)
        y_nan = isinstance(y, (float, np.floating)) and np.isnan(y)
        if x_nan or y_nan:
            if not (x_nan and y_nan):
                return False
        elif x != y:
            return False
    return True


def _validate_scope_cardinality(
    *,
    fit_ids: list[str],
    query_ids: list[str],
    query_cluster_ids: list[str],
    fit_matrix: np.ndarray,
    query_matrix: np.ndarray,
    raw_feature_count: int,
    fold_id: int,
) -> None:
    if len(set(fit_ids)) != len(fit_ids) or len(set(query_ids)) != len(query_ids):
        raise ValueError(f"m0_v1_fold_duplicate_ids:{fold_id}")
    if (
        fit_matrix.ndim != 2
        or fit_matrix.shape != (len(fit_ids), raw_feature_count)
        or query_matrix.ndim != 2
        or query_matrix.shape != (len(query_ids), raw_feature_count)
    ):
        raise ValueError(f"m0_v1_raw_matrix_id_cardinality_mismatch:{fold_id}")
    if len(query_cluster_ids) != len(query_ids):
        raise ValueError(f"m0_v1_query_cluster_id_cardinality_mismatch:{fold_id}")


def _read_fold_assignments(path: Path) -> dict[str, dict[str, Any]]:
    assignments: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            item = json.loads(line)
            if not isinstance(item, dict) or set(item) != ASSIGNMENT_FIELDS:
                raise ValueError(f"m0_v1_fold_assignment_field_set:{line_number}")
            identifier = str(item["observation_id"])
            if not identifier or identifier in assignments:
                raise ValueError(
                    f"m0_v1_duplicate_or_empty_observation_id:{line_number}"
                )
            if not all(
                isinstance(item[key], str)
                for key in (
                    "observation_id",
                    "source_listing_id",
                    "property_cluster_id",
                    "fold_component_sha256",
                )
            ):
                raise ValueError(f"m0_v1_fold_assignment_identity_type:{line_number}")
            if not isinstance(item["fold_id"], int):
                raise ValueError(f"m0_v1_fold_assignment_fold_type:{line_number}")
            assignments[identifier] = item
    if len(assignments) != EXPECTED_ROWS:
        raise ValueError("m0_v1_expected_8035_fold_assignments")
    if {item["fold_id"] for item in assignments.values()} != set(range(5)):
        raise ValueError("m0_v1_expected_five_frozen_folds")
    return assignments


def _verify_checkpoint(root: Path, checkpoint: dict[str, Any]) -> int:
    if checkpoint.get("status") != "ROOT_REVIEW_COMPLETE_RESEARCH_READY":
        raise ValueError("m0_v1_checkpoint_not_research_ready")
    checked = 0
    for group in ("current_control",):
        for item in checkpoint[group].values():
            path = root / item["path"]
            if not path.is_file() or _sha256(path) != item["sha256"]:
                raise ValueError(
                    f"m0_v1_checkpoint_control_pin_mismatch:{item['path']}"
                )
            checked += 1
    for relative, expected in checkpoint["review_pins"].items():
        path = root / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"m0_v1_checkpoint_review_pin_mismatch:{relative}")
        checked += 1
    return checked


def _verify_protocol(root: Path, protocol_path: Path) -> tuple[dict[str, Any], str]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (
        protocol.get("schema_version") != "avm.round2-extension.m0-noref-protocol.v2"
        or protocol.get("status") != "FROZEN_PRE_FIT"
        or protocol.get("fit_authorization_required") is not True
    ):
        raise ValueError("m0_v1_protocol_not_frozen_pre_fit")
    for relative, expected in protocol.get("source_pins", {}).items():
        path = root / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"m0_v1_source_pin_mismatch:{relative}")
    snapshot_path = root / protocol["source_snapshot_receipt_path"]
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if (
        snapshot.get("status") != "PASS"
        or snapshot.get("protocol_sha256") != _sha256(protocol_path)
        or set(item["path"] for item in snapshot.get("files", []))
        != set(protocol["source_pins"])
    ):
        raise ValueError("m0_v1_source_snapshot_binding_mismatch")
    for item in snapshot["files"]:
        expected = protocol["source_pins"][item["path"]]
        live = root / item["path"]
        copy = root / item["snapshot_path"]
        if (
            item.get("sha256") != expected
            or _sha256(live) != expected
            or not copy.is_file()
            or _sha256(copy) != expected
        ):
            raise ValueError(f"m0_v1_snapshot_source_mismatch:{item['path']}")
    if protocol.get("runtime") != _versions():
        raise ValueError("m0_v1_runtime_pin_mismatch")
    if not protocol.get("source_pins"):
        raise ValueError("m0_v1_source_pins_missing")
    return protocol, _sha256(snapshot_path)


def _synthetic_transform_invariance(
    contract: Any, fit_matrix: np.ndarray, query_matrix: np.ndarray
) -> dict[str, Any]:
    m0_contract = m0_feature_contract_v1(contract)
    preprocessor = build_m0_preprocessor_v1(contract)
    fixture = np.full((4, 30), "UNKNOWN", dtype=object)
    for column in range(19):
        fixture[:, column] = [float(column + row + 1) for row in range(4)]
    fixture[:, 19] = [0.0, 0.0, 1.0, 1.0]
    for column in range(20, 30):
        fixture[:, column] = [
            f"cat_{column}_a",
            f"cat_{column}_b",
            "UNKNOWN",
            "UNKNOWN",
        ]
    preprocessor.fit(fixture)  # Synthetic fixture only; never fit on DEV rows.

    checks = []
    for matrix in (fit_matrix, query_matrix):
        clean = select_m0_raw_matrix_v1(matrix, contract)
        poisoned_source = np.asarray(matrix, dtype=object).copy()
        for index, name in enumerate(M0_EXCLUDED_RAW_FEATURES_V1):
            poisoned_source[:, contract.logical_order.index(name)] = [
                (f"poison_{index}_{row}" if row % 2 == 0 else 10**20 + index)
                for row in range(len(poisoned_source))
            ]
        poisoned = select_m0_raw_matrix_v1(poisoned_source, contract)
        if not _same_matrix(clean, poisoned):
            raise ValueError("m0_v1_raw_poison_invariance_failed")
        clean_transformed = preprocessor.transform(clean)
        poisoned_transformed = preprocessor.transform(poisoned)
        if not _same_matrix(clean_transformed, poisoned_transformed):
            raise ValueError("m0_v1_transform_poison_invariance_failed")
        checks.append(
            {
                "rows": len(clean),
                "raw_m0_matrix_sha256": historical_matrix_hash(clean),
                "synthetic_preprocessor_transform_sha256": hashlib.sha256(
                    np.asarray(clean_transformed, dtype=np.float64).tobytes()
                ).hexdigest(),
                "poisoned_transforms_equal": True,
            }
        )
    return {
        "synthetic_fit_rows": 4,
        "dev_preprocessor_fit_count": 0,
        "dev_estimator_fit_count": 0,
        "fold_checks": checks,
        "encoded_widths": [
            int(
                preprocessor.transform(select_m0_raw_matrix_v1(matrix, contract)).shape[
                    1
                ]
            )
            for matrix in (fit_matrix, query_matrix)
        ],
        "m0_logical_features": len(m0_contract.logical_order),
    }


def prepare(*, root: Path, output: Path, protocol_path: Path) -> dict[str, Any]:
    root = root.resolve()
    output = output if output.is_absolute() else root / output
    output = output.resolve()
    if output.exists():
        raise FileExistsError("m0_v1_attempt_output_exists")
    protocol_path = (
        protocol_path if protocol_path.is_absolute() else root / protocol_path
    )
    protocol_path = protocol_path.resolve()
    protocol, snapshot_sha = _verify_protocol(root, protocol_path)
    expected_output = (root / protocol["no_fit_preflight_output_path"]).resolve()
    if output != expected_output:
        raise ValueError("m0_v1_output_path_differs_from_frozen_protocol")

    checkpoint = json.loads((root / CHECKPOINT).read_text(encoding="utf-8"))
    verified_checkpoint_pins = _verify_checkpoint(root, checkpoint)
    current = checkpoint["current_control"]
    for key, expected in protocol["control_pins"].items():
        if key not in current or current[key]["sha256"] != expected:
            raise ValueError(f"m0_v1_control_binding_mismatch:{key}")
    cohort_manifest_path = root / current["cohort_manifest"]["path"]
    assignments_path = root / current["fold_assignments"]["path"]
    fit_manifest_path = root / current["fit_manifest"]["path"]
    expected_data_pins = {
        "cohort_manifest_sha256": current["cohort_manifest"]["sha256"],
        "development_rows_sha256": current["development_rows"]["sha256"],
        "fold_assignments_sha256": current["fold_assignments"]["sha256"],
        "fit_manifest_sha256": current["fit_manifest"]["sha256"],
    }
    for key, expected in expected_data_pins.items():
        if protocol.get(key) != expected:
            raise ValueError(f"m0_v1_protocol_data_pin_mismatch:{key}")
    geo_receipt_path = root / protocol["geo_parity_receipt_path"]
    if _sha256(geo_receipt_path) != protocol["geo_parity_receipt_sha256"]:
        raise ValueError("m0_v1_geo_parity_receipt_hash_mismatch")
    geo_receipt = json.loads(geo_receipt_path.read_text(encoding="utf-8"))
    if (
        geo_receipt.get("status") != "PASS"
        or geo_receipt.get("feature_pipeline_parity") != "YES"
        or geo_receipt.get("base34_full_mapping_parity") != "PASS"
        or geo_receipt.get("cohort_manifest_sha256")
        != expected_data_pins["cohort_manifest_sha256"]
        or geo_receipt.get("development_rows_sha256")
        != expected_data_pins["development_rows_sha256"]
    ):
        raise ValueError("m0_v1_geo_parity_receipt_binding_mismatch")
    cohort_manifest = json.loads(cohort_manifest_path.read_text(encoding="utf-8"))
    fit_manifest = json.loads(fit_manifest_path.read_text(encoding="utf-8"))
    anchor = load_anchor(root / ANCHOR, repo_root=root)
    if (
        cohort_manifest.get("cohort_version") != "data_v2_quality_flag_exclusion_v1"
        or cohort_manifest.get("counts", {}).get("development_rows") != EXPECTED_ROWS
        or fit_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE"
        or fit_manifest.get("fit_count") != 5
        or fit_manifest.get("preprocessor_fit_count") != 5
    ):
        raise ValueError("m0_v1_frozen_t00_baseline_scope_mismatch")
    expected_model_config = model_config(anchor.payload)
    baseline_model_params = protocol["baseline_model_params"]
    if any(
        baseline_model_params.get(key) != value
        for key, value in expected_model_config.items()
    ):
        raise ValueError("m0_v1_t00_estimator_config_anchor_mismatch")
    if any(
        item["model_params"] != baseline_model_params for item in fit_manifest["folds"]
    ):
        raise ValueError("m0_v1_t00_estimator_config_fold_mismatch")
    protocol_scope_pins = protocol.get("baseline_scope_state_pins", {})
    protocol_matrix_hashes = protocol.get("baseline_raw34_matrix_hashes", {})
    for item in fit_manifest["folds"]:
        fold_key = str(item["fold_id"])
        if (
            protocol_scope_pins.get(item["scope_state_path"])
            != item["scope_state_sha256"]
        ):
            raise ValueError(f"m0_v1_protocol_scope_pin_mismatch:{fold_key}")
        if protocol_matrix_hashes.get(fold_key) != {
            "fit": item["fit_raw_matrix_sha256"],
            "query": item["query_raw_matrix_sha256"],
        }:
            raise ValueError(f"m0_v1_protocol_matrix_hash_mismatch:{fold_key}")

    assignments = _read_fold_assignments(assignments_path)
    contract = feature_contract(anchor.payload)
    m0_contract = m0_feature_contract_v1(contract)
    if tuple(protocol.get("m0_raw_logical_order", [])) != m0_contract.logical_order:
        raise ValueError("m0_v1_logical_order_protocol_mismatch")
    if (
        tuple(protocol.get("m0_excluded_raw_features", []))
        != M0_EXCLUDED_RAW_FEATURES_V1
    ):
        raise ValueError("m0_v1_excluded_features_protocol_mismatch")

    folds: list[dict[str, Any]] = []
    query_ids_seen: set[str] = set()
    for baseline_fold in fit_manifest["folds"]:
        fold_id = int(baseline_fold["fold_id"])
        state_path = root / CONTROL / baseline_fold["scope_state_path"]
        if _sha256(state_path) != baseline_fold["scope_state_sha256"]:
            raise ValueError(f"m0_v1_scope_state_hash_mismatch:{fold_id}")
        state = joblib.load(state_path)
        required_keys = {
            "fit_raw_matrix",
            "query_raw_matrix",
            "raw_feature_names",
            "fit_observation_ids",
            "query_observation_ids",
            "query_cluster_ids",
        }
        if not required_keys.issubset(state):
            raise ValueError(f"m0_v1_scope_state_fields_missing:{fold_id}")
        fit_ids = [str(value) for value in state["fit_observation_ids"]]
        query_ids = [str(value) for value in state["query_observation_ids"]]
        fit_matrix = np.asarray(state["fit_raw_matrix"], dtype=object)
        query_matrix = np.asarray(state["query_raw_matrix"], dtype=object)
        query_cluster_ids = [str(value) for value in state["query_cluster_ids"]]
        if tuple(state["raw_feature_names"]) != contract.logical_order:
            raise ValueError(f"m0_v1_saved_feature_order_mismatch:{fold_id}")
        _validate_scope_cardinality(
            fit_ids=fit_ids,
            query_ids=query_ids,
            query_cluster_ids=query_cluster_ids,
            fit_matrix=fit_matrix,
            query_matrix=query_matrix,
            raw_feature_count=len(contract.logical_order),
            fold_id=fold_id,
        )
        if set(fit_ids) & set(query_ids):
            raise ValueError(f"m0_v1_fit_query_id_overlap:{fold_id}")
        if set(fit_ids) | set(query_ids) != set(assignments):
            raise ValueError(f"m0_v1_fold_id_coverage_mismatch:{fold_id}")
        if any(
            assignments[identifier]["fold_id"] != fold_id for identifier in query_ids
        ):
            raise ValueError(f"m0_v1_query_fold_assignment_mismatch:{fold_id}")
        if any(assignments[identifier]["fold_id"] == fold_id for identifier in fit_ids):
            raise ValueError(f"m0_v1_fit_contains_query_fold:{fold_id}")
        expected_query_cluster_ids = [
            assignments[identifier]["property_cluster_id"] for identifier in query_ids
        ]
        if query_cluster_ids != expected_query_cluster_ids:
            raise ValueError(f"m0_v1_query_cluster_id_mismatch:{fold_id}")
        fit_listings = {
            assignments[identifier]["source_listing_id"] for identifier in fit_ids
        }
        query_listings = {
            assignments[identifier]["source_listing_id"] for identifier in query_ids
        }
        fit_clusters = {
            assignments[identifier]["property_cluster_id"] for identifier in fit_ids
        }
        query_clusters = {
            assignments[identifier]["property_cluster_id"] for identifier in query_ids
        }
        if fit_listings & query_listings or fit_clusters & query_clusters:
            raise ValueError(f"m0_v1_fit_query_group_overlap:{fold_id}")
        if (
            historical_matrix_hash(fit_matrix) != baseline_fold["fit_raw_matrix_sha256"]
            or historical_matrix_hash(query_matrix)
            != baseline_fold["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"m0_v1_saved_raw34_matrix_hash_mismatch:{fold_id}")
        fit_target_values, loader_stats = read_fit_targets_v2(
            root / COHORT / "development_rows.jsonl", set(fit_ids)
        )
        if set(fit_target_values) != set(fit_ids):
            raise ValueError(f"m0_v2_fit_target_ids_not_aligned:{fold_id}")
        if set(fit_target_values) & set(query_ids):
            raise ValueError(f"m0_v2_query_target_decoded:{fold_id}")
        if loader_stats["fit_target_values_decoded"] != len(fit_ids):
            raise ValueError(f"m0_v2_fit_target_decode_count_mismatch:{fold_id}")
        if loader_stats["nonfit_target_values_decoded"] != 0:
            raise ValueError(f"m0_v2_nonfit_target_was_decoded:{fold_id}")
        fit_m0 = select_m0_raw_matrix_v1(fit_matrix, contract)
        query_m0 = select_m0_raw_matrix_v1(query_matrix, contract)
        invariance = _synthetic_transform_invariance(contract, fit_matrix, query_matrix)
        if invariance["fold_checks"][0][
            "raw_m0_matrix_sha256"
        ] != historical_matrix_hash(fit_m0) or invariance["fold_checks"][1][
            "raw_m0_matrix_sha256"
        ] != historical_matrix_hash(query_m0):
            raise ValueError(f"m0_v1_transform_probe_matrix_hash_mismatch:{fold_id}")
        query_ids_seen.update(query_ids)
        folds.append(
            {
                "fold_id": fold_id,
                "fit_rows": len(fit_ids),
                "query_rows": len(query_ids),
                "fit_target_ids_sha256": _json_sha256(sorted(fit_target_values)),
                "fit_target_pairs_sha256": _json_sha256(
                    sorted(
                        (identifier, value)
                        for identifier, value in fit_target_values.items()
                    )
                ),
                "fit_target_decode_count": loader_stats["fit_target_values_decoded"],
                "nonfit_target_decode_count": loader_stats[
                    "nonfit_target_values_decoded"
                ],
                "fit_ids_sha256": _json_sha256(sorted(fit_ids)),
                "query_ids_sha256": _json_sha256(sorted(query_ids)),
                "query_listing_ids_sha256": _json_sha256(sorted(query_listings)),
                "query_cluster_ids_sha256": _json_sha256(sorted(query_clusters)),
                "t00_fit_raw34_matrix_sha256": baseline_fold["fit_raw_matrix_sha256"],
                "t00_query_raw34_matrix_sha256": baseline_fold[
                    "query_raw_matrix_sha256"
                ],
                "m0_fit_raw30_matrix_sha256": historical_matrix_hash(fit_m0),
                "m0_query_raw30_matrix_sha256": historical_matrix_hash(query_m0),
                "project_cluster_count_log1p_column_index": (
                    m0_contract.logical_order.index("project_cluster_count_log1p")
                ),
                "poison_transform_invariance": invariance,
            }
        )
    if len(query_ids_seen) != EXPECTED_ROWS or query_ids_seen != set(assignments):
        raise ValueError("m0_v1_total_oof_query_id_coverage_mismatch")
    if sorted(item["fold_id"] for item in folds) != list(range(5)):
        raise ValueError("m0_v1_baseline_fold_set_mismatch")

    receipt = {
        "schema_version": "avm.round2-extension.m0-noref-preflight.v2",
        "status": "PASS_NO_FIT",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "prepared_by": PREPARED_BY,
        "protocol_path": str(protocol_path.relative_to(root)),
        "protocol_sha256": _sha256(protocol_path),
        "source_snapshot_receipt_sha256": snapshot_sha,
        "cohort_manifest_sha256": expected_data_pins["cohort_manifest_sha256"],
        "development_rows_sha256": expected_data_pins["development_rows_sha256"],
        "fold_assignments_sha256": expected_data_pins["fold_assignments_sha256"],
        "fit_manifest_sha256": expected_data_pins["fit_manifest_sha256"],
        "geo_parity_receipt_sha256": protocol["geo_parity_receipt_sha256"],
        "checkpoint_sha256": _sha256(root / CHECKPOINT),
        "verified_checkpoint_pin_count": verified_checkpoint_pins,
        "runtime": _versions(),
        "cohort_version": cohort_manifest["cohort_version"],
        "rows": EXPECTED_ROWS,
        "fold_count": len(folds),
        "raw_input_feature_count": len(contract.logical_order),
        "m0_raw_feature_count": len(m0_contract.logical_order),
        "m0_excluded_raw_features": list(M0_EXCLUDED_RAW_FEATURES_V1),
        "m0_raw_logical_order": list(m0_contract.logical_order),
        "project_support_static_lineage": protocol["project_support_static_lineage"],
        "retained_feature_source_trace": protocol["retained_feature_source_trace"],
        "target_or_text_fields_read": ["asking_price_vnd"],
        "target_access_scope": (
            "Only fit observation IDs from each saved scope; query/nonfit target "
            "values are lexically skipped before target decode."
        ),
        "heldout_targets_or_text_accessed": False,
        "prediction_or_scoring": False,
        "dev_preprocessor_fit_count": 0,
        "dev_estimator_fit_count": 0,
        "synthetic_fixture_preprocessor_fit_count": 5,
        "oof_query_ids_sha256": _json_sha256(sorted(query_ids_seen)),
        "folds": folds,
    }
    output.mkdir(parents=True)
    receipt_path = output / "preflight_evidence.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(root=args.root, output=args.output, protocol_path=args.protocol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
