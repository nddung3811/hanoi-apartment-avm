"""Hash-scoped launch gate for the sealed comparable-v6 candidate runner."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.run_data_v2_comparable_v6 import run_candidate as run_v6_candidate


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("comparable_v7_launch_json_not_object")
    return value


def _resolve(root: Path, relative: str) -> Path:
    path = Path(relative)
    return (path if path.is_absolute() else root / path).resolve()


def _validate_launch_gate(
    *,
    root: Path,
    execution_contract_path: Path,
    protocol_path: Path,
    preflight_path: Path,
    smoke_receipt_path: Path,
    source_snapshot_receipt_path: Path,
    execution_source_snapshot_receipt_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
) -> dict[str, str]:
    contract = _load_json(execution_contract_path)
    if (
        contract.get("schema_version")
        != "avm.round2-extension.comparable-v7-execution-contract.v1"
        or contract.get("status") != "FROZEN_PRE_FIT"
    ):
        raise ValueError("comparable_v7_execution_contract_not_frozen")

    contract_sha = _sha256(execution_contract_path)
    execution_snapshot_sha = _sha256(execution_source_snapshot_receipt_path)
    execution_snapshot = _load_json(execution_source_snapshot_receipt_path)
    if execution_snapshot.get("status") != "PASS":
        raise ValueError("comparable_v7_execution_snapshot_not_pass")
    if execution_snapshot.get("execution_contract_sha256") != contract_sha:
        raise ValueError("comparable_v7_execution_snapshot_contract_hash_mismatch")
    snapshot_files = {
        item["path"]: item for item in execution_snapshot.get("files", [])
    }
    pins = contract.get("source_pins", {})
    if set(snapshot_files) != set(pins):
        raise ValueError("comparable_v7_execution_snapshot_path_set_mismatch")
    for relative, expected in pins.items():
        source = _resolve(root, relative)
        snapshot_copy = _resolve(root, snapshot_files[relative]["snapshot_path"])
        if (
            not source.is_file()
            or _sha256(source) != expected
            or snapshot_files[relative].get("sha256") != expected
            or not snapshot_copy.is_file()
            or _sha256(snapshot_copy) != expected
        ):
            raise ValueError(f"comparable_v7_execution_source_pin_mismatch:{relative}")

    bound_paths = {
        "protocol_sha256": protocol_path,
        "preflight_evidence_sha256": preflight_path,
        "reference_smoke_receipt_sha256": smoke_receipt_path,
        "source_snapshot_receipt_sha256": source_snapshot_receipt_path,
    }
    for key, path in bound_paths.items():
        expected = contract.get(key)
        if not isinstance(expected, str) or _sha256(path) != expected:
            raise ValueError(f"comparable_v7_launch_artifact_hash_mismatch:{key}")

    protocol = _load_json(protocol_path)
    preflight = _load_json(preflight_path)
    smoke = _load_json(smoke_receipt_path)
    snapshot = _load_json(source_snapshot_receipt_path)
    if protocol.get("status") != "FROZEN_PRE_FIT":
        raise ValueError("comparable_v7_feature_protocol_not_frozen")
    if preflight.get("status") != "PREFLIGHT_PASS_NO_FIT":
        raise ValueError("comparable_v7_preflight_not_pass")
    if smoke.get("status") != "PASS_NO_FIT":
        raise ValueError("comparable_v7_reference_smoke_not_pass")
    if snapshot.get("status") != "PASS":
        raise ValueError("comparable_v7_source_snapshot_not_pass")

    protocol_sha = _sha256(protocol_path)
    snapshot_sha = _sha256(source_snapshot_receipt_path)
    preflight_sha = _sha256(preflight_path)
    smoke_sha = _sha256(smoke_receipt_path)
    for item, name in ((preflight, "preflight"), (smoke, "smoke")):
        if item.get("protocol_sha256") != protocol_sha:
            raise ValueError(f"comparable_v7_{name}_protocol_hash_mismatch")
        if item.get("source_snapshot_receipt_sha256") != snapshot_sha:
            raise ValueError(f"comparable_v7_{name}_snapshot_hash_mismatch")
        if item.get("cohort_manifest_sha256") != protocol.get(
            "cohort_manifest_sha256"
        ):
            raise ValueError(f"comparable_v7_{name}_cohort_hash_mismatch")
        if item.get("development_rows_sha256") != protocol.get(
            "development_rows_sha256"
        ):
            raise ValueError(f"comparable_v7_{name}_rows_hash_mismatch")
        if item.get("fold_assignments_sha256") != protocol.get(
            "fold_assignments_sha256"
        ):
            raise ValueError(f"comparable_v7_{name}_fold_hash_mismatch")
        if item.get("t00_fit_manifest_sha256") != protocol.get(
            "t00_fit_manifest_sha256"
        ):
            raise ValueError(f"comparable_v7_{name}_t00_hash_mismatch")
    if smoke.get("outer_fold_count") != 5:
        raise ValueError("comparable_v7_smoke_fold_count_mismatch")
    if smoke.get("outer_query_rows_with_full_raw_reference_matrix_check") != 8035:
        raise ValueError("comparable_v7_smoke_query_coverage_mismatch")
    if smoke.get("outer_fit_rows_with_full_raw_reference_matrix_check") != 32140:
        raise ValueError("comparable_v7_smoke_fit_coverage_mismatch")
    if smoke.get("sampled_inner_reference_aligned_features") != 25:
        raise ValueError("comparable_v7_smoke_inner_sample_count_mismatch")
    if smoke.get("sampled_outer_reference_aligned_features") != 5:
        raise ValueError("comparable_v7_smoke_outer_sample_count_mismatch")
    if (
        smoke.get("estimator_fit_count") != 0
        or smoke.get("preprocessor_fit_count") != 0
        or smoke.get("prediction_or_scoring") is not False
        or smoke.get("heldout_targets_or_text_accessed") is not False
    ):
        raise ValueError("comparable_v7_smoke_no_fit_contract_mismatch")

    reviewer = _load_json(reviewer_gate_path)
    root_gate = _load_json(root_gate_path)
    if reviewer.get("status") != "PASS":
        raise ValueError("comparable_v7_reviewer_gate_not_pass")
    if root_gate.get("status") != "PASS":
        raise ValueError("comparable_v7_root_gate_not_pass")
    if root_gate.get("fit_authorization") != "AUTHORIZED_5_FOLD_COMPARABLE_V6":
        raise ValueError("comparable_v7_explicit_root_fit_authorization_missing")

    required = {
        "execution_contract_sha256": contract_sha,
        "execution_source_snapshot_receipt_sha256": execution_snapshot_sha,
        "protocol_sha256": protocol_sha,
        "preflight_evidence_sha256": preflight_sha,
        "reference_smoke_receipt_sha256": smoke_sha,
        "source_snapshot_receipt_sha256": snapshot_sha,
        "cohort_manifest_sha256": protocol["cohort_manifest_sha256"],
    }
    for key, value in required.items():
        if reviewer.get(key) != value or root_gate.get(key) != value:
            raise ValueError(f"comparable_v7_gate_binding_mismatch:{key}")
    if root_gate.get("independent_reviewer_gate_sha256") != _sha256(
        reviewer_gate_path
    ):
        raise ValueError("comparable_v7_root_reviewer_hash_mismatch")
    return required


def launch_candidate(
    *,
    root: Path,
    execution_contract_path: Path,
    protocol_path: Path,
    preflight_path: Path,
    smoke_receipt_path: Path,
    source_snapshot_receipt_path: Path,
    execution_source_snapshot_receipt_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
    output: Path,
    delegate: Callable[..., dict[str, Any]] = run_v6_candidate,
) -> dict[str, Any]:
    root = root.resolve()
    resolved = {
        "execution_contract_path": _resolve(root, str(execution_contract_path)),
        "protocol_path": _resolve(root, str(protocol_path)),
        "preflight_path": _resolve(root, str(preflight_path)),
        "smoke_receipt_path": _resolve(root, str(smoke_receipt_path)),
        "source_snapshot_receipt_path": _resolve(
            root, str(source_snapshot_receipt_path)
        ),
        "execution_source_snapshot_receipt_path": _resolve(
            root, str(execution_source_snapshot_receipt_path)
        ),
        "reviewer_gate_path": _resolve(root, str(reviewer_gate_path)),
        "root_gate_path": _resolve(root, str(root_gate_path)),
    }
    bindings = _validate_launch_gate(root=root, **resolved)
    result = delegate(
        root=root,
        protocol_path=resolved["protocol_path"],
        preflight_path=resolved["preflight_path"],
        reviewer_gate_path=resolved["reviewer_gate_path"],
        root_gate_path=resolved["root_gate_path"],
        source_snapshot_receipt_path=resolved["source_snapshot_receipt_path"],
        output=_resolve(root, str(output)),
    )
    return {"launch_bindings": bindings, "candidate_result": result}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--execution-contract", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--smoke-receipt", type=Path, required=True)
    parser.add_argument("--source-snapshot-receipt", type=Path, required=True)
    parser.add_argument(
        "--execution-source-snapshot-receipt", type=Path, required=True
    )
    parser.add_argument("--reviewer-gate", type=Path, required=True)
    parser.add_argument("--root-gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    launch_candidate(
        root=args.root,
        execution_contract_path=args.execution_contract,
        protocol_path=args.protocol,
        preflight_path=args.preflight,
        smoke_receipt_path=args.smoke_receipt,
        source_snapshot_receipt_path=args.source_snapshot_receipt,
        execution_source_snapshot_receipt_path=args.execution_source_snapshot_receipt,
        reviewer_gate_path=args.reviewer_gate,
        root_gate_path=args.root_gate,
        output=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
