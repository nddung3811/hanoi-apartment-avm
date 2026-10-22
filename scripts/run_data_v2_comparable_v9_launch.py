"""Gate the compatibility evidence receipts before delegating through v8/v6."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.run_data_v2_comparable_v8_launch import launch_candidate_v8


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("comparable_v9_evidence_json_not_object")
    return value


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _validate_evidence_contract(
    *,
    root: Path,
    evidence_contract_path: Path,
    compatibility_smoke_receipt_path: Path,
    fit_failure_receipt_path: Path,
    evidence_source_snapshot_receipt_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
) -> dict[str, str]:
    contract = _load_json(evidence_contract_path)
    if (
        contract.get("schema_version")
        != "avm.round2-extension.comparable-v9-evidence-contract.v1"
        or contract.get("status") != "FROZEN_PREFIT"
    ):
        raise ValueError("comparable_v9_evidence_contract_not_frozen")

    contract_sha = _sha256(evidence_contract_path)
    evidence_snapshot = _load_json(evidence_source_snapshot_receipt_path)
    if evidence_snapshot.get("status") != "PASS":
        raise ValueError("comparable_v9_evidence_snapshot_not_pass")
    if evidence_snapshot.get("evidence_contract_sha256") != contract_sha:
        raise ValueError("comparable_v9_evidence_snapshot_contract_hash_mismatch")
    pins = contract.get("source_pins", {})
    snapshot_files = {
        item["path"]: item for item in evidence_snapshot.get("files", [])
    }
    if set(snapshot_files) != set(pins):
        raise ValueError("comparable_v9_evidence_snapshot_path_set_mismatch")
    for relative, expected in pins.items():
        source = _resolve(root, relative)
        copy = _resolve(root, snapshot_files[relative]["snapshot_path"])
        if (
            not source.is_file()
            or _sha256(source) != expected
            or snapshot_files[relative].get("sha256") != expected
            or not copy.is_file()
            or _sha256(copy) != expected
        ):
            raise ValueError(f"comparable_v9_evidence_source_pin_mismatch:{relative}")

    compat_contract_path = _resolve(root, contract["compatibility_contract_path"])
    compat_contract = _load_json(compat_contract_path)
    compat_snapshot_path = _resolve(
        root, compat_contract["source_snapshot_receipt_path"]
    )
    pinned_inputs = {
        "protocol_sha256": _resolve(root, contract["protocol_path"]),
        "preflight_evidence_sha256": _resolve(root, contract["preflight_path"]),
        "reference_smoke_receipt_sha256": _resolve(
            root, contract["reference_smoke_receipt_path"]
        ),
        "feature_source_snapshot_receipt_sha256": _resolve(
            root, contract["feature_source_snapshot_receipt_path"]
        ),
        "v7_execution_contract_sha256": _resolve(
            root, contract["v7_execution_contract_path"]
        ),
        "v7_execution_source_snapshot_receipt_sha256": _resolve(
            root, contract["v7_execution_source_snapshot_receipt_path"]
        ),
        "compatibility_contract_sha256": compat_contract_path,
        "compatibility_source_snapshot_receipt_sha256": compat_snapshot_path,
    }
    for key, path in pinned_inputs.items():
        if _sha256(path) != contract.get(key):
            raise ValueError(f"comparable_v9_upstream_hash_mismatch:{key}")

    for key, path in (
        ("compatibility_smoke_receipt_sha256", compatibility_smoke_receipt_path),
        ("fit_failure_receipt_sha256", fit_failure_receipt_path),
    ):
        expected = contract.get(key)
        if not isinstance(expected, str) or _sha256(path) != expected:
            raise ValueError(f"comparable_v9_evidence_hash_mismatch:{key}")

    smoke = _load_json(compatibility_smoke_receipt_path)
    if smoke.get("schema_version") != "avm.data-v2.comparable-v7-compat-smoke.v1":
        raise ValueError("comparable_v9_compat_smoke_schema_mismatch")
    if smoke.get("status") != "PASS_NO_FIT":
        raise ValueError("comparable_v9_compat_smoke_not_pass")
    expected_smoke = {
        "cohort_manifest_sha256": contract["cohort_manifest_sha256"],
        "development_rows_sha256": contract["development_rows_sha256"],
        "fold_assignments_sha256": contract["fold_assignments_sha256"],
        "saved_t00_fit_matrix_sha256": contract["fold0_fit_matrix_sha256"],
        "saved_t00_query_matrix_sha256": contract["fold0_query_matrix_sha256"],
        "fit_rows": 6453,
        "query_rows": 1582,
        "encoded_fit_shape": [6453, 584],
        "encoded_query_shape": [1582, 584],
        "object_to_float64_comparison": "PASS_EXACT_VALUES_AND_NAN_POSITIONS",
        "candidate_preprocessor_fit_count": 0,
        "candidate_estimator_fit_count": 0,
        "prediction_or_scoring": False,
        "heldout_access": False,
    }
    for key, expected in expected_smoke.items():
        if smoke.get(key) != expected:
            raise ValueError(f"comparable_v9_compat_smoke_binding_mismatch:{key}")

    failure = _load_json(fit_failure_receipt_path)
    if failure.get("status") != "STOPPED_FIRST_OUTER_FOLD_PRE_ESTIMATOR_FIT":
        raise ValueError("comparable_v9_fit_failure_receipt_status_mismatch")
    counts = failure.get("completed_counts", {})
    expected_counts = {
        "candidate_preprocessor_fit": 1,
        "candidate_estimator_fit": 0,
        "candidate_prediction": 0,
        "serialized_pipeline": 0,
        "outer_fold_predictions": 0,
        "oof_rows": 0,
        "scored_oof_rows": 0,
    }
    if counts != expected_counts or failure.get("heldout_access") is not False:
        raise ValueError("comparable_v9_fit_failure_receipt_counts_mismatch")

    reviewer = _load_json(reviewer_gate_path)
    root_gate = _load_json(root_gate_path)
    if reviewer.get("status") != "PASS" or root_gate.get("status") != "PASS":
        raise ValueError("comparable_v9_reviewer_or_root_gate_not_pass")
    if root_gate.get("fit_authorization") != "AUTHORIZED_5_FOLD_COMPARABLE_V6":
        raise ValueError("comparable_v9_root_fit_authorization_missing")
    required = {
        "evidence_gate_source_snapshot_receipt_sha256": _sha256(
            evidence_source_snapshot_receipt_path
        ),
        "evidence_gate_contract_sha256": _sha256(evidence_contract_path),
        "compatibility_smoke_receipt_sha256": _sha256(
            compatibility_smoke_receipt_path
        ),
        "fit_failure_receipt_sha256": _sha256(fit_failure_receipt_path),
    }
    for key, expected in required.items():
        if reviewer.get(key) != expected or root_gate.get(key) != expected:
            raise ValueError(f"comparable_v9_gate_binding_mismatch:{key}")
    return required


def launch_candidate_v9(
    *,
    root: Path,
    evidence_contract_path: Path,
    compatibility_smoke_receipt_path: Path,
    fit_failure_receipt_path: Path,
    evidence_source_snapshot_receipt_path: Path,
    v8_arguments: dict[str, Any],
    delegate: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    evidence_contract_path = _resolve(root, evidence_contract_path)
    compatibility_smoke_receipt_path = _resolve(root, compatibility_smoke_receipt_path)
    fit_failure_receipt_path = _resolve(root, fit_failure_receipt_path)
    evidence_source_snapshot_receipt_path = _resolve(
        root, evidence_source_snapshot_receipt_path
    )
    reviewer_path = _resolve(root, v8_arguments["reviewer_gate_path"])
    root_gate_path = _resolve(root, v8_arguments["root_gate_path"])
    bindings = _validate_evidence_contract(
        root=root,
        evidence_contract_path=evidence_contract_path,
        compatibility_smoke_receipt_path=compatibility_smoke_receipt_path,
        fit_failure_receipt_path=fit_failure_receipt_path,
        evidence_source_snapshot_receipt_path=evidence_source_snapshot_receipt_path,
        reviewer_gate_path=reviewer_path,
        root_gate_path=root_gate_path,
    )
    if delegate is None:
        delegate = launch_candidate_v8
    result = delegate(root=root, **v8_arguments)
    return {"evidence_gate_bindings": bindings, "candidate_result": result}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--evidence-contract", type=Path, required=True)
    parser.add_argument("--compatibility-smoke-receipt", type=Path, required=True)
    parser.add_argument("--fit-failure-receipt", type=Path, required=True)
    parser.add_argument(
        "--evidence-source-snapshot-receipt", type=Path, required=True
    )
    parser.add_argument("--compatibility-contract", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--smoke-receipt", type=Path, required=True)
    parser.add_argument("--feature-snapshot-receipt", type=Path, required=True)
    parser.add_argument("--v7-execution-contract", type=Path, required=True)
    parser.add_argument(
        "--v7-execution-snapshot-receipt", type=Path, required=True
    )
    parser.add_argument("--reviewer-gate", type=Path, required=True)
    parser.add_argument("--root-gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    launch_candidate_v9(
        root=args.root,
        evidence_contract_path=args.evidence_contract,
        compatibility_smoke_receipt_path=args.compatibility_smoke_receipt,
        fit_failure_receipt_path=args.fit_failure_receipt,
        evidence_source_snapshot_receipt_path=args.evidence_source_snapshot_receipt,
        v8_arguments={
            "compatibility_contract_path": args.compatibility_contract,
            "protocol_path": args.protocol,
            "preflight_path": args.preflight,
            "smoke_receipt_path": args.smoke_receipt,
            "feature_snapshot_receipt_path": args.feature_snapshot_receipt,
            "v7_execution_contract_path": args.v7_execution_contract,
            "v7_execution_snapshot_receipt_path": args.v7_execution_snapshot_receipt,
            "reviewer_gate_path": args.reviewer_gate,
            "root_gate_path": args.root_gate,
            "output": args.output,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
