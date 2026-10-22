"""Hash-scoped entrypoint for the typed comparison shim around sealed v6."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.run_data_v2_comparable_v7_compat import run_candidate_compat
from scripts.run_data_v2_comparable_v7_launch import launch_candidate as launch_v7


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("comparable_v8_gate_json_not_object")
    return value


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _validate_compat_contract(
    *,
    root: Path,
    compatibility_contract_path: Path,
    protocol_path: Path,
    preflight_path: Path,
    smoke_receipt_path: Path,
    feature_snapshot_receipt_path: Path,
    v7_execution_contract_path: Path,
    v7_execution_snapshot_receipt_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
) -> dict[str, str]:
    contract = _load_json(compatibility_contract_path)
    if (
        contract.get("schema_version")
        != "avm.round2-extension.comparable-v8-compatibility-contract.v1"
        or contract.get("status") != "FROZEN_PREFIT"
    ):
        raise ValueError("comparable_v8_compatibility_contract_not_frozen")

    input_paths = {
        "protocol_sha256": protocol_path,
        "preflight_evidence_sha256": preflight_path,
        "reference_smoke_receipt_sha256": smoke_receipt_path,
        "feature_source_snapshot_receipt_sha256": feature_snapshot_receipt_path,
        "v7_execution_contract_sha256": v7_execution_contract_path,
        "v7_execution_source_snapshot_receipt_sha256": (
            v7_execution_snapshot_receipt_path
        ),
    }
    for key, path in input_paths.items():
        if _sha256(path) != contract.get(key):
            raise ValueError(f"comparable_v8_compat_input_hash_mismatch:{key}")

    pins = contract.get("source_pins", {})
    snapshot_path = _resolve(root, contract["source_snapshot_receipt_path"])
    snapshot = _load_json(snapshot_path)
    contract_sha = _sha256(compatibility_contract_path)
    if snapshot.get("status") != "PASS":
        raise ValueError("comparable_v8_compat_snapshot_not_pass")
    if snapshot.get("compatibility_contract_sha256") != contract_sha:
        raise ValueError("comparable_v8_compat_snapshot_contract_hash_mismatch")
    snapshot_files = {item["path"]: item for item in snapshot.get("files", [])}
    if set(snapshot_files) != set(pins):
        raise ValueError("comparable_v8_compat_snapshot_path_set_mismatch")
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
            raise ValueError(f"comparable_v8_compat_source_pin_mismatch:{relative}")

    execution_snapshot_sha = _sha256(v7_execution_snapshot_receipt_path)
    required = {
        "compatibility_contract_sha256": contract_sha,
        "compatibility_source_snapshot_receipt_sha256": _sha256(snapshot_path),
        "protocol_sha256": _sha256(protocol_path),
        "preflight_evidence_sha256": _sha256(preflight_path),
        "reference_smoke_receipt_sha256": _sha256(smoke_receipt_path),
        "feature_source_snapshot_receipt_sha256": _sha256(
            feature_snapshot_receipt_path
        ),
        "v7_execution_contract_sha256": _sha256(v7_execution_contract_path),
        "v7_execution_source_snapshot_receipt_sha256": execution_snapshot_sha,
    }
    reviewer = _load_json(reviewer_gate_path)
    root_gate = _load_json(root_gate_path)
    for key, expected in required.items():
        if reviewer.get(key) != expected or root_gate.get(key) != expected:
            raise ValueError(f"comparable_v8_compat_gate_binding_mismatch:{key}")
    if root_gate.get("fit_authorization") != "AUTHORIZED_5_FOLD_COMPARABLE_V6":
        raise ValueError("comparable_v8_root_fit_authorization_missing")
    return required


def launch_candidate_v8(
    *,
    root: Path,
    compatibility_contract_path: Path,
    protocol_path: Path,
    preflight_path: Path,
    smoke_receipt_path: Path,
    feature_snapshot_receipt_path: Path,
    v7_execution_contract_path: Path,
    v7_execution_snapshot_receipt_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
    output: Path,
    delegate: Callable[..., dict[str, Any]] = run_candidate_compat,
) -> dict[str, Any]:
    root = root.resolve()
    resolved = {
        "protocol_path": _resolve(root, protocol_path),
        "preflight_path": _resolve(root, preflight_path),
        "smoke_receipt_path": _resolve(root, smoke_receipt_path),
        "feature_snapshot_receipt_path": _resolve(root, feature_snapshot_receipt_path),
        "v7_execution_contract_path": _resolve(root, v7_execution_contract_path),
        "v7_execution_snapshot_receipt_path": _resolve(
            root, v7_execution_snapshot_receipt_path
        ),
        "reviewer_gate_path": _resolve(root, reviewer_gate_path),
        "root_gate_path": _resolve(root, root_gate_path),
    }
    bindings = _validate_compat_contract(
        root=root,
        compatibility_contract_path=_resolve(root, compatibility_contract_path),
        **resolved,
    )
    output_path = _resolve(root, output)
    result = launch_v7(
        root=root,
        execution_contract_path=resolved["v7_execution_contract_path"],
        protocol_path=resolved["protocol_path"],
        preflight_path=resolved["preflight_path"],
        smoke_receipt_path=resolved["smoke_receipt_path"],
        source_snapshot_receipt_path=resolved["feature_snapshot_receipt_path"],
        execution_source_snapshot_receipt_path=(
            resolved["v7_execution_snapshot_receipt_path"]
        ),
        reviewer_gate_path=resolved["reviewer_gate_path"],
        root_gate_path=resolved["root_gate_path"],
        output=output_path,
        delegate=delegate,
    )
    return {"compatibility_bindings": bindings, "launch_result": result}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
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
    launch_candidate_v8(
        root=args.root,
        compatibility_contract_path=args.compatibility_contract,
        protocol_path=args.protocol,
        preflight_path=args.preflight,
        smoke_receipt_path=args.smoke_receipt,
        feature_snapshot_receipt_path=args.feature_snapshot_receipt,
        v7_execution_contract_path=args.v7_execution_contract,
        v7_execution_snapshot_receipt_path=args.v7_execution_snapshot_receipt,
        reviewer_gate_path=args.reviewer_gate,
        root_gate_path=args.root_gate,
        output=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
