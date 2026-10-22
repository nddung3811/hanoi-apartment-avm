"""V10 execution entrypoint with fitted-preprocessor serialization wiring."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from scripts.run_data_v2_comparable_v8_launch import launch_candidate_v8
from scripts.run_data_v2_comparable_v9_launch import launch_candidate_v9
from scripts.run_data_v2_comparable_v10_compat import run_candidate


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _json(p: Path) -> dict[str, Any]:
    v = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(v, dict):
        raise ValueError("comparable_v10_gate_json_not_object")
    return v


def _resolve(root: Path, value: str | Path) -> Path:
    p = Path(value)
    return (p if p.is_absolute() else root / p).resolve()


def validate_v10_execution(
    *,
    root: Path,
    contract_path: Path,
    snapshot_path: Path,
    reviewer_path: Path,
    root_gate_path: Path,
) -> dict[str, str]:
    c = _json(contract_path)
    s = _json(snapshot_path)
    reviewer = _json(reviewer_path)
    root_gate = _json(root_gate_path)
    if (
        c.get("schema_version")
        != "avm.round2-extension.comparable-v10-execution-contract.v1"
        or c.get("status") != "FROZEN_PRE_FIT"
    ):
        raise ValueError("comparable_v10_contract_not_frozen")
    csha = _sha(contract_path)
    ssha = _sha(snapshot_path)
    if s.get("status") != "PASS" or s.get("execution_contract_sha256") != csha:
        raise ValueError("comparable_v10_snapshot_binding_mismatch")
    pins = c.get("source_pins", {})
    files = {x["path"]: x for x in s.get("files", [])}
    if set(pins) != set(files):
        raise ValueError("comparable_v10_snapshot_path_set_mismatch")
    for rel, digest in pins.items():
        live = _resolve(root, rel)
        copy = _resolve(root, files[rel]["snapshot_path"])
        if (
            not live.is_file()
            or _sha(live) != digest
            or files[rel].get("sha256") != digest
            or not copy.is_file()
            or _sha(copy) != digest
        ):
            raise ValueError(f"comparable_v10_source_pin_mismatch:{rel}")
    bindings = {
        "v10_execution_contract_sha256": csha,
        "v10_source_snapshot_receipt_sha256": ssha,
    }
    if reviewer.get("status") != "PASS" or root_gate.get("status") != "PASS":
        raise ValueError("comparable_v10_reviewer_or_root_not_pass")
    for k, v in bindings.items():
        if reviewer.get(k) != v or root_gate.get(k) != v:
            raise ValueError(f"comparable_v10_gate_binding_mismatch:{k}")
    return bindings


def _delegate_v10(*, root: Path, **kwargs: Any) -> dict[str, Any]:
    return launch_candidate_v8(root=root, **kwargs, delegate=run_candidate)


def launch_candidate_v10(
    *,
    root: Path,
    contract_path: Path,
    snapshot_path: Path,
    reviewer_path: Path,
    root_gate_path: Path,
    **v9_kwargs: Any,
) -> dict[str, Any]:
    root = root.resolve()
    contract_path = _resolve(root, contract_path)
    snapshot_path = _resolve(root, snapshot_path)
    reviewer_path = _resolve(root, reviewer_path)
    root_gate_path = _resolve(root, root_gate_path)
    bindings = validate_v10_execution(
        root=root,
        contract_path=contract_path,
        snapshot_path=snapshot_path,
        reviewer_path=reviewer_path,
        root_gate_path=root_gate_path,
    )
    result = launch_candidate_v9(root=root, **v9_kwargs, delegate=_delegate_v10)
    return {"v10_execution_bindings": bindings, "candidate_result": result}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--v10-contract", type=Path, required=True)
    p.add_argument("--v10-snapshot", type=Path, required=True)
    p.add_argument("--evidence-contract", type=Path, required=True)
    p.add_argument("--compatibility-smoke-receipt", type=Path, required=True)
    p.add_argument("--fit-failure-receipt", type=Path, required=True)
    p.add_argument("--evidence-source-snapshot-receipt", type=Path, required=True)
    p.add_argument("--compatibility-contract", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--preflight", type=Path, required=True)
    p.add_argument("--smoke-receipt", type=Path, required=True)
    p.add_argument("--feature-snapshot-receipt", type=Path, required=True)
    p.add_argument("--v7-execution-contract", type=Path, required=True)
    p.add_argument("--v7-execution-snapshot-receipt", type=Path, required=True)
    p.add_argument("--reviewer-gate", type=Path, required=True)
    p.add_argument("--root-gate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    launch_candidate_v10(
        root=a.root,
        contract_path=a.v10_contract,
        snapshot_path=a.v10_snapshot,
        reviewer_path=a.reviewer_gate,
        root_gate_path=a.root_gate,
        evidence_contract_path=a.evidence_contract,
        compatibility_smoke_receipt_path=a.compatibility_smoke_receipt,
        fit_failure_receipt_path=a.fit_failure_receipt,
        evidence_source_snapshot_receipt_path=a.evidence_source_snapshot_receipt,
        v8_arguments={
            "compatibility_contract_path": a.compatibility_contract,
            "protocol_path": a.protocol,
            "preflight_path": a.preflight,
            "smoke_receipt_path": a.smoke_receipt,
            "feature_snapshot_receipt_path": a.feature_snapshot_receipt,
            "v7_execution_contract_path": a.v7_execution_contract,
            "v7_execution_snapshot_receipt_path": a.v7_execution_snapshot_receipt,
            "reviewer_gate_path": a.reviewer_gate,
            "root_gate_path": a.root_gate,
            "output": a.output,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
