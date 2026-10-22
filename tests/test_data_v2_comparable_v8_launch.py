import hashlib
import json

import pytest

from scripts.run_data_v2_comparable_v8_launch import _validate_compat_contract


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs(tmp_path):
    names = [
        "protocol",
        "preflight",
        "smoke",
        "feature_snapshot",
        "v7_contract",
        "v7_snapshot",
    ]
    inputs = {name: _write(tmp_path / f"{name}.json", {"id": name}) for name in names}
    source = tmp_path / "compat_source.py"
    source.write_text("compat source", encoding="utf-8")
    source_copy = tmp_path / "compat_source_copy.py"
    source_copy.write_bytes(source.read_bytes())
    contract = _write(
        tmp_path / "compat_contract.json",
        {
            "schema_version": (
                "avm.round2-extension.comparable-v8-compatibility-contract.v1"
            ),
            "status": "FROZEN_PREFIT",
            "source_snapshot_receipt_path": "compat_snapshot.json",
            "source_pins": {"compat_source.py": _sha(source)},
            "protocol_sha256": _sha(inputs["protocol"]),
            "preflight_evidence_sha256": _sha(inputs["preflight"]),
            "reference_smoke_receipt_sha256": _sha(inputs["smoke"]),
            "feature_source_snapshot_receipt_sha256": _sha(inputs["feature_snapshot"]),
            "v7_execution_contract_sha256": _sha(inputs["v7_contract"]),
            "v7_execution_source_snapshot_receipt_sha256": _sha(inputs["v7_snapshot"]),
        },
    )
    compat_snapshot = _write(
        tmp_path / "compat_snapshot.json",
        {
            "status": "PASS",
            "compatibility_contract_sha256": _sha(contract),
            "files": [
                {
                    "path": "compat_source.py",
                    "sha256": _sha(source),
                    "snapshot_path": "compat_source_copy.py",
                }
            ],
        },
    )
    reviewer = tmp_path / "reviewer.json"
    root_gate = tmp_path / "root.json"
    common = {
        "compatibility_contract_sha256": _sha(contract),
        "compatibility_source_snapshot_receipt_sha256": _sha(compat_snapshot),
        "protocol_sha256": _sha(inputs["protocol"]),
        "preflight_evidence_sha256": _sha(inputs["preflight"]),
        "reference_smoke_receipt_sha256": _sha(inputs["smoke"]),
        "feature_source_snapshot_receipt_sha256": _sha(inputs["feature_snapshot"]),
        "v7_execution_contract_sha256": _sha(inputs["v7_contract"]),
        "v7_execution_source_snapshot_receipt_sha256": _sha(inputs["v7_snapshot"]),
    }
    _write(reviewer, {"status": "PASS", **common})
    _write(
        root_gate,
        {
            "status": "PASS",
            "fit_authorization": "AUTHORIZED_5_FOLD_COMPARABLE_V6",
            **common,
        },
    )
    return {
        "root": tmp_path,
        "compatibility_contract_path": contract,
        "protocol_path": inputs["protocol"],
        "preflight_path": inputs["preflight"],
        "smoke_receipt_path": inputs["smoke"],
        "feature_snapshot_receipt_path": inputs["feature_snapshot"],
        "v7_execution_contract_path": inputs["v7_contract"],
        "v7_execution_snapshot_receipt_path": inputs["v7_snapshot"],
        "reviewer_gate_path": reviewer,
        "root_gate_path": root_gate,
    }


def test_compat_execution_contract_and_snapshot_bind_all_inputs(tmp_path):
    result = _validate_compat_contract(**_inputs(tmp_path))
    assert result["reference_smoke_receipt_sha256"]


def test_stale_smoke_is_rejected_by_compat_gate(tmp_path):
    kwargs = _inputs(tmp_path)
    _write(kwargs["smoke_receipt_path"], {"id": "stale"})
    with pytest.raises(
        ValueError, match="input_hash_mismatch:reference_smoke_receipt_sha256"
    ):
        _validate_compat_contract(**kwargs)
