import hashlib
import json

import pytest

from scripts.run_data_v2_comparable_v7_launch import launch_candidate


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _launch_inputs(tmp_path):
    source_file = tmp_path / "source.py"
    source_file.write_text("pinned source", encoding="utf-8")
    source_pin = _sha(source_file)
    protocol = _write(
        tmp_path / "protocol.json",
        {
            "status": "FROZEN_PRE_FIT",
            "cohort_manifest_sha256": "cohort-sha",
            "development_rows_sha256": "rows-sha",
            "fold_assignments_sha256": "folds-sha",
            "t00_fit_manifest_sha256": "t00-sha",
        },
    )
    snapshot = _write(tmp_path / "snapshot.json", {"status": "PASS"})
    preflight = _write(
        tmp_path / "preflight.json",
        {
            "status": "PREFLIGHT_PASS_NO_FIT",
            "protocol_sha256": _sha(protocol),
            "source_snapshot_receipt_sha256": _sha(snapshot),
            "cohort_manifest_sha256": "cohort-sha",
            "development_rows_sha256": "rows-sha",
            "fold_assignments_sha256": "folds-sha",
            "t00_fit_manifest_sha256": "t00-sha",
        },
    )
    smoke = _write(
        tmp_path / "smoke.json",
        {
            "status": "PASS_NO_FIT",
            "protocol_sha256": _sha(protocol),
            "source_snapshot_receipt_sha256": _sha(snapshot),
            "cohort_manifest_sha256": "cohort-sha",
            "development_rows_sha256": "rows-sha",
            "fold_assignments_sha256": "folds-sha",
            "t00_fit_manifest_sha256": "t00-sha",
            "outer_fold_count": 5,
            "outer_query_rows_with_full_raw_reference_matrix_check": 8035,
            "outer_fit_rows_with_full_raw_reference_matrix_check": 32140,
            "sampled_inner_reference_aligned_features": 25,
            "sampled_outer_reference_aligned_features": 5,
            "estimator_fit_count": 0,
            "preprocessor_fit_count": 0,
            "prediction_or_scoring": False,
            "heldout_targets_or_text_accessed": False,
        },
    )
    contract = _write(
        tmp_path / "execution_contract.json",
        {
            "schema_version": (
                "avm.round2-extension.comparable-v7-execution-contract.v1"
            ),
            "status": "FROZEN_PRE_FIT",
            "protocol_sha256": _sha(protocol),
            "preflight_evidence_sha256": _sha(preflight),
            "reference_smoke_receipt_sha256": _sha(smoke),
            "source_snapshot_receipt_sha256": _sha(snapshot),
            "source_pins": {"source.py": source_pin},
        },
    )
    snapshot_copy = tmp_path / "snapshot_copy.py"
    snapshot_copy.write_bytes(source_file.read_bytes())
    execution_snapshot = _write(
        tmp_path / "execution_snapshot.json",
        {
            "status": "PASS",
            "execution_contract_sha256": _sha(contract),
            "files": [
                {
                    "path": "source.py",
                    "sha256": source_pin,
                    "snapshot_path": "snapshot_copy.py",
                }
            ],
        },
    )
    reviewer = _write(
        tmp_path / "reviewer.json",
        {
            "status": "PASS",
            "execution_contract_sha256": _sha(contract),
            "execution_source_snapshot_receipt_sha256": _sha(execution_snapshot),
            "protocol_sha256": _sha(protocol),
            "preflight_evidence_sha256": _sha(preflight),
            "reference_smoke_receipt_sha256": _sha(smoke),
            "source_snapshot_receipt_sha256": _sha(snapshot),
            "cohort_manifest_sha256": "cohort-sha",
        },
    )
    root_gate = _write(
        tmp_path / "root.json",
        {
            "status": "PASS",
            "fit_authorization": "AUTHORIZED_5_FOLD_COMPARABLE_V6",
            "execution_contract_sha256": _sha(contract),
            "execution_source_snapshot_receipt_sha256": _sha(execution_snapshot),
            "protocol_sha256": _sha(protocol),
            "preflight_evidence_sha256": _sha(preflight),
            "reference_smoke_receipt_sha256": _sha(smoke),
            "source_snapshot_receipt_sha256": _sha(snapshot),
            "cohort_manifest_sha256": "cohort-sha",
            "independent_reviewer_gate_sha256": _sha(reviewer),
        },
    )
    return {
        "root": tmp_path,
        "execution_contract_path": contract,
        "protocol_path": protocol,
        "preflight_path": preflight,
        "smoke_receipt_path": smoke,
        "source_snapshot_receipt_path": snapshot,
        "execution_source_snapshot_receipt_path": execution_snapshot,
        "reviewer_gate_path": reviewer,
        "root_gate_path": root_gate,
        "output": tmp_path / "candidate",
    }


@pytest.mark.parametrize("failure", ["missing", "swapped", "stale"])
def test_smoke_binding_failures_reject_before_candidate_delegate(tmp_path, failure):
    kwargs = _launch_inputs(tmp_path)
    called = []

    if failure == "missing":
        kwargs["smoke_receipt_path"] = tmp_path / "missing-smoke.json"
    elif failure == "swapped":
        kwargs["smoke_receipt_path"] = _write(
            tmp_path / "swapped-smoke.json",
            {
                **json.loads(kwargs["smoke_receipt_path"].read_text()),
                "outer_query_rows_with_full_raw_reference_matrix_check": 8034,
            },
        )
    else:
        _write(
            kwargs["smoke_receipt_path"],
            {"status": "PASS_NO_FIT", "protocol_sha256": "stale"},
        )

    with pytest.raises((ValueError, OSError)):
        launch_candidate(**kwargs, delegate=lambda **_: called.append(True))
    assert called == []
