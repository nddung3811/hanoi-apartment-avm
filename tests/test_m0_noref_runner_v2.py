import pytest

from scripts.run_data_v2_m0_noref_v2 import _versions, run_candidate


def test_m0_runner_fails_closed_without_explicit_fit_authorization(tmp_path):
    import hashlib
    import json

    def write(path, value):
        path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
        return path

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    snapshot = write(tmp_path / "snapshot.json", {"status": "PASS"})
    protocol = write(
        tmp_path / "protocol.json",
        {
            "schema_version": "avm.round2-extension.m0-noref-protocol.v2",
            "status": "FROZEN_PRE_FIT",
            "cohort_manifest_sha256": "cohort",
            "geo_parity_receipt_sha256": "geo",
            "source_snapshot_receipt_path": "snapshot.json",
            "source_pins": {},
            "candidate_output_path": "candidate_output",
        },
    )
    write(snapshot, {"status": "PASS", "protocol_sha256": sha(protocol), "files": []})
    preflight = write(
        tmp_path / "preflight.json",
        {
            "status": "PASS_NO_FIT",
            "rows": 8035,
            "fold_count": 5,
            "dev_preprocessor_fit_count": 0,
            "dev_estimator_fit_count": 0,
            "prediction_or_scoring": False,
            "heldout_targets_or_text_accessed": False,
            "protocol_sha256": sha(protocol),
            "source_snapshot_receipt_sha256": sha(snapshot),
            "cohort_manifest_sha256": "cohort",
            "geo_parity_receipt_sha256": "geo",
        },
    )
    bindings = {
        "m0_protocol_sha256": sha(protocol),
        "m0_preflight_evidence_sha256": sha(preflight),
        "m0_source_snapshot_receipt_sha256": sha(snapshot),
        "cohort_manifest_sha256": "cohort",
        "m0_geo_parity_receipt_sha256": "geo",
    }
    reviewer = write(tmp_path / "reviewer.json", {"status": "PASS", **bindings})
    root_gate = write(
        tmp_path / "root_gate.json",
        {
            "status": "PASS",
            **bindings,
            "selected_treatment": "M0",
            "paired_comparable_decision_sha256": "a" * 64,
            "independent_reviewer_gate_sha256": sha(reviewer),
        },
    )
    output = tmp_path / "candidate_output"
    with pytest.raises(ValueError, match="explicit_fit_authorization_missing"):
        run_candidate(
            root=tmp_path,
            protocol_path=protocol,
            preflight_path=preflight,
            reviewer_gate_path=reviewer,
            root_gate_path=root_gate,
            output=output,
            validate_only=True,
        )
    assert not output.exists()


def test_m0_runner_gate_dry_run_validates_bindings_without_fitting(tmp_path):
    import hashlib
    import json

    def write(path, value):
        path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
        return path

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    source = tmp_path / "pinned_source.py"
    source.write_text("pinned", encoding="utf-8")
    source_copy = tmp_path / "snapshot" / "pinned_source.py"
    source_copy.parent.mkdir()
    source_copy.write_bytes(source.read_bytes())
    protocol = write(
        tmp_path / "protocol.json",
        {
            "schema_version": "avm.round2-extension.m0-noref-protocol.v2",
            "status": "FROZEN_PRE_FIT",
            "cohort_manifest_sha256": "cohort",
            "geo_parity_receipt_sha256": "geo",
            "runtime": _versions(),
            "source_pins": {"pinned_source.py": sha(source)},
            "source_snapshot_receipt_path": "snapshot.json",
            "candidate_output_path": "candidate_output",
        },
    )
    snapshot = write(
        tmp_path / "snapshot.json",
        {
            "status": "PASS",
            "protocol_sha256": sha(protocol),
            "files": [
                {
                    "path": "pinned_source.py",
                    "sha256": sha(source),
                    "snapshot_path": "snapshot/pinned_source.py",
                }
            ],
        },
    )
    preflight = write(
        tmp_path / "preflight.json",
        {
            "status": "PASS_NO_FIT",
            "rows": 8035,
            "fold_count": 5,
            "dev_preprocessor_fit_count": 0,
            "dev_estimator_fit_count": 0,
            "prediction_or_scoring": False,
            "heldout_targets_or_text_accessed": False,
            "protocol_sha256": sha(protocol),
            "source_snapshot_receipt_sha256": sha(snapshot),
            "cohort_manifest_sha256": "cohort",
            "geo_parity_receipt_sha256": "geo",
        },
    )
    bindings = {
        "m0_protocol_sha256": sha(protocol),
        "m0_preflight_evidence_sha256": sha(preflight),
        "m0_source_snapshot_receipt_sha256": sha(snapshot),
        "cohort_manifest_sha256": "cohort",
        "m0_geo_parity_receipt_sha256": "geo",
    }
    reviewer = write(tmp_path / "reviewer.json", {"status": "PASS", **bindings})
    write(
        tmp_path / "root_gate.json",
        {
            "status": "PASS",
            "fit_authorization": "AUTHORIZED_M0_FIVE_FOLD_OOF",
            "selected_treatment": "M0",
            "paired_comparable_decision_sha256": "b" * 64,
            "independent_reviewer_gate_sha256": sha(reviewer),
            **bindings,
        },
    )
    output = tmp_path / "candidate_output"
    result = run_candidate(
        root=tmp_path,
        protocol_path=protocol,
        preflight_path=preflight,
        reviewer_gate_path=reviewer,
        root_gate_path=tmp_path / "root_gate.json",
        output=output,
        validate_only=True,
    )
    assert result["status"] == "FIT_GATES_VALIDATED_NO_FIT"
    assert result["pipeline_fit_count"] == 0
    assert result["preprocessor_fit_count"] == 0
    assert not output.exists()
