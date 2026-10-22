from __future__ import annotations

import hashlib
import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts/evaluate_avm_scope10216_stage1_adapter_v11.py"
SPEC = importlib.util.spec_from_file_location("stage1_adapter_v11", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


def _manifest_reuse_pin_shape() -> dict:
    result = {}
    for name, spec in adapter.REUSE_PINS.items():
        keys = [
            "ledger_path",
            "ledger_sha256",
            "review_receipt_path",
            "review_receipt_sha256",
        ]
        if name == "exact113":
            keys.extend(["correction_proposals_path", "correction_proposals_sha256"])
        result[name] = {key: spec[key] for key in keys}
    return result


def test_reuse_pin_validator_accepts_frozen_manifest_shape_without_counts() -> None:
    adapter.validate_reuse_pin_manifest(_manifest_reuse_pin_shape())


def test_reuse_pin_validator_rejects_missing_or_wrong_hashes() -> None:
    pins = deepcopy(_manifest_reuse_pin_shape())
    pins["exact113"].pop("ledger_sha256")
    with pytest.raises(ValueError, match="source_evidence_reuse_pin_mismatch:exact113"):
        adapter.validate_reuse_pin_manifest(pins)
    pins = deepcopy(_manifest_reuse_pin_shape())
    pins["manual26"]["ledger_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source_evidence_reuse_pin_mismatch:manual26"):
        adapter.validate_reuse_pin_manifest(pins)


def test_reuse_pin_validator_rejects_wrong_manifest_counts_when_present() -> None:
    pins = deepcopy(_manifest_reuse_pin_shape())
    pins["exact113"]["expected_source_verdict_counts"] = {"SOURCE_SUPPORTED": 1}
    with pytest.raises(
        ValueError, match="source_evidence_reuse_pin_optional_mismatch:exact113"
    ):
        adapter.validate_reuse_pin_manifest(pins)


def test_validation_baseline_manifest_compact_pin_is_accepted() -> None:
    adapter.validate_baseline_review_manifest_pin(
        {
            "path": adapter.BASELINE_OUTPUT_REVIEW,
            "sha256": adapter.BASELINE_OUTPUT_REVIEW_SHA256,
        }
    )


@pytest.mark.parametrize(
    "pin",
    [
        {"path": "other.json", "sha256": adapter.BASELINE_OUTPUT_REVIEW_SHA256},
        {"path": adapter.BASELINE_OUTPUT_REVIEW, "sha256": "0" * 64},
        {
            "path": adapter.BASELINE_OUTPUT_REVIEW,
            "sha256": adapter.BASELINE_OUTPUT_REVIEW_SHA256,
            "status": "PASS",
        },
    ],
)
def test_validation_baseline_manifest_compact_pin_rejects_mismatch(pin) -> None:
    with pytest.raises(
        ValueError, match="validation_baseline_review_manifest_pin_mismatch"
    ):
        adapter.validate_baseline_review_manifest_pin(pin)


def _baseline_wrapper_and_review() -> tuple[dict, dict]:
    wrapper = {
        "schema_version": adapter.BASELINE_WRAPPER_SCHEMA,
        "status": adapter.BASELINE_WRAPPER_STATUS,
        "qa_ruleset_sha256": adapter.BASELINE_QA_RULESET_SHA256,
        "wrapper_code_sha256": adapter.BASELINE_WRAPPER_CODE_SHA256,
        "wrapper_gate_sha256": adapter.BASELINE_WRAPPER_GATE_SHA256,
        "pending_reader_gate_sha256": adapter.BASELINE_PENDING_GATE_SHA256,
        "legacy_reader_gate_sha256": adapter.BASELINE_LEGACY_READER_GATE_SHA256,
        "baseline_packet_sha256": adapter.BASELINE_PACKET_SHA256,
        "baseline_receipt_sha256": adapter.BASELINE_READER_RECEIPT_SHA256,
        "validation_rows": 949,
        "test_rows": 0,
        "test_targets_decoded": 0,
        "target_fields_read": True,
    }
    review = {
        "schema_version": adapter.BASELINE_OUTPUT_REVIEW_PIN["schema_version"],
        "status": adapter.BASELINE_OUTPUT_REVIEW_PIN["status"],
        "outputs": {
            "packet": {
                "path": adapter.BASELINE_PACKET_PATH,
                "sha256": adapter.BASELINE_PACKET_SHA256,
                "rows": 949,
            },
            "reader_receipt": {
                "path": adapter.BASELINE_READER_RECEIPT_PATH,
                "sha256": adapter.BASELINE_READER_RECEIPT_SHA256,
                "status": "PASS",
                "generation_gate_sha256": adapter.BASELINE_LEGACY_READER_GATE_SHA256,
            },
            "wrapper_receipt": {
                "path": adapter.BASELINE_WRAPPER_RECEIPT,
                "sha256": adapter.BASELINE_WRAPPER_RECEIPT_SHA256,
                "status": adapter.BASELINE_WRAPPER_STATUS,
                "wrapper_code_sha256": adapter.BASELINE_WRAPPER_CODE_SHA256,
                "wrapper_gate_sha256": adapter.BASELINE_WRAPPER_GATE_SHA256,
                "pending_reader_gate_sha256": adapter.BASELINE_PENDING_GATE_SHA256,
                "legacy_reader_gate_sha256": adapter.BASELINE_LEGACY_READER_GATE_SHA256,
            },
        },
        "identity_and_partition_checks": {
            "packet_record_count": 949,
            "unique_observation_ids": 949,
            "duplicate_observation_ids": 0,
            "missing_expected_validation_ids": 0,
            "unexpected_or_nonvalidation_ids": 0,
            "all_partition_metadata_validation": True,
            "observation_ids_sha256": (
                "c63e12a1ee89efe7bd3528c695c4006985e410a7c454fe38aca443d766264991"
            ),
            "baseline_record_indices_count": 949,
            "unique_baseline_record_indices": 949,
            "baseline_record_index_set_sha256": (
                "2797af69540a2e62d399b0f355fe3c932a22d43d19ed61f42ee0418501f53608"
            ),
        },
        "field_and_protection_checks": {
            "reader_allowed_field_paths": ["asking_price_vnd", "area_m2"],
            "reader_receipt_decoded_field_counts": {
                "asking_price_vnd": 949,
                "area_m2": 949,
            },
            "reader_receipt_test_baseline_rows": 0,
            "reader_receipt_test_targets_decoded": 0,
            "reader_receipt_free_text_or_unknown_field_decode_count": 0,
            "reader_receipt_prediction_or_performance_decode_count": 0,
            "test_baseline_decode_authorized": False,
            "protected_or_outside_scope_decode_count": 0,
            "packet_property_names_within_reader_output_schema": True,
        },
        "input_pin_closure": {
            "qa_ruleset_sha256": adapter.BASELINE_QA_RULESET_SHA256,
            "ruleset_manifest_sha256": adapter.BASE_PREDICATE_RULESET_SHA256,
            "root_go_gate_sha256": adapter.BASELINE_WRAPPER_GATE_SHA256,
            "pending_gate_sha256": adapter.BASELINE_PENDING_GATE_SHA256,
            "baseline_source_sha256": adapter.BASELINE_SOURCE_SHA256,
            "partition_contract_sha256": adapter.CONTRACT_SHA256,
            "baseline_reader_code_sha256": adapter.BASELINE_READER_CODE_SHA256,
            "identity_loader_code_sha256": adapter.BASELINE_IDENTITY_LOADER_SHA256,
            "compatibility_freeze_sha256": adapter.BASELINE_COMPAT_FREEZE_SHA256,
            "pin_result": "PASS",
        },
        "review_limits": {
            "target_values_read_or_inspected": False,
            "target_values_displayed_or_summarized": False,
            "source_semantics_adjudicated": False,
            "stage1_qa_run": False,
        },
    }
    return wrapper, review


def test_reviewed_wrapper_receipt_normalizes_for_unchanged_frozen_consumer() -> None:
    wrapper, review = _baseline_wrapper_and_review()
    normalized = adapter.normalize_reviewed_baseline_wrapper_receipt(
        wrapper,
        review,
        packet_sha256=adapter.BASELINE_PACKET_SHA256,
        wrapper_receipt_sha256=adapter.BASELINE_WRAPPER_RECEIPT_SHA256,
    )
    assert normalized == {
        "status": "PASS",
        "phase": "HELDOUT_VALIDATION_SEALED_BASELINE_GENERATION",
        "output_packet_sha256": adapter.BASELINE_PACKET_SHA256,
        "baseline_source_sha256": adapter.BASELINE_SOURCE_SHA256,
        "partition_contract_sha256": adapter.CONTRACT_SHA256,
        "test_targets_decoded": 0,
    }


@pytest.mark.parametrize(
    ("target", "path", "value"),
    [
        ("wrapper", "status", "FAIL"),
        ("wrapper", "test_targets_decoded", 1),
        ("wrapper", "baseline_packet_sha256", "0" * 64),
        ("review", "identity_and_partition_checks.duplicate_observation_ids", 1),
        (
            "review",
            "field_and_protection_checks.protected_or_outside_scope_decode_count",
            1,
        ),
        ("review", "outputs.reader_receipt.status", "FAIL"),
    ],
)
def test_reviewed_wrapper_normalization_fails_closed(target, path, value) -> None:
    wrapper, review = _baseline_wrapper_and_review()
    root = wrapper if target == "wrapper" else review
    segments = path.split(".")
    for segment in segments[:-1]:
        root = root[segment]
    root[segments[-1]] = value
    with pytest.raises(ValueError):
        adapter.normalize_reviewed_baseline_wrapper_receipt(
            wrapper,
            review,
            packet_sha256=adapter.BASELINE_PACKET_SHA256,
            wrapper_receipt_sha256=adapter.BASELINE_WRAPPER_RECEIPT_SHA256,
        )


def test_manual26_projection_reads_reviewed_verdict_schema(
    monkeypatch, tmp_path
) -> None:
    evidence = tmp_path / "manual26.jsonl"
    evidence.write_text(
        json.dumps(
            {
                "observation_id": "obs-1",
                "source_listing_id": "listing-1",
                "reviewed_verdict": "SOURCE_SUPPORTED",
                "reason_code": "ignored-projection-field",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(adapter, "sha", lambda _path: "a" * 64)
    result = adapter._read_review_projection(
        evidence,
        "a" * 64,
        1,
        {"SOURCE_SUPPORTED": 1},
        verdict_field="reviewed_verdict",
    )
    assert result == {
        "obs-1": {"verdict": "SOURCE_SUPPORTED", "source_listing_id": "listing-1"}
    }


def test_manual26_projection_rejects_missing_or_unexpected_verdict_schema(
    monkeypatch, tmp_path
) -> None:
    evidence = tmp_path / "manual26.jsonl"
    evidence.write_text(
        json.dumps(
            {
                "observation_id": "obs-1",
                "source_listing_id": "listing-1",
                "verdict": "SOURCE_SUPPORTED",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(adapter, "sha", lambda _path: "a" * 64)
    with pytest.raises(
        ValueError, match="source_evidence_identity_or_verdict_invalid:1"
    ):
        adapter._read_review_projection(
            evidence,
            "a" * 64,
            1,
            {"SOURCE_SUPPORTED": 1},
            verdict_field="reviewed_verdict",
        )


def _row(
    obs: str,
    *,
    flags: list[str] | None = None,
    confirmation: bool = False,
    history: list[dict] | None = None,
) -> dict:
    return {
        "observation_id": obs,
        "source_listing_id": f"listing-{obs}",
        "flag_count": len(flags or []),
        "flag_ids": flags or [],
        "source_confirmation_needed": confirmation,
        "applied_correction_history": history or [],
        "verdict": None,
    }


def test_adapt_ledger_distinguishes_no_warning_supported_and_unresolved():
    proof = {
        "exact113": {
            "supported": {
                "verdict": "SOURCE_SUPPORTED",
                "source_listing_id": "listing-supported",
            }
        },
    }
    rows, queue, counts = adapter.adapt_ledger(
        [
            _row("clean"),
            _row("supported", flags=["PRICE_SOURCE_SCOPE_REVIEW"], confirmation=True),
            _row(
                "unresolved", flags=["PRICE_NUMERIC_OR_UNIT_INVALID"], confirmation=True
            ),
        ],
        proof,
    )

    assert [row["verdict"] for row in rows] == [
        "NO_ACTIONABLE_WARNING",
        "SOURCE_SUPPORTED",
        "UNRESOLVED",
    ]
    assert rows[0]["screening_verdict"] is None
    assert [row["observation_id"] for row in queue] == ["unresolved"]
    assert counts == {
        "NO_ACTIONABLE_WARNING": 1,
        "SOURCE_SUPPORTED": 1,
        "UNRESOLVED": 1,
    }


def test_target_correction_reuse_requires_applied_history_and_matching_listing():
    proof = {
        "exact113": {
            "corrected": {
                "verdict": "CONFIRMED_TARGET_ERROR",
                "source_listing_id": "listing-corrected",
                "source_snapshot_path": "snapshot.html",
                "source_snapshot_sha256": "a" * 64,
                "old_target_vnd": 200,
                "new_target_vnd": 285,
                "old_area_m2": 52,
                "new_area_m2": 52,
            }
        }
    }
    row = _row(
        "corrected",
        history=[
            {
                "status": "APPLIED",
                "verdict": "CONFIRMED_TARGET_ERROR",
                "source_listing_id": "listing-corrected",
                "source_snapshot_path": "snapshot.html",
                "source_snapshot_sha256": "a" * 64,
            }
        ],
    )
    row.update(
        {
            "source_asking_price_vnd": 200,
            "current_asking_price_vnd": 285,
            "source_area_m2": 52,
            "current_area_m2": 52,
        }
    )
    ledger, queue, counts = adapter.adapt_ledger([row], proof)
    assert ledger[0]["verdict"] == "SOURCE_CORRECTED"
    assert not queue
    assert counts == {"SOURCE_CORRECTED": 1}

    mismatched = _row("corrected", history=row["applied_correction_history"])
    mismatched["source_listing_id"] = "other-listing"
    ledger, queue, _ = adapter.adapt_ledger([mismatched], proof)
    assert ledger[0]["verdict"] == "UNRESOLVED"
    assert queue[0]["verdict_basis"] == "REUSED_SOURCE_EVIDENCE_LISTING_ID_MISMATCH"

    proposed = _row(
        "corrected",
        history=[
            {
                **row["applied_correction_history"][0],
                "status": "PROPOSED_NOT_APPLIED",
            }
        ],
    )
    ledger, queue, _ = adapter.adapt_ledger([proposed], proof)
    assert ledger[0]["verdict"] == "UNRESOLVED"
    assert queue[0]["verdict_basis"] == (
        "PINNED_SOURCE_ERROR_WITHOUT_APPLIED_CORRECTION_PROOF"
    )

    wrong_new_target = _row("corrected", history=row["applied_correction_history"])
    wrong_new_target.update(
        {
            "source_asking_price_vnd": 200,
            "current_asking_price_vnd": 284,
            "source_area_m2": 52,
            "current_area_m2": 52,
        }
    )
    ledger, queue, _ = adapter.adapt_ledger([wrong_new_target], proof)
    assert ledger[0]["verdict"] == "UNRESOLVED"
    assert queue[0]["verdict_basis"] == (
        "PINNED_SOURCE_ERROR_WITHOUT_APPLIED_CORRECTION_PROOF"
    )


def test_reused_proof_conflict_fails_closed_and_old_action_is_not_a_proof():
    proofs = {
        "exact113": {"same": {"verdict": "SOURCE_SUPPORTED"}},
        "manual26": {"same": {"verdict": "OUT_OF_SCOPE"}},
    }
    try:
        adapter._merge_proofs(proofs)
    except ValueError as exc:
        assert "conflicting_reused_source_verdicts" in str(exc)
    else:
        raise AssertionError("conflicting pinned evidence must fail closed")

    # Legacy actions are never ingested as evidence: only the named reviewed
    # proof collections can supply a source verdict.
    row = _row("legacy", flags=["PRICE_SOURCE_SCOPE_REVIEW"], confirmation=True)
    ledger, queue, _ = adapter.adapt_ledger([row], {"exact113": {}})
    assert ledger[0]["verdict"] == "UNRESOLVED"
    assert queue == ledger


def test_review_projection_reads_only_allowed_projection_and_checks_hash(
    tmp_path: Path,
):
    path = tmp_path / "proof.jsonl"
    rows = [
        {
            "observation_id": "a",
            "source_listing_id": "l-a",
            "verdict": "SOURCE_SUPPORTED",
            "source_quote": "not projected",
        },
        {
            "observation_id": "b",
            "source_listing_id": "l-b",
            "verdict": "UNRESOLVED",
            "target_value": 1,
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    projection = adapter._read_review_projection(
        path,
        digest,
        2,
        {"SOURCE_SUPPORTED": 1, "UNRESOLVED": 1},
    )
    assert projection == {
        "a": {"verdict": "SOURCE_SUPPORTED", "source_listing_id": "l-a"},
        "b": {"verdict": "UNRESOLVED", "source_listing_id": "l-b"},
    }
    try:
        adapter._read_review_projection(
            path, "0" * 64, 2, {"SOURCE_SUPPORTED": 1, "UNRESOLVED": 1}
        )
    except ValueError as exc:
        assert "source_evidence_pin_mismatch" in str(exc)
    else:
        raise AssertionError("wrong source evidence hash must fail closed")


def test_validation_baseline_review_requires_identity_and_target_free_checks():
    review = {
        "schema_version": adapter.BASELINE_OUTPUT_REVIEW_PIN["schema_version"],
        "status": adapter.BASELINE_OUTPUT_REVIEW_PIN["status"],
        "outputs": {
            "packet": {"sha256": adapter.BASELINE_PACKET_SHA256, "rows": 949},
            "reader_receipt": {"sha256": adapter.BASELINE_READER_RECEIPT_SHA256},
        },
        "identity_and_partition_checks": {
            "packet_record_count": 949,
            "duplicate_observation_ids": 0,
            "unexpected_or_nonvalidation_ids": 0,
        },
        "field_and_protection_checks": {
            "reader_receipt_test_targets_decoded": 0,
            "reader_receipt_test_baseline_rows": 0,
            "protected_or_outside_scope_decode_count": 0,
        },
        "review_limits": {
            "target_values_read_or_inspected": False,
            "target_values_displayed_or_summarized": False,
        },
    }
    adapter.validate_baseline_output_review(
        review,
        packet_sha256=adapter.BASELINE_PACKET_SHA256,
        reader_receipt_sha256=adapter.BASELINE_READER_RECEIPT_SHA256,
    )
    review["identity_and_partition_checks"]["duplicate_observation_ids"] = 1
    try:
        adapter.validate_baseline_output_review(
            review,
            packet_sha256=adapter.BASELINE_PACKET_SHA256,
            reader_receipt_sha256=adapter.BASELINE_READER_RECEIPT_SHA256,
        )
    except ValueError as exc:
        assert "validation_baseline_output_review_not_pass" in str(exc)
    else:
        raise AssertionError("baseline identity failure must fail closed")


def test_evaluator_call_binds_rule_freeze_without_forwarding_duplicate_kwarg(
    monkeypatch, tmp_path: Path
):
    received = {}

    def fake_run(**kwargs):
        received.update(kwargs)
        return {"status": "synthetic"}

    monkeypatch.setattr(adapter.frozen_evaluator, "run", fake_run)
    freeze = tmp_path / "freeze.json"
    output = tmp_path / "out"
    result = adapter._call_frozen_evaluator(
        {"rule_freeze": freeze, "target_packet": tmp_path / "target.jsonl"},
        rule_freeze=freeze,
        out_dir=output,
    )
    assert result == {"status": "synthetic"}
    assert received == {
        "rule_freeze": adapter.ROOT / adapter.BASE_PREDICATE_RULESET,
        "target_packet": tmp_path / "target.jsonl",
        "out_dir": output,
    }


def test_evaluator_call_fails_closed_if_base_manifest_hash_changes(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(adapter, "sha", lambda _path: "0" * 64)
    with pytest.raises(ValueError, match="base_predicate_ruleset_pin_mismatch"):
        adapter._call_frozen_evaluator(
            {"rule_freeze": tmp_path / "composite.json"},
            rule_freeze=tmp_path / "composite.json",
            out_dir=tmp_path / "out",
        )
    assert len(adapter.cli_input_names()) == len(set(adapter.cli_input_names()))


def test_adapter_failure_path_is_non_destructive_and_append_only():
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert "shutil.rmtree" not in source
    assert "Failed attempts remain append-only" in source


def test_correction_proposal_projection_skips_source_quotes(
    tmp_path: Path, monkeypatch
):
    path = tmp_path / "corrections.jsonl"
    rows = []
    for index in range(4):
        rows.append(
            {
                "observation_id": f"obs-{index}",
                "source_listing_id": f"listing-{index}",
                "source_snapshot_path": f"snapshot-{index}.html",
                "source_snapshot_sha256": "a" * 64,
                "old_pair": {"asking_price_vnd": 200, "area_m2": 52},
                "proposed_new_pair": {"asking_price_vnd": 285, "area_m2": 52},
                "verdict": "CONFIRMED_TARGET_ERROR",
                "applied": False,
                "source_evidence": {"quote": "must not be projected"},
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(adapter, "EXACT113_CORRECTIONS_SHA256", digest)
    projected = adapter._read_correction_proposals(path)
    assert len(projected) == 4
    assert projected["obs-0"] == {
        "source_listing_id": "listing-0",
        "source_snapshot_path": "snapshot-0.html",
        "source_snapshot_sha256": "a" * 64,
        "old_target_vnd": 200,
        "new_target_vnd": 285,
        "old_area_m2": 52,
        "new_area_m2": 52,
    }
