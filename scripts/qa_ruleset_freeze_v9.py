"""Shared fail-closed validation for the immutable AVM QA ruleset freeze."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RULES_SCHEMA = "avm.full-population-qa.ruleset-freeze.v9"
SOURCE_SHA256 = "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"
CONTRACT_SHA256 = "88faca9dee6af36d5e0e9b1f0be7e3a25c4103096a5ac07dd70d1c9af89ffd8c"
BASELINE_SHA256 = "ae15338180021bb444371a67ceafed958e5836553927db2396f247bfb9eebbbd"
CONTRACT = ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"
BASE_RULESET_PATH = (
    "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
    "qa_ruleset_freeze_attempt_002/qa_ruleset_manifest_v1.json"
)
BASE_RULESET_FILE_SHA256 = (
    "44ffd0633ae0d2b05dcdaa5b91b194f25868be5ed048036a46e8c6b456743299"
)

CODE_PINS = {
    "ruleset_freeze_validator": "scripts/qa_ruleset_freeze_v9.py",
    "stage1_rule_consumer": "scripts/full_population_integrity_qa.py",
    "stage1_rule_registry": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
        "integrity_audit_stage1_full_population_attempt_002/rule_registry.json"
    ),
    "scope_target_evidence_producer": (
        "scripts/run_avm_full_population_scope10216_target_evidence_v1.py"
    ),
    "scope_source_evaluator": "scripts/evaluate_avm_scope10216_source_qa_v1.py",
    "current_target_reader_base": (
        "scripts/run_avm_full_population_target_evidence_v2.py"
    ),
    "heldout_target_reader_base": (
        "scripts/run_avm_full_population_heldout_target_evidence_v1.py"
    ),
    "identity_loader": "scripts/data_v2_safe_loader.py",
    "source_adjudicator": "scripts/adjudicate_flagged_source_records_v1.py",
    "source_parser": "src/avm/parsing/batdongsan.py",
    "validation_baseline_reader": "scripts/extract_sealed_validation_baseline_v1.py",
    "scope10216_stage1_adapter": (
        "scripts/evaluate_avm_scope10216_stage1_adapter_v10.py"
    ),
}
REVIEW_PINS = {
    "stage1_rule_screen": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/integrity_audit_stage1_full_population_attempt_002/reviewer_stage1_attempt002_review_luna.json",
        "PASS_STAGE1_SCREENING_QUEUE",
    ),
    "covariate_packet": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/covariate_scope_review_receipt_v2.json",
        "PASS",
    ),
    "validation_baseline_reader": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/reviewer_sealed_validation_baseline_reader_v1.json",
        "PASS_CODE_REVIEW_ONLY",
    ),
    # The adjudicator's code review approves its bounded mechanics as a
    # screening signal only. Exact scope-26 dispositions come from the
    # independently reviewed, hash-pinned evidence ledger below.
    "source_adjudicator": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/reviewer_adjudicator_FE54_screening_v1.json",
        "PASS_CODE_REVIEW_SCREENING_ONLY",
    ),
    "scope26_manual_evidence": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/reviewer_source_scope_26_evidence_summary_v1.json",
        "PASS_TARGETED_SOURCE_EVIDENCE_REVIEW",
    ),
    "scope_target_evidence_producer": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/qa_ruleset_freeze_attempt_002/reviewer_scope10216_target_producer_v2.json",
        "PASS_CODE_REVIEW_ONLY",
    ),
    "scope_source_evaluator": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/qa_ruleset_freeze_attempt_002/reviewer_scope10216_source_evaluator_v2.json",
        "PASS_CODE_REVIEW_ONLY",
    ),
    "validation_baseline_output_review": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/sealed_validation_baseline_attempt_001/validation_baseline_run_v3/independent_output_integrity_review_luna_v1.json",
        "PASS_OUTPUT_INTEGRITY_IDENTITY_REVIEW_TARGET_FREE",
    ),
    "scope10216_stage1_adapter_review": (
        "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/stage1_adapter_review_luna_v10.json",
        "PASS_CODE_AND_SYNTHETIC_TEST_REVIEW_TARGET_FREE",
    ),
}
BASELINE_PACKET_SHA256 = (
    "8ae2289024afa46d4d21fbbc1ebdc2f0748f803b203a14b40a53e34ce6b4931f"
)
BASELINE_READER_RECEIPT_SHA256 = (
    "2f7cb9bbaf462249af64e003b73acfbf531ddea8f3b782bbc263e5cc5b370d96"
)
BASELINE_WRAPPER_RECEIPT_SHA256 = (
    "90d5b648cc875524b64b4a6c468d2adc1ce704ea3c0b179aa4ecac066048f648"
)
BASELINE_OUTPUT_REVIEW_SHA256 = (
    "a2b1af0de993c2eaf781b1980cdb5cc77bf0f357f1cadd5161490312ef0faa11"
)
EXACT113_BASE = (
    "reports/avm/round2_extension/run_20261012/"
    "new_clean_extracted_unit_complete_review_attempt_001/"
)
MANUAL26_BASE = (
    "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
    )


def ruleset_digest(manifest: dict[str, Any]) -> str:
    payload = {k: v for k, v in manifest.items() if k != "ruleset_sha256"}
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_adapter_review_binding(
    receipt: dict[str, Any], adapter_pin: dict[str, Any]
) -> None:
    """Fail closed unless the target-free adapter review pins this exact code."""
    if (
        receipt.get("status") != "PASS_CODE_AND_SYNTHETIC_TEST_REVIEW_TARGET_FREE"
        or receipt.get("adapter_path") != adapter_pin.get("path")
        or receipt.get("adapter_sha256", "").lower()
        != str(adapter_pin.get("sha256", "")).lower()
        or receipt.get("target_values_read") != "false"
        or receipt.get("production_inputs_read") != "false"
        or receipt.get("production_adapter_run") != "false"
        or receipt.get("data_materialized") != "false"
    ):
        raise ValueError("ruleset_stage1_adapter_review_binding_mismatch")


def validate_producer_review_binding(
    receipt: dict[str, Any], producer_pin: dict[str, Any]
) -> None:
    """Validate the producer hash field used by producer-code receipts."""
    if receipt.get("producer_sha256", "").lower() != str(
        producer_pin.get("sha256", "")
    ).lower():
        raise ValueError("ruleset_review_does_not_pin_producer")


def validate_freeze(manifest_path: Path) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    if (
        manifest.get("schema_version") != RULES_SCHEMA
        or manifest.get("status") != "PASS"
        or manifest.get("phase") != "FROZEN_BEFORE_SCOPE10216_TARGET_DECODE"
    ):
        raise ValueError("ruleset_freeze_status_or_phase_invalid")
    if (
        manifest.get("source_sha256") != SOURCE_SHA256
        or manifest.get("partition_contract_sha256") != CONTRACT_SHA256
        or sha(CONTRACT) != CONTRACT_SHA256
    ):
        raise ValueError("ruleset_freeze_source_or_contract_mismatch")
    if manifest.get("baseline_validation_source_sha256") != BASELINE_SHA256:
        raise ValueError("ruleset_freeze_validation_baseline_source_mismatch")
    base_pin = manifest.get("base_predicate_ruleset_pin", {})
    base_path = ROOT / BASE_RULESET_PATH
    if (
        base_pin.get("path") != BASE_RULESET_PATH
        or base_pin.get("sha256") != BASE_RULESET_FILE_SHA256
        or sha(base_path) != BASE_RULESET_FILE_SHA256
    ):
        raise ValueError("ruleset_base_predicate_manifest_pin_mismatch")
    pins = manifest.get("code_pins")
    if not isinstance(pins, dict) or set(pins) != set(CODE_PINS):
        raise ValueError("ruleset_freeze_code_pin_set_mismatch")
    for key, rel in CODE_PINS.items():
        pin = pins.get(key)
        path = ROOT / rel
        if (
            not isinstance(pin, dict)
            or pin.get("path") != rel
            or pin.get("sha256") != sha(path)
        ):
            raise ValueError(f"ruleset_freeze_code_pin_mismatch:{key}")
    reviews = manifest.get("review_receipt_pins")
    if not isinstance(reviews, dict) or set(reviews) != set(REVIEW_PINS):
        raise ValueError("ruleset_freeze_review_pin_set_mismatch")
    for name, (rel, expected_status) in REVIEW_PINS.items():
        pin = reviews.get(name)
        path = ROOT / rel
        if (
            not isinstance(pin, dict)
            or pin.get("path") != rel
            or pin.get("sha256") != sha(path)
        ):
            raise ValueError(f"ruleset_freeze_review_receipt_pin_mismatch:{name}")
        receipt = load_json(path)
        if receipt.get("status") != expected_status:
            raise ValueError(f"ruleset_freeze_review_receipt_status_not_pass:{name}")
        code_key = {
            "validation_baseline_reader": "validation_baseline_reader",
            "source_adjudicator": "source_adjudicator",
            "scope_target_evidence_producer": "scope_target_evidence_producer",
            "scope_source_evaluator": "scope_source_evaluator",
        }.get(name)
        if code_key:
            try:
                validate_producer_review_binding(receipt, pins[code_key])
            except ValueError as exc:
                raise ValueError(
                    f"ruleset_review_does_not_pin_producer:{name}"
                ) from exc
        if name == "scope10216_stage1_adapter_review":
            validate_adapter_review_binding(
                receipt, pins["scope10216_stage1_adapter"]
            )
        if name == "validation_baseline_output_review":
            outputs = receipt.get("outputs", {})
            packet = outputs.get("packet", {})
            reader = outputs.get("reader_receipt", {})
            checks = receipt.get("identity_and_partition_checks", {})
            protection = receipt.get("field_and_protection_checks", {})
            limits = receipt.get("review_limits", {})
            if (
                sha(path) != BASELINE_OUTPUT_REVIEW_SHA256
                or packet.get("sha256") != BASELINE_PACKET_SHA256
                or packet.get("rows") != 949
                or reader.get("sha256") != BASELINE_READER_RECEIPT_SHA256
                or checks.get("packet_record_count") != 949
                or checks.get("duplicate_observation_ids") != 0
                or checks.get("unexpected_or_nonvalidation_ids") != 0
                or protection.get("reader_receipt_test_targets_decoded") != 0
                or protection.get("reader_receipt_test_baseline_rows") != 0
                or protection.get("protected_or_outside_scope_decode_count") != 0
                or limits.get("target_values_read_or_inspected") is not False
                or limits.get("target_values_displayed_or_summarized") is not False
            ):
                raise ValueError("ruleset_baseline_output_review_chain_mismatch")
    if manifest.get("ruleset_sha256") != ruleset_digest(manifest):
        raise ValueError("ruleset_manifest_digest_mismatch")
    if (
        manifest.get("validation_baseline_input_pins", {})
        .get("packet", {})
        .get("sha256")
        != BASELINE_PACKET_SHA256
        or manifest.get("validation_baseline_input_pins", {})
        .get("wrapper_receipt", {})
        .get("sha256")
        != BASELINE_WRAPPER_RECEIPT_SHA256
        or manifest.get("validation_baseline_input_pins", {})
        .get("reader_receipt", {})
        .get("sha256")
        != BASELINE_READER_RECEIPT_SHA256
        or manifest.get("validation_baseline_output_review_pin", {}).get("sha256")
        != BASELINE_OUTPUT_REVIEW_SHA256
    ):
        raise ValueError("ruleset_baseline_input_pin_mismatch")
    reuse = manifest.get("source_evidence_reuse_pins", {})
    exact = reuse.get("exact113", {})
    manual = reuse.get("manual26", {})
    if (
        exact.get("ledger_path") != EXACT113_BASE + "effective113_row_ledger_v4.jsonl"
        or exact.get("ledger_sha256")
        != "3528d990437c79711c3d9ccf90cbc63e0ed1ea324c087188b0d427abc1af8708"
        or exact.get("review_receipt_path")
        != EXACT113_BASE + "effective113_checkpoint_v6.json"
        or exact.get("review_receipt_sha256")
        != "e10b916b8abbebe3c80ba89a430863720cdf1f43838fc24d918edea3ced5c8bd"
        or exact.get("correction_proposals_path")
        != EXACT113_BASE + "effective113_proposed_corrections_v4.jsonl"
        or exact.get("correction_proposals_sha256")
        != "267d1bd11e7769852e366d595b6f2bdc04a3245b31e99c587c31c53a3374653d"
        or manual.get("ledger_path")
        != MANUAL26_BASE + "reviewer_source_scope_26_evidence_ledger_v1.jsonl"
        or manual.get("ledger_sha256")
        != "7d7b2a034edc25a1b30b13861a5e559c9e02035c2f90a24a14203436be0b1d5c"
        or manual.get("review_receipt_path")
        != MANUAL26_BASE + "reviewer_source_scope_26_evidence_summary_v1.json"
        or manual.get("review_receipt_sha256")
        != "b2a027c1cd3a0e5f40ce78c79c91942de5284f0dfdd834c961d7cf3f16840c65"
    ):
        raise ValueError("ruleset_source_evidence_reuse_pin_mismatch")
    if manifest.get("final_scope_counts") != {
        "current": 8025,
        "validation": 949,
        "test": 1242,
        "total": 10216,
        "protected_alias_only": 5,
    }:
        raise ValueError("ruleset_final_scope_count_mismatch")
    if (
        manifest.get("runtime_pins", {}).get("python")
        != __import__("sys").version.split()[0]
    ):
        raise ValueError("ruleset_runtime_python_version_mismatch")
    runtime_review = manifest.get("runtime_review_pin")
    if not isinstance(runtime_review, dict):
        raise ValueError("ruleset_missing_final_runtime_review_pin")
    runtime_review_path = ROOT / runtime_review.get("path", "")
    if not runtime_review_path.is_file() or sha(
        runtime_review_path
    ) != runtime_review.get("sha256"):
        raise ValueError("ruleset_runtime_review_hash_mismatch")
    runtime_receipt = load_json(runtime_review_path)
    proof = manifest.get("scope26_runtime_proof", {})
    manual_review = load_json(ROOT / REVIEW_PINS["scope26_manual_evidence"][0])
    manual_ledger = ROOT / proof.get("ledger_path", "")
    if (
        runtime_receipt.get("status") != "PASS_TARGETED_SOURCE_EVIDENCE_REVIEW"
        or runtime_receipt.get("results_sha256") != proof.get("ledger_sha256")
        or not manual_ledger.is_file()
        or sha(manual_ledger) != proof.get("ledger_sha256")
        or runtime_receipt.get("adjudicator_code_reviewed_sha256", "").lower()
        != pins["source_adjudicator"]["sha256"].lower()
        or manual_review != runtime_receipt
        or runtime_receipt.get("candidate_count") != 26
        or runtime_receipt.get("reviewed_verdict_counts")
        != {"OUT_OF_SCOPE": 14, "SOURCE_SUPPORTED": 10, "UNRESOLVED": 2}
        or runtime_receipt.get("source_sha256") != SOURCE_SHA256
        or runtime_receipt.get("partition_contract_sha256") != CONTRACT_SHA256
    ):
        raise ValueError(
            "ruleset_scope26_manual_evidence_does_not_bind_exact_adjudicator_and_ledger"
        )
    return manifest
