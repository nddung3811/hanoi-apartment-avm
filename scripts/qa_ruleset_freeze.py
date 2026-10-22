"""Shared fail-closed validation for the immutable AVM QA ruleset freeze."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RULES_SCHEMA = "avm.full-population-qa.ruleset-freeze.v1"
SOURCE_SHA256 = "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"
CONTRACT_SHA256 = "88faca9dee6af36d5e0e9b1f0be7e3a25c4103096a5ac07dd70d1c9af89ffd8c"
BASELINE_SHA256 = "ae15338180021bb444371a67ceafed958e5836553927db2396f247bfb9eebbbd"
CONTRACT = ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"

CODE_PINS = {
    "ruleset_freeze_validator": "scripts/qa_ruleset_freeze.py",
    "stage1_rule_consumer": "scripts/full_population_integrity_qa.py",
    "stage1_rule_registry": "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/integrity_audit_stage1_full_population_attempt_002/rule_registry.json",
    "scope_target_evidence_producer": "scripts/run_avm_full_population_scope10216_target_evidence_v1.py",
    "scope_source_evaluator": "scripts/evaluate_avm_scope10216_source_qa_v1.py",
    "current_target_reader_base": "scripts/run_avm_full_population_target_evidence_v2.py",
    "heldout_target_reader_base": "scripts/run_avm_full_population_heldout_target_evidence_v1.py",
    "identity_loader": "scripts/data_v2_safe_loader.py",
    "source_adjudicator": "scripts/adjudicate_flagged_source_records_v1.py",
    "source_parser": "src/avm/parsing/batdongsan.py",
    "validation_baseline_reader": "scripts/extract_sealed_validation_baseline_v1.py",
}
REVIEW_PINS = {
    "stage1_rule_screen": ("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/integrity_audit_stage1_full_population_attempt_002/reviewer_stage1_attempt002_review_luna.json", "PASS_STAGE1_SCREENING_QUEUE"),
    "covariate_packet": ("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/covariate_scope_review_receipt_v2.json", "PASS"),
    "validation_baseline_reader": ("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/reviewer_sealed_validation_baseline_reader_v1.json", "PASS_CODE_REVIEW_ONLY"),
    # The adjudicator's code review approves its bounded mechanics as a
    # screening signal only. Exact scope-26 dispositions come from the
    # independently reviewed, hash-pinned evidence ledger below.
    "source_adjudicator": ("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/reviewer_adjudicator_FE54_screening_v1.json", "PASS_CODE_REVIEW_SCREENING_ONLY"),
    "scope26_manual_evidence": ("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/reviewer_source_scope_26_evidence_summary_v1.json", "PASS_TARGETED_SOURCE_EVIDENCE_REVIEW"),
    "scope_target_evidence_producer": ("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/qa_ruleset_freeze_attempt_002/reviewer_scope10216_target_producer_v2.json", "PASS_CODE_REVIEW_ONLY"),
    "scope_source_evaluator": ("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/qa_ruleset_freeze_attempt_002/reviewer_scope10216_source_evaluator_v2.json", "PASS_CODE_REVIEW_ONLY"),
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def ruleset_digest(manifest: dict[str, Any]) -> str:
    payload = {k: v for k, v in manifest.items() if k != "ruleset_sha256"}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_freeze(manifest_path: Path) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    if (manifest.get("schema_version") != RULES_SCHEMA or manifest.get("status") != "PASS"
            or manifest.get("phase") != "FROZEN_BEFORE_SCOPE10216_TARGET_DECODE"):
        raise ValueError("ruleset_freeze_status_or_phase_invalid")
    if manifest.get("source_sha256") != SOURCE_SHA256 or manifest.get("partition_contract_sha256") != CONTRACT_SHA256 or sha(CONTRACT) != CONTRACT_SHA256:
        raise ValueError("ruleset_freeze_source_or_contract_mismatch")
    if manifest.get("baseline_validation_source_sha256") != BASELINE_SHA256:
        raise ValueError("ruleset_freeze_validation_baseline_source_mismatch")
    pins = manifest.get("code_pins")
    if not isinstance(pins, dict) or set(pins) != set(CODE_PINS):
        raise ValueError("ruleset_freeze_code_pin_set_mismatch")
    for key, rel in CODE_PINS.items():
        pin = pins.get(key)
        path = ROOT / rel
        if not isinstance(pin, dict) or pin.get("path") != rel or pin.get("sha256") != sha(path):
            raise ValueError(f"ruleset_freeze_code_pin_mismatch:{key}")
    reviews = manifest.get("review_receipt_pins")
    if not isinstance(reviews, dict) or set(reviews) != set(REVIEW_PINS):
        raise ValueError("ruleset_freeze_review_pin_set_mismatch")
    for name, (rel, expected_status) in REVIEW_PINS.items():
        pin = reviews.get(name)
        path = ROOT / rel
        if not isinstance(pin, dict) or pin.get("path") != rel or pin.get("sha256") != sha(path):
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
            field = "producer_sha256" if "producer_sha256" in receipt else "producer_sha256"
            if receipt.get(field, "").lower() != pins[code_key]["sha256"]:
                raise ValueError(f"ruleset_review_does_not_pin_producer:{name}")
    if manifest.get("ruleset_sha256") != ruleset_digest(manifest):
        raise ValueError("ruleset_manifest_digest_mismatch")
    if manifest.get("final_scope_counts") != {"current": 8025, "validation": 949, "test": 1242, "total": 10216, "protected_alias_only": 5}:
        raise ValueError("ruleset_final_scope_count_mismatch")
    if manifest.get("runtime_pins", {}).get("python") != __import__("sys").version.split()[0]:
        raise ValueError("ruleset_runtime_python_version_mismatch")
    runtime_review = manifest.get("runtime_review_pin")
    if not isinstance(runtime_review, dict):
        raise ValueError("ruleset_missing_final_runtime_review_pin")
    runtime_review_path = ROOT / runtime_review.get("path", "")
    if not runtime_review_path.is_file() or sha(runtime_review_path) != runtime_review.get("sha256"):
        raise ValueError("ruleset_runtime_review_hash_mismatch")
    runtime_receipt = load_json(runtime_review_path)
    proof = manifest.get("scope26_runtime_proof", {})
    manual_review = load_json(ROOT / REVIEW_PINS["scope26_manual_evidence"][0])
    manual_ledger = ROOT / proof.get("ledger_path", "")
    if (runtime_receipt.get("status") != "PASS_TARGETED_SOURCE_EVIDENCE_REVIEW"
            or runtime_receipt.get("results_sha256") != proof.get("ledger_sha256")
            or not manual_ledger.is_file() or sha(manual_ledger) != proof.get("ledger_sha256")
            or runtime_receipt.get("adjudicator_code_reviewed_sha256", "").lower() != pins["source_adjudicator"]["sha256"].lower()
            or manual_review != runtime_receipt
            or runtime_receipt.get("candidate_count") != 26
            or runtime_receipt.get("reviewed_verdict_counts") != {"OUT_OF_SCOPE": 14, "SOURCE_SUPPORTED": 10, "UNRESOLVED": 2}
            or runtime_receipt.get("source_sha256") != SOURCE_SHA256
            or runtime_receipt.get("partition_contract_sha256") != CONTRACT_SHA256):
        raise ValueError("ruleset_scope26_manual_evidence_does_not_bind_exact_adjudicator_and_ledger")
    return manifest
