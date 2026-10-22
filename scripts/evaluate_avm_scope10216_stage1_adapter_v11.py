"""Append-only Stage1 adapter for the frozen 10,216-row AVM QA scope.

The frozen v1 scope evaluator remains the sole implementation of the screening
predicates. This adapter binds its output to the new target-evidence packet and
the independently reviewed validation baseline, adds a small set of explicit,
hash-pinned source-proof reuses, and writes the requested row disposition
vocabulary. It never merges prior action tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_avm_scope10216_source_qa_v1 as frozen_evaluator  # noqa: E402
import qa_ruleset_freeze_v10 as freeze_validator  # noqa: E402
from data_v2_safe_loader import (  # noqa: E402
    _decoded_string,
    _skip_value,
    _space,
)

SCHEMA = "avm.full-population-qa.scope10216-stage1-adapter.v3"
SOURCE_SHA256 = freeze_validator.SOURCE_SHA256
CONTRACT_SHA256 = freeze_validator.CONTRACT_SHA256
BASELINE_PACKET_SHA256 = (
    "8ae2289024afa46d4d21fbbc1ebdc2f0748f803b203a14b40a53e34ce6b4931f"
)
BASELINE_READER_RECEIPT_SHA256 = (
    "2f7cb9bbaf462249af64e003b73acfbf531ddea8f3b782bbc263e5cc5b370d96"
)
BASELINE_WRAPPER_RECEIPT = (
    "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
    "sealed_validation_baseline_attempt_001/validation_baseline_run_v3/"
    "validation_baseline_wrapper_receipt_v4.json"
)
BASELINE_WRAPPER_RECEIPT_SHA256 = (
    "90d5b648cc875524b64b4a6c468d2adc1ce704ea3c0b179aa4ecac066048f648"
)
BASELINE_PACKET_PATH = (
    "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
    "sealed_validation_baseline_attempt_001/validation_baseline_run_v3/"
    "validation_baseline_packet.jsonl"
)
BASELINE_READER_RECEIPT_PATH = (
    "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
    "sealed_validation_baseline_attempt_001/validation_baseline_run_v3/"
    "validation_baseline_receipt.json"
)
BASELINE_WRAPPER_SCHEMA = "avm.full-population-qa.validation-baseline-wrapper-gate.v1"
BASELINE_WRAPPER_STATUS = "PASS_VALIDATION_BASELINE_WRAPPER"
BASELINE_QA_RULESET_SHA256 = (
    "e64c30f5a54c8d734735a647b9464f8a515723a70f7ead837bcd8e2a4ceda662"
)
BASELINE_WRAPPER_CODE_SHA256 = (
    "90f481cb8ed4a08c1a33d91b0b550800d9ed421ead37e58a914cc660f76fffbd"
)
BASELINE_WRAPPER_GATE_SHA256 = (
    "43c8dbf41028236b9c64b9aa5e11c609d1100be41c80014035a9925e192aa21a"
)
BASELINE_PENDING_GATE_SHA256 = (
    "824862c3f820d421e11d1f83deff9d920cab121b12fe3692d9633db36e803906"
)
BASELINE_LEGACY_READER_GATE_SHA256 = (
    "cb59e413acaee75cb0f031e86ac3256c8e759fb066dc84612cfc61c0c7220a45"
)
BASELINE_SOURCE_SHA256 = (
    "ae15338180021bb444371a67ceafed958e5836553927db2396f247bfb9eebbbd"
)
BASELINE_READER_CODE_SHA256 = (
    "1c5a6e8552cea1f293988f3bfc3a37cb5eea0e824c31d07dcf4ac17b86a93755"
)
BASELINE_IDENTITY_LOADER_SHA256 = (
    "e05cb5b0a6cf25ed35dcdb791a5d16506fef5dced2772814e3d3e97791fb5738"
)
BASELINE_COMPAT_FREEZE_SHA256 = (
    "0843f93c7690f7d945c50da32781d09998d2baaeb0b31fa46153f5402c14fd4c"
)
BASE_PREDICATE_RULESET = (
    "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
    "qa_ruleset_freeze_attempt_002/qa_ruleset_manifest_v1.json"
)
BASE_PREDICATE_RULESET_SHA256 = (
    "44ffd0633ae0d2b05dcdaa5b91b194f25868be5ed048036a46e8c6b456743299"
)
BASELINE_OUTPUT_REVIEW = (
    "reports/avm/data_qa/run_20261013/"
    "full_population_integrity_attempt_001/sealed_validation_baseline_attempt_001/"
    "validation_baseline_run_v3/independent_output_integrity_review_luna_v1.json"
)
BASELINE_OUTPUT_REVIEW_SHA256 = (
    "a2b1af0de993c2eaf781b1980cdb5cc77bf0f357f1cadd5161490312ef0faa11"
)

EXACT113_DIR = (
    "reports/avm/round2_extension/run_20261012/"
    "new_clean_extracted_unit_complete_review_attempt_001/"
)
EXACT113_LEDGER = EXACT113_DIR + "effective113_row_ledger_v4.jsonl"
EXACT113_LEDGER_SHA256 = (
    "3528d990437c79711c3d9ccf90cbc63e0ed1ea324c087188b0d427abc1af8708"
)
EXACT113_CHECKPOINT = EXACT113_DIR + "effective113_checkpoint_v6.json"
EXACT113_CHECKPOINT_SHA256 = (
    "e10b916b8abbebe3c80ba89a430863720cdf1f43838fc24d918edea3ced5c8bd"
)
EXACT113_CORRECTIONS = EXACT113_DIR + "effective113_proposed_corrections_v4.jsonl"
EXACT113_CORRECTIONS_SHA256 = (
    "267d1bd11e7769852e366d595b6f2bdc04a3245b31e99c587c31c53a3374653d"
)
MANUAL26_DIR = "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/"
MANUAL26_LEDGER = MANUAL26_DIR + "reviewer_source_scope_26_evidence_ledger_v1.jsonl"
MANUAL26_LEDGER_SHA256 = (
    "7d7b2a034edc25a1b30b13861a5e559c9e02035c2f90a24a14203436be0b1d5c"
)
MANUAL26_RECEIPT = MANUAL26_DIR + "reviewer_source_scope_26_evidence_summary_v1.json"
MANUAL26_RECEIPT_SHA256 = (
    "b2a027c1cd3a0e5f40ce78c79c91942de5284f0dfdd834c961d7cf3f16840c65"
)

REUSE_PINS = {
    "exact113": {
        "ledger_path": EXACT113_LEDGER,
        "ledger_sha256": EXACT113_LEDGER_SHA256,
        "review_receipt_path": EXACT113_CHECKPOINT,
        "review_receipt_sha256": EXACT113_CHECKPOINT_SHA256,
        "expected_source_verdict_counts": {
            "SOURCE_SUPPORTED": 99,
            "CONFIRMED_TARGET_ERROR": 4,
            "UNRESOLVED": 8,
            "OUT_OF_SCOPE": 2,
        },
        "correction_proposals_path": EXACT113_CORRECTIONS,
        "correction_proposals_sha256": EXACT113_CORRECTIONS_SHA256,
        "expected_correction_proposal_count": 4,
    },
    "manual26": {
        "ledger_path": MANUAL26_LEDGER,
        "ledger_sha256": MANUAL26_LEDGER_SHA256,
        "review_receipt_path": MANUAL26_RECEIPT,
        "review_receipt_sha256": MANUAL26_RECEIPT_SHA256,
        "expected_source_verdict_counts": {
            "SOURCE_SUPPORTED": 10,
            "UNRESOLVED": 2,
            "OUT_OF_SCOPE": 14,
        },
    },
}
BASELINE_OUTPUT_REVIEW_PIN = {
    "path": BASELINE_OUTPUT_REVIEW,
    "sha256": BASELINE_OUTPUT_REVIEW_SHA256,
    "schema_version": "avm.full-population-qa.validation-baseline-output-review.v1",
    "status": "PASS_OUTPUT_INTEGRITY_IDENTITY_REVIEW_TARGET_FREE",
    "packet_sha256": BASELINE_PACKET_SHA256,
    "reader_receipt_sha256": BASELINE_READER_RECEIPT_SHA256,
    "wrapper_receipt_path": BASELINE_WRAPPER_RECEIPT,
    "wrapper_receipt_sha256": BASELINE_WRAPPER_RECEIPT_SHA256,
}
BASELINE_INPUT_PINS = {
    "packet": {
        "sha256": BASELINE_PACKET_SHA256,
        "row_count": 949,
        "partition": "validation",
    },
    "wrapper_receipt": {
        "path": BASELINE_WRAPPER_RECEIPT,
        "sha256": BASELINE_WRAPPER_RECEIPT_SHA256,
    },
    "reader_receipt": {"sha256": BASELINE_READER_RECEIPT_SHA256},
    "independent_output_review": BASELINE_OUTPUT_REVIEW_PIN,
}

SOURCE_VERDICT_MAP = {
    "SOURCE_SUPPORTED": "SOURCE_SUPPORTED",
    "CONFIRMED_TARGET_ERROR": "SOURCE_CORRECTED",
    "OUT_OF_SCOPE": "OUT_OF_SCOPE",
    "UNRESOLVED": "UNRESOLVED",
}
REUSABLE_SEMANTIC_FLAGS = {
    "PRICE_SOURCE_SCOPE_REVIEW",
    "PRICE_TOKEN_SCALE_OR_FORMAT_REVIEW",
    "LEGACY_ADVERSE_CODE_REVIEW",
    "PRICE_PER_SQM_EXTREME_REVIEW",
    "CITY_ROBUST_PRICE_PER_SQM_REVIEW",
}
HARD_CONFLICT_FLAGS = {
    "DUPLICATE_OBSERVATION_ID",
    "PRICE_NUMERIC_OR_UNIT_INVALID",
    "AREA_NUMERIC_OR_UNIT_INVALID",
    "DUPLICATE_LISTING_UNIT_PRICE_CONFLICT",
    "PRICE_PAIR_SOURCE_DISAGREEMENT",
    "AREA_PAIR_SOURCE_DISAGREEMENT",
    "SOURCE_TARGET_FIELD_CONFLICT_REVIEW",
    "CURRENT_SOURCE_VERSION_TARGET_DIFFERS",
    "PROJECT_TOWER_BUILDING_METADATA_CONFLICT",
    "COORDINATE_CITY_PROJECT_MISMATCH",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate_json_key:{key}")
        result[key] = value
    return result


def _read_review_projection(
    path: Path,
    expected_hash: str,
    expected_count: int,
    expected_counts: dict[str, int],
    *,
    verdict_field: str = "verdict",
) -> dict[str, dict[str, str]]:
    """Read only identity, verdict, and listing ID; skip all other proof fields."""
    if sha(path) != expected_hash:
        raise ValueError(f"source_evidence_pin_mismatch:{path.as_posix()}")
    rows: dict[str, dict[str, str]] = {}
    counts: Counter[str] = Counter()
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            data = raw.rstrip(b"\r\n")
            pos = _space(data, 0)
            if pos >= len(data) or data[pos] != ord("{"):
                raise ValueError(f"source_evidence_row_not_object:{line_number}")
            pos = _space(data, pos + 1)
            values: dict[str, Any] = {}
            seen: set[str] = set()
            if data[pos] != ord("}"):
                while True:
                    key, pos = _decoded_string(data, pos)
                    if key in seen:
                        raise ValueError(
                            f"source_evidence_duplicate_key:{line_number}:{key}"
                        )
                    seen.add(key)
                    pos = _space(data, pos)
                    if data[pos] != ord(":"):
                        raise ValueError(f"source_evidence_bad_colon:{line_number}")
                    pos = _space(data, pos + 1)
                    end = _skip_value(data, pos)
                    if key in {"observation_id", "source_listing_id", verdict_field}:
                        values[key] = json.loads(
                            data[pos:end],
                            parse_constant=lambda x: (_ for _ in ()).throw(
                                ValueError(x)
                            ),
                        )
                    pos = _space(data, end)
                    if data[pos] == ord("}"):
                        break
                    if data[pos] != ord(","):
                        raise ValueError(f"source_evidence_bad_separator:{line_number}")
                    pos = _space(data, pos + 1)
            if pos + 1 != len(data):
                raise ValueError(f"source_evidence_trailing_bytes:{line_number}")
            obs = values.get("observation_id")
            verdict = values.get(verdict_field)
            listing = values.get("source_listing_id")
            if (
                not isinstance(obs, str)
                or not obs
                or not isinstance(verdict, str)
                or verdict not in SOURCE_VERDICT_MAP
            ):
                raise ValueError(
                    f"source_evidence_identity_or_verdict_invalid:{line_number}"
                )
            if listing is not None and not isinstance(listing, str):
                raise ValueError(f"source_evidence_listing_invalid:{line_number}")
            if obs in rows:
                raise ValueError(f"source_evidence_duplicate_observation:{obs}")
            proof = {"verdict": verdict}
            if listing is not None:
                proof["source_listing_id"] = listing
            rows[obs] = proof
            counts[verdict] += 1
    if len(rows) != expected_count or dict(counts) != expected_counts:
        raise ValueError("source_evidence_count_reconciliation_failed")
    return rows


def _read_correction_proposals(path: Path) -> dict[str, dict[str, Any]]:
    """Read only the four pinned source-supported target-correction proposals."""
    if sha(path) != EXACT113_CORRECTIONS_SHA256:
        raise ValueError("correction_proposal_pin_mismatch")
    result: dict[str, dict[str, Any]] = {}
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            data = raw.rstrip(b"\r\n")
            pos = _space(data, 0)
            if pos >= len(data) or data[pos] != ord("{"):
                raise ValueError(f"correction_proposal_not_object:{line_number}")
            pos = _space(data, pos + 1)
            row: dict[str, Any] = {}
            seen: set[str] = set()
            allowed = {
                "observation_id",
                "source_listing_id",
                "source_snapshot_path",
                "source_snapshot_sha256",
                "old_pair",
                "proposed_new_pair",
                "verdict",
                "applied",
            }
            while pos < len(data) and data[pos] != ord("}"):
                key, pos = _decoded_string(data, pos)
                if key in seen:
                    raise ValueError(
                        f"correction_proposal_duplicate_key:{line_number}:{key}"
                    )
                seen.add(key)
                pos = _space(data, pos)
                if pos >= len(data) or data[pos] != ord(":"):
                    raise ValueError(f"correction_proposal_bad_colon:{line_number}")
                pos = _space(data, pos + 1)
                end = _skip_value(data, pos)
                if key in allowed:
                    row[key] = json.loads(
                        data[pos:end],
                        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
                        object_pairs_hook=_unique_object,
                    )
                pos = _space(data, end)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError(f"correction_proposal_bad_separator:{line_number}")
                pos = _space(data, pos + 1)
            if pos + 1 != len(data):
                raise ValueError(f"correction_proposal_trailing_bytes:{line_number}")
            old_pair = row.get("old_pair")
            new_pair = row.get("proposed_new_pair")
            if (
                row.get("verdict") != "CONFIRMED_TARGET_ERROR"
                or row.get("applied") is not False
                or not isinstance(row.get("observation_id"), str)
                or not isinstance(row.get("source_listing_id"), str)
                or not isinstance(row.get("source_snapshot_path"), str)
                or not isinstance(row.get("source_snapshot_sha256"), str)
                or len(row["source_snapshot_sha256"]) != 64
                or not isinstance(old_pair, dict)
                or set(old_pair) != {"asking_price_vnd", "area_m2"}
                or not isinstance(new_pair, dict)
                or set(new_pair) != {"asking_price_vnd", "area_m2"}
            ):
                raise ValueError(f"correction_proposal_schema_invalid:{line_number}")
            old_price = old_pair["asking_price_vnd"]
            new_price = new_pair["asking_price_vnd"]
            old_area = old_pair["area_m2"]
            new_area = new_pair["area_m2"]
            numeric = (old_price, new_price, old_area, new_area)
            if (
                any(
                    not isinstance(value, int | float)
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or value <= 0
                    for value in numeric
                )
                or old_area != new_area
            ):
                raise ValueError(f"correction_proposal_pair_invalid:{line_number}")
            obs = row["observation_id"]
            if obs in result:
                raise ValueError(f"duplicate_correction_proposal:{obs}")
            result[obs] = {
                "source_listing_id": row["source_listing_id"],
                "source_snapshot_path": row["source_snapshot_path"],
                "source_snapshot_sha256": row["source_snapshot_sha256"],
                "old_target_vnd": old_price,
                "new_target_vnd": new_price,
                "old_area_m2": old_area,
                "new_area_m2": new_area,
            }
    if len(result) != 4:
        raise ValueError("correction_proposal_count_mismatch")
    return result


def validate_baseline_output_review(
    review: dict[str, Any], *, packet_sha256: str, reader_receipt_sha256: str
) -> None:
    """Check the independent baseline review receipt without opening the packet."""
    outputs = review.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("validation_baseline_review_outputs_missing")
    packet = outputs.get("packet")
    reader_receipt = outputs.get("reader_receipt")
    limits = review.get("review_limits")
    if (
        review.get("schema_version") != BASELINE_OUTPUT_REVIEW_PIN["schema_version"]
        or review.get("status") != BASELINE_OUTPUT_REVIEW_PIN["status"]
        or not isinstance(packet, dict)
        or packet.get("sha256") != packet_sha256
        or packet.get("rows") != 949
        or not isinstance(reader_receipt, dict)
        or reader_receipt.get("sha256") != reader_receipt_sha256
        or review.get("identity_and_partition_checks", {}).get("packet_record_count")
        != 949
        or review.get("identity_and_partition_checks", {}).get(
            "duplicate_observation_ids"
        )
        != 0
        or review.get("identity_and_partition_checks", {}).get(
            "unexpected_or_nonvalidation_ids"
        )
        != 0
        or review.get("field_and_protection_checks", {}).get(
            "reader_receipt_test_targets_decoded"
        )
        != 0
        or review.get("field_and_protection_checks", {}).get(
            "reader_receipt_test_baseline_rows"
        )
        != 0
        or review.get("field_and_protection_checks", {}).get(
            "protected_or_outside_scope_decode_count"
        )
        != 0
        or not isinstance(limits, dict)
        or limits.get("target_values_read_or_inspected") is not False
        or limits.get("target_values_displayed_or_summarized") is not False
    ):
        raise ValueError("validation_baseline_output_review_not_pass_or_mismatched")


def normalize_reviewed_baseline_wrapper_receipt(
    wrapper: dict[str, Any],
    review: dict[str, Any],
    *,
    packet_sha256: str,
    wrapper_receipt_sha256: str,
) -> dict[str, Any]:
    """Validate the reviewed wrapper schema, then adapt it for the frozen reader gate.

    The compatibility object is in-memory only. All values below are fixed by the
    immutable wrapper/reader/output-review pins; no QA predicate is changed.
    """
    outputs = review.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("validation_baseline_wrapper_review_outputs_missing")
    packet = outputs.get("packet")
    reader = outputs.get("reader_receipt")
    reviewed_wrapper = outputs.get("wrapper_receipt")
    gate = review.get("input_pin_closure")
    identity = review.get("identity_and_partition_checks")
    field_checks = review.get("field_and_protection_checks")
    limits = review.get("review_limits")
    expected_review_values = (
        review.get("schema_version") == BASELINE_OUTPUT_REVIEW_PIN["schema_version"],
        review.get("status") == BASELINE_OUTPUT_REVIEW_PIN["status"],
        isinstance(packet, dict)
        and packet.get("path") == BASELINE_PACKET_PATH
        and packet.get("sha256") == packet_sha256
        and packet.get("rows") == 949,
        isinstance(reader, dict)
        and reader.get("path") == BASELINE_READER_RECEIPT_PATH
        and reader.get("sha256") == BASELINE_READER_RECEIPT_SHA256
        and reader.get("status") == "PASS"
        and reader.get("generation_gate_sha256") == BASELINE_LEGACY_READER_GATE_SHA256,
        isinstance(reviewed_wrapper, dict)
        and reviewed_wrapper.get("path") == BASELINE_WRAPPER_RECEIPT
        and reviewed_wrapper.get("sha256") == wrapper_receipt_sha256
        and reviewed_wrapper.get("status") == BASELINE_WRAPPER_STATUS
        and reviewed_wrapper.get("wrapper_code_sha256") == BASELINE_WRAPPER_CODE_SHA256
        and reviewed_wrapper.get("wrapper_gate_sha256") == BASELINE_WRAPPER_GATE_SHA256
        and reviewed_wrapper.get("pending_reader_gate_sha256")
        == BASELINE_PENDING_GATE_SHA256
        and reviewed_wrapper.get("legacy_reader_gate_sha256")
        == BASELINE_LEGACY_READER_GATE_SHA256,
        isinstance(identity, dict)
        and identity.get("packet_record_count") == 949
        and identity.get("unique_observation_ids") == 949
        and identity.get("duplicate_observation_ids") == 0
        and identity.get("missing_expected_validation_ids") == 0
        and identity.get("unexpected_or_nonvalidation_ids") == 0
        and identity.get("all_partition_metadata_validation") is True
        and identity.get("observation_ids_sha256")
        == "c63e12a1ee89efe7bd3528c695c4006985e410a7c454fe38aca443d766264991"
        and identity.get("baseline_record_indices_count") == 949
        and identity.get("unique_baseline_record_indices") == 949
        and identity.get("baseline_record_index_set_sha256")
        == "2797af69540a2e62d399b0f355fe3c932a22d43d19ed61f42ee0418501f53608",
        isinstance(field_checks, dict)
        and field_checks.get("reader_allowed_field_paths")
        == ["asking_price_vnd", "area_m2"]
        and field_checks.get("reader_receipt_decoded_field_counts")
        == {"asking_price_vnd": 949, "area_m2": 949}
        and field_checks.get("reader_receipt_test_baseline_rows") == 0
        and field_checks.get("reader_receipt_test_targets_decoded") == 0
        and field_checks.get("reader_receipt_free_text_or_unknown_field_decode_count")
        == 0
        and field_checks.get("reader_receipt_prediction_or_performance_decode_count")
        == 0
        and field_checks.get("test_baseline_decode_authorized") is False
        and field_checks.get("protected_or_outside_scope_decode_count") == 0
        and field_checks.get("packet_property_names_within_reader_output_schema")
        is True,
        isinstance(gate, dict)
        and gate.get("qa_ruleset_sha256") == BASELINE_QA_RULESET_SHA256
        and gate.get("ruleset_manifest_sha256") == BASE_PREDICATE_RULESET_SHA256
        and gate.get("root_go_gate_sha256") == BASELINE_WRAPPER_GATE_SHA256
        and gate.get("pending_gate_sha256") == BASELINE_PENDING_GATE_SHA256
        and gate.get("baseline_source_sha256") == BASELINE_SOURCE_SHA256
        and gate.get("partition_contract_sha256") == CONTRACT_SHA256
        and gate.get("baseline_reader_code_sha256") == BASELINE_READER_CODE_SHA256
        and gate.get("identity_loader_code_sha256") == BASELINE_IDENTITY_LOADER_SHA256
        and gate.get("compatibility_freeze_sha256") == BASELINE_COMPAT_FREEZE_SHA256
        and gate.get("pin_result") == "PASS",
        isinstance(limits, dict)
        and limits.get("target_values_read_or_inspected") is False
        and limits.get("target_values_displayed_or_summarized") is False
        and limits.get("source_semantics_adjudicated") is False
        and limits.get("stage1_qa_run") is False,
    )
    if not all(expected_review_values):
        raise ValueError("validation_baseline_wrapper_review_not_pass_or_mismatched")

    if (
        wrapper.get("schema_version") != BASELINE_WRAPPER_SCHEMA
        or wrapper.get("status") != BASELINE_WRAPPER_STATUS
        or wrapper.get("qa_ruleset_sha256") != BASELINE_QA_RULESET_SHA256
        or wrapper.get("wrapper_code_sha256") != BASELINE_WRAPPER_CODE_SHA256
        or wrapper.get("wrapper_gate_sha256") != BASELINE_WRAPPER_GATE_SHA256
        or wrapper.get("pending_reader_gate_sha256") != BASELINE_PENDING_GATE_SHA256
        or wrapper.get("legacy_reader_gate_sha256")
        != BASELINE_LEGACY_READER_GATE_SHA256
        or wrapper.get("baseline_packet_sha256") != packet_sha256
        or wrapper.get("baseline_receipt_sha256") != BASELINE_READER_RECEIPT_SHA256
        or wrapper.get("validation_rows") != 949
        or wrapper.get("test_rows") != 0
        or wrapper.get("test_targets_decoded") != 0
        or wrapper.get("target_fields_read") is not True
    ):
        raise ValueError("validation_baseline_wrapper_receipt_not_pass_or_mismatched")
    return {
        "status": "PASS",
        "phase": "HELDOUT_VALIDATION_SEALED_BASELINE_GENERATION",
        "output_packet_sha256": packet_sha256,
        "baseline_source_sha256": BASELINE_SOURCE_SHA256,
        "partition_contract_sha256": CONTRACT_SHA256,
        "test_targets_decoded": 0,
    }


def validate_baseline_review_manifest_pin(pin: Any) -> None:
    """Accept compact path/hash pin; the receipt content is checked separately."""
    if (
        not isinstance(pin, dict)
        or set(pin) != {"path", "sha256"}
        or pin.get("path") != BASELINE_OUTPUT_REVIEW
        or pin.get("sha256") != BASELINE_OUTPUT_REVIEW_SHA256
    ):
        raise ValueError("validation_baseline_review_manifest_pin_mismatch")


def load_reuse_evidence(
    *, freeze: dict[str, Any], root: Path = ROOT
) -> dict[str, dict[str, dict[str, str]]]:
    """Load only the two exact proof ledgers pinned into this frozen ruleset."""
    if freeze.get("code_pins", {}).get("scope10216_stage1_adapter", {}).get(
        "sha256"
    ) != sha(Path(__file__)):
        raise ValueError("stage1_adapter_not_pinned_by_frozen_ruleset")
    pins = freeze.get("source_evidence_reuse_pins")
    validate_reuse_pin_manifest(pins)
    projected: dict[str, dict[str, dict[str, str]]] = {}
    for name, spec in REUSE_PINS.items():
        path = root / spec["ledger_path"]
        receipt = root / spec["review_receipt_path"]
        if sha(receipt) != spec["review_receipt_sha256"]:
            raise ValueError(f"source_evidence_review_receipt_pin_mismatch:{name}")
        expected = spec["expected_source_verdict_counts"]
        projected[name] = _read_review_projection(
            path,
            spec["ledger_sha256"],
            sum(expected.values()),
            expected,
            verdict_field="reviewed_verdict" if name == "manual26" else "verdict",
        )
    correction_specs = REUSE_PINS["exact113"]
    proposal_path = root / correction_specs["correction_proposals_path"]
    corrections = _read_correction_proposals(proposal_path)
    error_ids = {
        obs
        for obs, proof in projected["exact113"].items()
        if proof["verdict"] == "CONFIRMED_TARGET_ERROR"
    }
    if set(corrections) != error_ids:
        raise ValueError("correction_proposals_do_not_match_reviewed_target_errors")
    for obs, correction in corrections.items():
        projected["exact113"][obs].update(correction)
    return projected


def validate_reuse_pin_manifest(pins: Any) -> None:
    """Accept the reviewed path/hash pin shape; derive counts from proof ledgers."""
    if not isinstance(pins, dict) or set(pins) != set(REUSE_PINS):
        raise ValueError("source_evidence_reuse_pins_mismatch")
    for name, expected in REUSE_PINS.items():
        supplied = pins[name]
        required = {
            key: expected[key]
            for key in (
                "ledger_path",
                "ledger_sha256",
                "review_receipt_path",
                "review_receipt_sha256",
            )
        }
        if name == "exact113":
            required.update(
                {
                    "correction_proposals_path": expected["correction_proposals_path"],
                    "correction_proposals_sha256": expected[
                        "correction_proposals_sha256"
                    ],
                }
            )
        if not isinstance(supplied, dict) or any(
            supplied.get(key) != value for key, value in required.items()
        ):
            raise ValueError(f"source_evidence_reuse_pin_mismatch:{name}")
        allowed = set(required) | {
            "expected_source_verdict_counts",
            "expected_correction_proposal_count",
        }
        if set(supplied) - allowed:
            raise ValueError(f"source_evidence_reuse_pin_unknown_fields:{name}")
        for optional in allowed - set(required):
            if optional in supplied and supplied[optional] != expected[optional]:
                raise ValueError(f"source_evidence_reuse_pin_optional_mismatch:{name}")


def _merge_proofs(
    proofs: dict[str, dict[str, dict[str, str]]],
) -> dict[str, list[dict[str, str]]]:
    merged: dict[str, list[dict[str, str]]] = {}
    for source_name, by_obs in proofs.items():
        for obs, proof in by_obs.items():
            entry = {"evidence_source": source_name, **proof}
            prior = merged.setdefault(obs, [])
            if prior and any(item["verdict"] != proof["verdict"] for item in prior):
                raise ValueError(f"conflicting_reused_source_verdicts:{obs}")
            prior.append(entry)
    return merged


def _is_applied_target_correction(row: dict[str, Any], proof: dict[str, Any]) -> bool:
    history = row.get("applied_correction_history")
    if not isinstance(history, list) or not history:
        return False
    for event in history:
        if not isinstance(event, dict):
            continue
        if (
            event.get("status") != "APPLIED"
            or event.get("verdict") != "CONFIRMED_TARGET_ERROR"
        ):
            continue
        if (
            proof.get("source_listing_id") is not None
            and event.get("source_listing_id") != proof["source_listing_id"]
        ):
            continue
        if (
            event.get("source_snapshot_path") != proof.get("source_snapshot_path")
            or event.get("source_snapshot_sha256")
            != proof.get("source_snapshot_sha256")
            or row.get("source_asking_price_vnd") != proof.get("old_target_vnd")
            or row.get("current_asking_price_vnd") != proof.get("new_target_vnd")
            or row.get("source_area_m2") != proof.get("old_area_m2")
            or row.get("current_area_m2") != proof.get("new_area_m2")
        ):
            continue
        return True
    return False


def assign_verdict(
    row: dict[str, Any], proof_rows: list[dict[str, str]] | None
) -> tuple[str, str]:
    """Pure disposition normalization; source screening flags remain unchanged."""
    flags = set(row.get("flag_ids") or [])
    needs_confirmation = row.get("source_confirmation_needed") is True
    proofs = proof_rows or []
    if proofs:
        proof_verdicts = {item["verdict"] for item in proofs}
        if len(proof_verdicts) != 1:
            raise ValueError("conflicting_reused_source_verdicts_for_row")
        original = next(iter(proof_verdicts))
        evidence_listing_ids = {
            item.get("source_listing_id")
            for item in proofs
            if item.get("source_listing_id") is not None
        }
        if evidence_listing_ids and evidence_listing_ids != {
            row.get("source_listing_id")
        }:
            return "UNRESOLVED", "REUSED_SOURCE_EVIDENCE_LISTING_ID_MISMATCH"
        if original == "CONFIRMED_TARGET_ERROR":
            if _is_applied_target_correction(
                row, next(item for item in proofs if item["verdict"] == original)
            ):
                return (
                    "SOURCE_CORRECTED",
                    "PINNED_SOURCE_REVIEW_AND_APPLIED_CORRECTION_HISTORY",
                )
            return "UNRESOLVED", "PINNED_SOURCE_ERROR_WITHOUT_APPLIED_CORRECTION_PROOF"
        if original == "SOURCE_SUPPORTED":
            if flags & HARD_CONFLICT_FLAGS:
                return "UNRESOLVED", "REUSED_SOURCE_PAIR_PROOF_WITH_NEW_HARD_CONFLICT"
            if flags - REUSABLE_SEMANTIC_FLAGS and needs_confirmation:
                return (
                    "UNRESOLVED",
                    "REUSED_SOURCE_PROOF_DOES_NOT_COVER_ALL_ACTIONABLE_FLAGS",
                )
            return "SOURCE_SUPPORTED", "EXPLICIT_PINNED_SOURCE_REVIEW"
        if original == "OUT_OF_SCOPE":
            return "OUT_OF_SCOPE", "EXPLICIT_PINNED_SOURCE_REVIEW"
        if original == "UNRESOLVED":
            return "UNRESOLVED", "EXPLICIT_PINNED_SOURCE_REVIEW"
    if needs_confirmation:
        return "UNRESOLVED", "ACTIONABLE_SCREENING_FLAG_REQUIRES_SOURCE_ADJUDICATION"
    return "NO_ACTIONABLE_WARNING", "NO_SOURCE_CONFIRMATION_FLAG_UNDER_FROZEN_RULES"


def adapt_ledger(
    base_rows: list[dict[str, Any]], proofs: dict[str, dict[str, dict[str, str]]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    proof_by_obs = _merge_proofs(proofs)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for original in base_rows:
        obs = original.get("observation_id")
        if not isinstance(obs, str) or obs in seen:
            raise ValueError("stage1_base_ledger_observation_id_missing_or_duplicate")
        seen.add(obs)
        row = dict(original)
        evidence = proof_by_obs.get(obs, [])
        verdict, basis = assign_verdict(row, evidence)
        row["screening_verdict"] = row.get("verdict")
        row["verdict"] = verdict
        row["verdict_basis"] = basis
        row["reused_source_evidence"] = [
            {
                "evidence_source": item["evidence_source"],
                "source_verdict": item["verdict"],
                **{
                    key: item[key]
                    for key in (
                        "source_snapshot_path",
                        "source_snapshot_sha256",
                        "old_target_vnd",
                        "new_target_vnd",
                        "old_area_m2",
                        "new_area_m2",
                    )
                    if key in item
                },
            }
            for item in evidence
        ]
        row["source_confirmation_needed"] = row.get("source_confirmation_needed")
        counts[verdict] += 1
        out.append(row)
    queue = [row for row in out if row["verdict"] == "UNRESOLVED"]
    return out, queue, dict(sorted(counts.items()))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )


def _call_frozen_evaluator(
    inputs: dict[str, Path], *, rule_freeze: Path, out_dir: Path
) -> dict[str, Any]:
    explicit = {name: value for name, value in inputs.items() if name != "rule_freeze"}
    # The reviewed target packet/receipt binds this immutable base ruleset.
    # run() validates the composite manifest before calling this helper.
    base_rules = ROOT / BASE_PREDICATE_RULESET
    if sha(base_rules) != BASE_PREDICATE_RULESET_SHA256:
        raise ValueError("base_predicate_ruleset_pin_mismatch")
    return frozen_evaluator.run(**explicit, rule_freeze=base_rules, out_dir=out_dir)


def cli_input_names() -> tuple[str, ...]:
    return (
        "covariate-packet",
        "covariate-receipt",
        "covariate-review",
        "scope-manifest",
        "current-overlay",
        "current-overlay-receipt",
        "current-overlay-review",
        "target-packet",
        "target-receipt",
        "target-review",
        "validation-baseline-packet",
        "validation-baseline-receipt",
        "validation-baseline-review",
        "rule-freeze",
    )


def run(
    *,
    out_dir: Path,
    exact113_ledger: Path,
    manual26_ledger: Path,
    validation_baseline_review: Path,
    **inputs: Path,
) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"refusing_to_overwrite:{out_dir}")
    rule_freeze = inputs.get("rule_freeze")
    if rule_freeze is None:
        raise ValueError("rule_freeze_required")
    freeze = freeze_validator.validate_freeze(rule_freeze)
    if (
        freeze.get("source_sha256") != SOURCE_SHA256
        or freeze.get("partition_contract_sha256") != CONTRACT_SHA256
        or freeze.get("code_pins", {})
        .get("scope10216_stage1_adapter", {})
        .get("sha256")
        != sha(Path(__file__))
        or freeze.get("validation_baseline_input_pins") != BASELINE_INPUT_PINS
    ):
        raise ValueError(
            "stage1_adapter_or_source_evidence_not_bound_to_frozen_ruleset"
        )
    validate_baseline_review_manifest_pin(
        freeze.get("validation_baseline_output_review_pin")
    )
    validate_reuse_pin_manifest(freeze.get("source_evidence_reuse_pins"))
    if (
        exact113_ledger.resolve() != (ROOT / EXACT113_LEDGER).resolve()
        or manual26_ledger.resolve() != (ROOT / MANUAL26_LEDGER).resolve()
        or validation_baseline_review.resolve()
        != (ROOT / BASELINE_OUTPUT_REVIEW).resolve()
    ):
        raise ValueError("evidence_paths_must_match_frozen_explicit_pins")
    if sha(validation_baseline_review) != BASELINE_OUTPUT_REVIEW_SHA256:
        raise ValueError("validation_baseline_output_review_pin_mismatch")
    # Metadata-only receipt verification; never opens the packet or labels.
    review = json.loads(
        validation_baseline_review.read_text(encoding="utf-8"),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
        object_pairs_hook=lambda pairs: _unique_object(pairs),
    )
    validate_baseline_output_review(
        review,
        packet_sha256=BASELINE_PACKET_SHA256,
        reader_receipt_sha256=BASELINE_READER_RECEIPT_SHA256,
    )
    wrapper_receipt = json.loads(
        inputs["validation_baseline_receipt"].read_text(encoding="utf-8"),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
        object_pairs_hook=lambda pairs: _unique_object(pairs),
    )
    normalized_baseline_receipt = normalize_reviewed_baseline_wrapper_receipt(
        wrapper_receipt,
        review,
        packet_sha256=BASELINE_PACKET_SHA256,
        wrapper_receipt_sha256=BASELINE_WRAPPER_RECEIPT_SHA256,
    )
    if sha(inputs["validation_baseline_packet"]) != BASELINE_PACKET_SHA256:
        raise ValueError("validation_baseline_packet_pin_mismatch")
    if (
        inputs["validation_baseline_receipt"].resolve()
        != (ROOT / BASELINE_WRAPPER_RECEIPT).resolve()
        or sha(inputs["validation_baseline_receipt"]) != BASELINE_WRAPPER_RECEIPT_SHA256
    ):
        raise ValueError("validation_baseline_reader_receipt_pin_mismatch")
    proofs = load_reuse_evidence(freeze=freeze)
    # Evaluate the unchanged predicates into an ephemeral directory; only the
    # adapted ledger/queue below are published. The temp directory is under the
    # destination parent so the frozen evaluator can emit relative paths.
    parent = out_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.TemporaryDirectory(
            prefix=".stage1_adapter_v2_", dir=parent
        ) as temp:
            tmp_path = Path(temp) / "frozen_evaluator_output"
            normalized_receipt_path = Path(temp) / "normalized_baseline_receipt.json"
            normalized_receipt_path.write_text(
                json.dumps(
                    normalized_baseline_receipt,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
                encoding="utf-8",
                newline="\n",
            )
            evaluator_inputs = dict(inputs)
            evaluator_inputs["validation_baseline_receipt"] = normalized_receipt_path
            base_summary = _call_frozen_evaluator(
                evaluator_inputs, rule_freeze=rule_freeze, out_dir=tmp_path
            )
            with (tmp_path / "scope10216_source_qa_ledger_v1.jsonl").open(
                encoding="utf-8"
            ) as stream:
                base_rows = [
                    json.loads(
                        line,
                        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
                    )
                    for line in stream
                ]
            ledger, queue, verdict_counts = adapt_ledger(base_rows, proofs)
            out_dir.mkdir(parents=True, exist_ok=False)
            ledger_path = out_dir / "scope10216_stage1_ledger_v2.jsonl"
            queue_path = out_dir / "scope10216_stage1_source_queue_v2.jsonl"
            _write_jsonl(ledger_path, ledger)
            _write_jsonl(queue_path, queue)
            summary = {
                "schema_version": SCHEMA,
                "status": "PASS_DETERMINISTIC_SCREENING_WITH_PINNED_EVIDENCE_REUSE",
                "source_sha256": SOURCE_SHA256,
                "partition_contract_sha256": CONTRACT_SHA256,
                "stage1_adapter_sha256": sha(Path(__file__)),
                "frozen_predicate_consumer_path": (
                    "scripts/evaluate_avm_scope10216_source_qa_v1.py"
                ),
                "frozen_predicate_consumer_sha256": sha(
                    ROOT / "scripts/evaluate_avm_scope10216_source_qa_v1.py"
                ),
                "ruleset_freeze_sha256": sha(rule_freeze),
                "composite_execution_ruleset_sha256": sha(rule_freeze),
                "base_predicate_ruleset_path": BASE_PREDICATE_RULESET,
                "base_predicate_ruleset_sha256": sha(ROOT / BASE_PREDICATE_RULESET),
                "target_packet_sha256": base_summary["target_packet_sha256"],
                "target_receipt_sha256": base_summary["target_receipt_sha256"],
                "target_review_sha256": base_summary["target_review_sha256"],
                "validation_baseline_packet_sha256": BASELINE_PACKET_SHA256,
                "validation_baseline_receipt_sha256": BASELINE_READER_RECEIPT_SHA256,
                "validation_baseline_output_review_path": BASELINE_OUTPUT_REVIEW,
                "validation_baseline_output_review_sha256": sha(
                    validation_baseline_review
                ),
                "validation_baseline_input_pins": BASELINE_INPUT_PINS,
                "validation_baseline_wrapper_receipt_sha256": sha(
                    inputs["validation_baseline_receipt"]
                ),
                "source_evidence_reuse_pins": REUSE_PINS,
                "source_evidence_reuse_rows_in_scope": {
                    name: sum(
                        obs in {r["observation_id"] for r in ledger} for obs in by_obs
                    )
                    for name, by_obs in proofs.items()
                },
                "old_action_tables_merged": False,
                "source_adjudication_performed": False,
                "data_materialized": False,
                "model_fit_or_predictions_or_performance_computed": False,
                "row_count": len(ledger),
                "queue_row_count": len(queue),
                "verdict_counts": verdict_counts,
                "ledger_path": ledger_path.relative_to(ROOT).as_posix(),
                "ledger_sha256": sha(ledger_path),
                "queue_path": queue_path.relative_to(ROOT).as_posix(),
                "queue_sha256": sha(queue_path),
            }
            summary_path = out_dir / "scope10216_stage1_summary_v2.json"
            with summary_path.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(
                    summary,
                    stream,
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                )
                stream.write("\n")
            return summary
    except BaseException:
        # Failed attempts remain append-only for later review; never delete them.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact113-ledger", type=Path, required=True)
    parser.add_argument("--manual26-ledger", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    for name in cli_input_names():
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    values = vars(args)
    out = values.pop("out_dir")
    print(
        json.dumps(
            run(out_dir=out, **{k.replace("-", "_"): v for k, v in values.items()}),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
