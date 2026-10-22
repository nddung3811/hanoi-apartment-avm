"""Read only direct validation/test target evidence after separate scope gates.

This producer is intentionally separate from the earlier nonheldout producer.
It reads identities first, then decodes an exact allowlist of direct partition
observation IDs. Listing/cluster aliases never expand that allowlist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import data_v2_safe_loader as identity_loader
import run_avm_full_population_target_evidence_v2 as target_base
from data_v2_safe_loader import _decoded_string, _identity_value, _skip_value, _space, index_records
from run_avm_full_population_target_evidence_v2 import (
    CONTRACT_SHA256, SOURCE, SOURCE_SHA256, _span_sha, decode_code,
    select_string, sha,
)

ROOT = Path(__file__).resolve().parents[1]
PARTITION_CONTRACT = ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"
IDENTITY_LOADER_CODE = Path(identity_loader.__file__).resolve()
TARGET_BASE_CODE = Path(target_base.__file__).resolve()
STAGE1_RULE_CONSUMER = ROOT / "scripts/full_population_integrity_qa.py"
STAGE1_RULE_REGISTRY = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/integrity_audit_stage1_full_population_attempt_002/rule_registry.json"
STAGE1_REVIEW_RECEIPT = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/integrity_audit_stage1_full_population_attempt_002/reviewer_stage1_attempt002_review_luna.json"
SOURCE_ADJUDICATOR = ROOT / "scripts/adjudicate_flagged_source_records_v1.py"
SOURCE_PARSER = ROOT / "src/avm/parsing/batdongsan.py"
SOURCE_ADJUDICATOR_REVIEW = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/reviewer_adjudicator_code_review_B110C59F.json"
VALIDATION_BASELINE_READER = ROOT / "scripts/extract_sealed_validation_baseline_v1.py"
VALIDATION_BASELINE_READER_REVIEW = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/reviewer_sealed_validation_baseline_reader_v1.json"
HELDOUT_SOURCE_EVALUATOR = ROOT / "scripts/evaluate_avm_heldout_source_qa_v1.py"
HELDOUT_SOURCE_EVALUATOR_REVIEW = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/reviewer_heldout_source_evaluator_v1.json"
SCHEMA = "avm.full-population-qa.heldout-direct-target-producer.v1"
MAX_EVIDENCE_CHARS = 4096
NUMERIC_TOP = {"asking_price_vnd", "semantic_review_confidence"}
ENUM_TOP = {
    "price_quality", "target_quality", "price_outlier_reason", "semantic_review_label",
    "semantic_rule", "avm_eligibility", "quality_eligibility", "identity_eligibility",
}
CODE_LIST_TOP = {"quality_reason"}
TUPLE_SCALARS = {"price_vnd", "area_m2", "source_row", "extraction_method", "evidence"}
FIELD_ALLOWLIST = sorted(NUMERIC_TOP | ENUM_TOP | CODE_LIST_TOP | {"unit_tuple." + k for k in TUPLE_SCALARS})
JSON_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")
_INVALID = object()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def _number_or_null(data: mmap.mmap, start: int, end: int) -> int | float | None | object:
    """Parse only a short JSON number or null token; never decode arbitrary values."""
    while start < end and data[start] in b" \t\r\n":
        start += 1
    while end > start and data[end - 1] in b" \t\r\n":
        end -= 1
    token_length = end - start
    if token_length == 4 and data[start:end] == b"null":
        return None
    if token_length < 1 or token_length > 128:
        return _INVALID
    token = bytes(data[start:end])
    if not JSON_NUMBER.fullmatch(token):
        return _INVALID
    try:
        if b"." not in token and b"e" not in token.lower():
            return int(token)
        value = float(token)
    except (ValueError, OverflowError):
        return _INVALID
    return value if math.isfinite(value) else _INVALID


def _direct_partition_ids(contract: dict[str, Any]) -> tuple[dict[str, str], set[str]]:
    partitions: dict[str, str] = {}
    for row in contract.get("records", []):
        if not isinstance(row, dict):
            raise ValueError("partition_contract_record_not_object")
        obs = row.get("observation_id")
        part = row.get("partition")
        if not isinstance(obs, str) or obs in partitions:
            raise ValueError("partition_contract_observation_missing_or_duplicate")
        if part not in {"train", "validation", "test"}:
            raise ValueError("partition_contract_partition_invalid")
        partitions[obs] = part
    allowed = {obs for obs, part in partitions.items() if part in {"validation", "test"}}
    if len(allowed) != 2191 or sum(part == "validation" for part in partitions.values()) != 949 or sum(part == "test" for part in partitions.values()) != 1242:
        raise ValueError("direct_heldout_partition_count_mismatch")
    return partitions, allowed


def _scan_unit_tuple(data: mmap.mmap, start: int, row: dict[str, Any], evidence_spans: dict[str, tuple[int, int, int]],
                     presence: Counter[str], decoded: Counter[str], invalid: Counter[str]) -> int:
    pos = _space(data, start)
    if data[pos] != ord("{"):
        invalid["unit_tuple_nonobject"] += 1
        return _skip_value(data, pos)
    pos = _space(data, pos + 1)
    seen: set[str] = set()
    if data[pos] == ord("}"):
        return pos + 1
    while True:
        key, pos = _decoded_string(data, pos)
        if key in seen:
            raise ValueError(f"duplicate_unit_tuple_key:{key}")
        seen.add(key)
        pos = _space(data, pos)
        if data[pos] != ord(":"):
            raise ValueError("unit_tuple_colon_missing")
        value_start = _space(data, pos + 1)
        value_end = _skip_value(data, value_start)
        if key in {"price_vnd", "area_m2", "source_row"}:
            output_key = "unit_tuple_" + key
            value = _number_or_null(data, value_start, value_end)
            presence["unit_tuple." + key] += 1
            if value is None or (type(value) in (int, float) and math.isfinite(value)):
                row[output_key] = value
                decoded["unit_tuple." + key] += 1
            else:
                invalid["unit_tuple." + key] += 1
        elif key == "extraction_method":
            presence["unit_tuple.extraction_method"] += 1
            ok, value = decode_code(data, value_start, value_end)
            if ok:
                row["unit_tuple_extraction_method"] = value
                decoded["unit_tuple.extraction_method"] += 1
            else:
                invalid["unit_tuple.extraction_method"] += 1
        elif key == "evidence":
            presence["unit_tuple.evidence"] += 1
            snippet, truncated = select_string(data, value_start, value_end, limit=MAX_EVIDENCE_CHARS)
            if snippet is not None:
                row["unit_tuple_evidence"] = snippet
                evidence_spans["unit_tuple.evidence"] = (value_start, value_end, truncated)
                decoded["unit_tuple.evidence"] += 1
            elif truncated:
                row.setdefault("evidence_oversized_fields", []).append("unit_tuple.evidence")
                row["evidence_truncated_char_count"] = truncated
                invalid["unit_tuple.evidence_oversized_skipped"] += 1
            else:
                invalid["unit_tuple.evidence_nonstring_skipped"] += 1
        pos = _space(data, value_end)
        if data[pos] == ord("}"):
            return pos + 1
        if data[pos] != ord(","):
            raise ValueError("unit_tuple_separator_missing")
        pos = _space(data, pos + 1)


def run(*, gate_path: Path, covariate_packet: Path, covariate_receipt: Path,
        scope_manifest: Path, identity_rows: Path, rule_freeze: Path, output_packet: Path,
        output_receipt: Path) -> dict[str, Any]:
    gate = _json(gate_path)
    if gate.get("schema_version") != "avm.full-population-qa.access-gate.v1" or gate.get("status") != "PASS" or gate.get("phase") != "HELDOUT_DIRECT_TARGET_EVIDENCE_GENERATION":
        raise ValueError("heldout_direct_generation_gate_not_pass")
    if gate.get("target_decode_authorized") is not True:
        raise ValueError("heldout_direct_target_decode_not_authorized")
    if gate.get("permitted_record_count") != 2191 or gate.get("validation_record_count") != 949 or gate.get("test_record_count") != 1242:
        raise ValueError("heldout_direct_gate_scope_count_mismatch")
    pins = {
        "producer_code": Path(__file__), "identity_loader_code": IDENTITY_LOADER_CODE,
        "target_base_code": TARGET_BASE_CODE, "source_file": SOURCE,
        "partition_contract": PARTITION_CONTRACT, "covariate_packet": covariate_packet,
        "covariate_receipt": covariate_receipt, "protected_scope_manifest": scope_manifest,
        "source_identity_rows": identity_rows, "rule_freeze_manifest": rule_freeze,
    }
    for key, path in pins.items():
        bound = gate.get(key)
        if not isinstance(bound, dict) or bound.get("sha256") != sha(path):
            raise ValueError(f"gate_pin_mismatch:{key}")
        if key == "source_file" and bound.get("byte_count") != path.stat().st_size:
            raise ValueError("source_byte_count_mismatch")
    if sha(SOURCE) != SOURCE_SHA256 or gate["source_file"].get("sha256") != SOURCE_SHA256:
        raise ValueError("source_hash_mismatch")
    if gate.get("partition_contract_sha256") != CONTRACT_SHA256 or sha(PARTITION_CONTRACT) != CONTRACT_SHA256:
        raise ValueError("partition_contract_hash_mismatch")
    if gate.get("field_allowlist") != FIELD_ALLOWLIST or gate.get("maximum_snippet_characters") != MAX_EVIDENCE_CHARS:
        raise ValueError("heldout_field_allowlist_or_bound_mismatch")
    if gate.get("protected_alias_only_target_decode_count") != 0 or gate.get("forbidden_unknown_field_decode_count") != 0:
        raise ValueError("gate_does_not_explicitly_prohibit_forbidden_decodes")

    receipt = _json(covariate_receipt)
    if (receipt.get("status") != "PASS" or receipt.get("phase") != "COVARIATE_ONLY"
            or receipt.get("source_sha256") != SOURCE_SHA256
            or receipt.get("partition_contract_sha256") != CONTRACT_SHA256
            or receipt.get("inventory_sha256") != sha(covariate_packet)
            or receipt.get("all_target_decode_count") != 0
            or receipt.get("all_free_text_or_evidence_decode_count") != 0):
        raise ValueError("covariate_packet_receipt_not_clean")
    manifest = _json(scope_manifest)
    if manifest.get("source_sha256") != SOURCE_SHA256 or manifest.get("partition_contract_sha256") != CONTRACT_SHA256:
        raise ValueError("protected_scope_manifest_pin_mismatch")
    partition_by_obs, direct_ids = _direct_partition_ids(_json(PARTITION_CONTRACT))
    if direct_ids != set(manifest.get("protected_observation_ids", [])):
        raise ValueError("direct_partition_ids_differ_from_reviewed_identity_manifest")
    direct_ids_hash = hashlib.sha256(("\n".join(sorted(direct_ids)) + "\n").encode("utf-8")).hexdigest()
    if gate.get("direct_partition_observation_ids_sha256") != direct_ids_hash:
        raise ValueError("gate_direct_id_set_hash_mismatch")
    frozen = _json(rule_freeze)
    if (frozen.get("schema_version") != "avm.full-population-qa.rule-freeze.v1"
            or frozen.get("status") != "PASS"
            or frozen.get("phase") != "FROZEN_BEFORE_HELDOUT_TARGET_DECODE"
            or frozen.get("source_sha256") != SOURCE_SHA256
            or frozen.get("partition_contract_sha256") != CONTRACT_SHA256
            or frozen.get("heldout_direct_observation_ids_sha256") != direct_ids_hash
            or frozen.get("heldout_direct_observation_count") != 2191
            or frozen.get("validation_observation_count") != 949
            or frozen.get("test_observation_count") != 1242):
        raise ValueError("frozen_rule_manifest_not_bound_to_exact_heldout_scope")
    frozen_code_pins = frozen.get("code_pins", {})
    expected_freeze_codes = {
        "heldout_target_producer": Path(__file__),
        "identity_loader": IDENTITY_LOADER_CODE,
        "target_reader_base": TARGET_BASE_CODE,
        "stage1_rule_consumer": STAGE1_RULE_CONSUMER,
        "stage1_rule_registry": STAGE1_RULE_REGISTRY,
        "source_adjudicator": SOURCE_ADJUDICATOR,
        "source_parser": SOURCE_PARSER,
        "validation_baseline_reader": VALIDATION_BASELINE_READER,
        "heldout_source_evaluator": HELDOUT_SOURCE_EVALUATOR,
    }
    for name, path in expected_freeze_codes.items():
        pin = frozen_code_pins.get(name)
        if not isinstance(pin, dict) or pin.get("path") != path.relative_to(ROOT).as_posix() or pin.get("sha256") != sha(path):
            raise ValueError(f"frozen_rule_code_pin_mismatch:{name}")
    frozen_reviews = frozen.get("review_receipt_pins", {})
    expected_reviews = {
        "stage1_rule_registry_review": (STAGE1_REVIEW_RECEIPT, "PASS_STAGE1_SCREENING_QUEUE"),
        "source_adjudicator_code_review": (SOURCE_ADJUDICATOR_REVIEW, "PASS_CODE_REVIEW_AND_THREE_TARGETED_RUNTIME_CASES"),
        "validation_baseline_reader_review": (VALIDATION_BASELINE_READER_REVIEW, "PASS_CODE_REVIEW_ONLY"),
        "heldout_source_evaluator_review": (HELDOUT_SOURCE_EVALUATOR_REVIEW, "PASS_CODE_REVIEW_ONLY"),
    }
    for name, (path, expected_status) in expected_reviews.items():
        pin = frozen_reviews.get(name)
        if not isinstance(pin, dict) or pin.get("path") != path.relative_to(ROOT).as_posix() or pin.get("sha256") != sha(path):
            raise ValueError(f"frozen_rule_review_receipt_pin_mismatch:{name}")
        review = _json(path)
        if review.get("status") != expected_status:
            raise ValueError(f"frozen_rule_review_not_pass:{name}")
    if frozen_reviews["source_adjudicator_code_review"].get("producer_sha256") != sha(SOURCE_ADJUDICATOR):
        raise ValueError("source_adjudicator_review_does_not_pin_final_code")
    if frozen_reviews["validation_baseline_reader_review"].get("producer_sha256") != sha(VALIDATION_BASELINE_READER):
        raise ValueError("validation_baseline_review_does_not_pin_final_code")
    if frozen_reviews["heldout_source_evaluator_review"].get("producer_sha256") != sha(HELDOUT_SOURCE_EVALUATOR):
        raise ValueError("heldout_evaluator_review_does_not_pin_final_code")

    cov_by_index: dict[int, dict[str, Any]] = {}
    cov_by_obs: dict[str, dict[str, Any]] = {}
    with covariate_packet.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            index, obs = row.get("record_index"), row.get("observation_id")
            if not isinstance(index, int) or isinstance(index, bool) or index in cov_by_index:
                raise ValueError(f"covariate_row_index_invalid:{line_number}")
            if not isinstance(obs, str) or obs in cov_by_obs or row.get("source_sha256") != SOURCE_SHA256:
                raise ValueError(f"covariate_identity_invalid:{line_number}")
            if row.get("heldout_masked") is not True:
                if obs in direct_ids:
                    raise ValueError("direct_heldout_id_not_protected_in_prior_covariate_mask")
            cov_by_index[index] = row
            cov_by_obs[obs] = row
    selected = {obs: row for obs, row in cov_by_obs.items() if obs in direct_ids}
    if set(selected) != direct_ids or len(selected) != 2191:
        raise ValueError("direct_heldout_identity_coverage_mismatch")
    if any(not row.get("heldout_masked") for row in selected.values()):
        raise ValueError("direct_heldout_row_missing_prior_alias_mask")
    if output_packet.exists() or output_receipt.exists():
        raise FileExistsError("heldout target output exists; refusing overwrite")

    records = index_records(SOURCE)
    if len(records) != 11495 or set(cov_by_index) != set(range(len(records))):
        raise ValueError("source_identity_index_and_covariate_rows_do_not_align")
    identity_by_index: dict[int, dict[str, Any]] = {}
    with identity_rows.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            identity = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            idx = identity.get("record_index")
            if not isinstance(idx, int) or isinstance(idx, bool) or idx in identity_by_index:
                raise ValueError(f"identity_rows_index_invalid:{line_number}")
            identity_by_index[idx] = identity
    if set(identity_by_index) != set(range(len(records))):
        raise ValueError("identity_rows_record_index_coverage_mismatch")
    selected_indices: dict[int, str] = {}
    for idx, record in enumerate(records):
        cov = cov_by_index[idx]
        if record.identity != {k: cov.get(k) for k in ("observation_id", "source_listing_id", "property_cluster_id")}:
            raise ValueError(f"source_identity_alignment_mismatch:{idx}")
        identity = identity_by_index[idx]
        if any(identity.get(k) != cov.get(k) for k in ("observation_id", "source_listing_id", "property_cluster_id")):
            raise ValueError(f"identity_packet_alignment_mismatch:{idx}")
        if identity.get("heldout_masked") != cov.get("heldout_masked"):
            raise ValueError(f"identity_packet_mask_mismatch:{idx}")
        if cov.get("observation_id") in direct_ids:
            selected_indices[idx] = cov["observation_id"]
    if len(selected_indices) != 2191:
        raise ValueError("source_index_does_not_select_exact_direct_heldout_ids")
    selected_index_hash = hashlib.sha256(json.dumps(sorted(selected_indices), separators=(",", ":")).encode("ascii")).hexdigest()
    if gate.get("permitted_row_index_set_sha256") != selected_index_hash:
        raise ValueError("gate_row_index_set_hash_mismatch")

    output_packet.parent.mkdir(parents=True, exist_ok=True)
    output_receipt.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_packet.with_name(output_packet.name + ".tmp." + uuid.uuid4().hex)
    decoded: Counter[str] = Counter()
    field_presence: Counter[str] = Counter()
    invalid: Counter[str] = Counter()
    evidence_spans = 0
    evidence_oversized = 0
    with SOURCE.open("rb") as source_stream, mmap.mmap(source_stream.fileno(), 0, access=mmap.ACCESS_READ) as data, tmp.open("w", encoding="utf-8", newline="\n") as out:
        for idx, obs in sorted(selected_indices.items()):
            cov, record = cov_by_index[idx], records[idx]
            row: dict[str, Any] = {
                "record_index": idx, "observation_id": obs,
                "source_listing_id": cov.get("source_listing_id"),
                "property_cluster_id": cov.get("property_cluster_id"),
                "partition": partition_by_obs[obs],
                "target_origin": "historical_source_record",
                "source_asking_price_vnd": None, "semantic_review_confidence": None,
                "unit_tuple_price_vnd": None, "unit_tuple_area_m2": None,
                "unit_tuple_source_row": None, "unit_tuple_extraction_method": None,
                "unit_tuple_evidence": None,
            }
            evidence_spans_for_row: dict[str, tuple[int, int, int]] = {}
            present: Counter[str] = Counter()
            pos = _space(data, record.start + 1)
            seen: set[str] = set()
            while data[pos] != ord("}"):
                key, pos = _decoded_string(data, pos)
                if key in seen:
                    raise ValueError(f"duplicate_top_level_field:{idx}:{key}")
                seen.add(key)
                pos = _space(data, pos)
                if data[pos] != ord(":"):
                    raise ValueError("top_level_colon_missing")
                value_start = _space(data, pos + 1)
                if key in {"observation_id", "source_listing_id", "property_cluster_id"}:
                    value, pos = _identity_value(data, value_start)
                    if value != row[key]:
                        raise ValueError(f"selected_source_identity_mismatch:{idx}:{key}")
                elif key in NUMERIC_TOP:
                    end = _skip_value(data, value_start)
                    value = _number_or_null(data, value_start, end)
                    present[key] += 1
                    if value is None or (type(value) in (int, float) and math.isfinite(value)):
                        row[key if key == "semantic_review_confidence" else "source_asking_price_vnd"] = value
                        decoded[key] += 1
                    else:
                        invalid[key] += 1
                    pos = end
                elif key in ENUM_TOP or key in CODE_LIST_TOP:
                    end = _skip_value(data, value_start)
                    present[key] += 1
                    ok, value = decode_code(data, value_start, end, allow_list=key in CODE_LIST_TOP)
                    if ok:
                        row[key] = value
                        decoded[key] += 1
                    else:
                        invalid[key] += 1
                    pos = end
                elif key == "unit_tuple":
                    pos = _scan_unit_tuple(data, value_start, row, evidence_spans_for_row, present, decoded, invalid)
                    evidence_oversized += len(row.get("evidence_oversized_fields", []))
                else:
                    pos = _skip_value(data, value_start)
                pos = _space(data, pos)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError("top_level_separator_missing")
                pos = _space(data, pos + 1)
            row["source_json_path"] = f"modeling_dataset.json#/records/{idx}"
            row["source_byte_start"] = record.start
            row["source_byte_end"] = record.end
            row["source_record_sha256"] = _span_sha(data, record.start, record.end)
            row["evidence_fields"] = sorted(evidence_spans_for_row)
            row["evidence_spans"] = {
                name: {"byte_start": start, "byte_end": end, "slice_sha256": _span_sha(data, start, end)}
                for name, (start, end, _) in sorted(evidence_spans_for_row.items())
            }
            evidence_spans += len(evidence_spans_for_row)
            for key in present:
                field_presence[key] += 1
            allowed_paths = sorted(NUMERIC_TOP | ENUM_TOP | CODE_LIST_TOP | {"unit_tuple." + k for k in TUPLE_SCALARS})
            row["field_coverage"] = {key: ("PRESENT" if key in present else "NOT_PRESENT") for key in allowed_paths}
            for key in allowed_paths:
                if key not in present:
                    field_presence[key + "__not_present"] += 1
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(output_packet)
    result = {
        "schema_version": "avm.full-population-qa.heldout-direct-target-access-receipt.v1",
        "status": "PASS", "phase": "HELDOUT_DIRECT_TARGET_EVIDENCE_GENERATION",
        "source_sha256": SOURCE_SHA256, "partition_contract_sha256": CONTRACT_SHA256,
        "producer_code_sha256": sha(Path(__file__)), "identity_loader_code_sha256": sha(IDENTITY_LOADER_CODE),
        "target_base_code_sha256": sha(TARGET_BASE_CODE), "generation_gate_sha256": sha(gate_path),
        "covariate_packet_sha256": sha(covariate_packet), "covariate_receipt_sha256": sha(covariate_receipt),
        "scope_manifest_sha256": sha(scope_manifest), "identity_rows_sha256": sha(identity_rows),
        "rule_freeze_manifest_sha256": sha(rule_freeze),
        "stage1_rule_registry_sha256": sha(STAGE1_RULE_REGISTRY),
        "stage1_rule_consumer_sha256": sha(STAGE1_RULE_CONSUMER),
        "source_adjudicator_sha256": sha(SOURCE_ADJUDICATOR),
        "source_parser_sha256": sha(SOURCE_PARSER),
        "source_adjudicator_review_receipt_sha256": sha(SOURCE_ADJUDICATOR_REVIEW),
        "permitted_record_count": 2191, "validation_record_count": 949, "test_record_count": 1242,
        "output_packet_path": output_packet.as_posix(), "output_packet_sha256": sha(output_packet),
        "protected_alias_only_target_decode_count": 0, "nonheldout_source_rows_redecoded": 0,
        "forbidden_unknown_field_decode_count": 0, "prediction_or_performance_decode_count": 0,
        "decoded_field_counts": dict(sorted(decoded.items())),
        "field_presence_counts": dict(sorted(field_presence.items())),
        "invalid_domain_field_counts": dict(sorted(invalid.items())),
        "bounded_evidence_snippet_count": evidence_spans, "oversized_evidence_skipped_count": evidence_oversized,
        "maximum_snippet_characters": MAX_EVIDENCE_CHARS,
        "selected_direct_observation_ids_sha256": direct_ids_hash,
        "selected_row_index_set_sha256": selected_index_hash,
    }
    receipt_tmp = output_receipt.with_name(output_receipt.name + ".tmp." + uuid.uuid4().hex)
    receipt_tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    receipt_tmp.replace(output_receipt)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--covariate-packet", type=Path, required=True)
    parser.add_argument("--covariate-receipt", type=Path, required=True)
    parser.add_argument("--scope-manifest", type=Path, required=True)
    parser.add_argument("--identity-rows", type=Path, required=True)
    parser.add_argument("--rule-freeze", type=Path, required=True)
    parser.add_argument("--output-packet", type=Path, required=True)
    parser.add_argument("--output-receipt", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
