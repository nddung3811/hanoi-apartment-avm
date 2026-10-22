"""Apply the frozen deterministic source QA rules to directly partitioned holdouts.

Consumes only the gated covariate and heldout source-evidence packets. It does
not load raw source, train a model, or calculate model-performance metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import full_population_integrity_qa as rules

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"
CONTRACT = ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"
RULE_REGISTRY = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/integrity_audit_stage1_full_population_attempt_002/rule_registry.json"
SCHEMA = "avm.full-population-qa.heldout-source-qa.v1"
ADVERSE_REASON_CODES = {
    "missing_or_non_positive_total_price", "extreme_derived_price_per_m2",
    "combined_apartment_area_is_not_single_unit_area", "listing_semantics_quarantined",
    "land_listing_area_is_not_apartment_area",
}
TARGET_PACKET_FIELDS = {
    "record_index", "observation_id", "source_listing_id", "property_cluster_id", "partition", "target_origin",
    "source_asking_price_vnd", "semantic_review_confidence", "unit_tuple_price_vnd", "unit_tuple_area_m2",
    "unit_tuple_source_row", "unit_tuple_extraction_method", "unit_tuple_evidence", "price_quality",
    "target_quality", "price_outlier_reason", "semantic_review_label", "semantic_rule", "avm_eligibility",
    "quality_eligibility", "identity_eligibility", "quality_reason", "evidence_oversized_fields",
    "evidence_truncated_char_count", "source_json_path", "source_byte_start", "source_byte_end",
    "source_record_sha256", "evidence_fields", "evidence_spans", "field_coverage",
}
BASELINE_PACKET_FIELDS = {
    "observation_id", "partition", "baseline_source_path", "baseline_source_sha256", "baseline_record_index",
    "baseline_asking_price_vnd", "baseline_area_m2", "field_coverage",
}
TARGET_COVERAGE_FIELDS = {
    "asking_price_vnd", "semantic_review_confidence", "price_quality", "target_quality", "price_outlier_reason",
    "semantic_review_label", "semantic_rule", "avm_eligibility", "quality_eligibility", "identity_eligibility",
    "quality_reason", "unit_tuple.price_vnd", "unit_tuple.area_m2", "unit_tuple.source_row",
    "unit_tuple.extraction_method", "unit_tuple.evidence",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            if not isinstance(row, dict):
                raise ValueError(f"row_not_object:{line_number}")
            rows.append(row)
    return rows


def id_hash(values: set[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(values)) + "\n").encode("utf-8")).hexdigest()


def run(*, covariate_packet: Path, covariate_receipt: Path, covariate_review: Path,
        target_packet: Path, target_receipt: Path,
        target_review: Path, validation_baseline_packet: Path,
        validation_baseline_receipt: Path, rule_freeze: Path, out_dir: Path) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"refusing_to_overwrite:{out_dir}")
    freeze = read_json(rule_freeze)
    if freeze.get("status") != "PASS" or freeze.get("phase") != "FROZEN_BEFORE_HELDOUT_TARGET_DECODE":
        raise ValueError("rule_freeze_not_pass")
    if freeze.get("source_sha256") != SOURCE_SHA256 or freeze.get("partition_contract_sha256") != sha(CONTRACT):
        raise ValueError("rule_freeze_source_or_contract_pin_mismatch")
    if sha(RULE_REGISTRY) != freeze.get("rule_registry_sha256"):
        raise ValueError("frozen_rule_registry_hash_mismatch")
    expected_code_pin = freeze.get("code_pins", {}).get("heldout_source_evaluator", {})
    if expected_code_pin.get("path") != Path(__file__).relative_to(ROOT).as_posix() or expected_code_pin.get("sha256") != sha(Path(__file__)):
        raise ValueError("heldout_evaluator_not_pinned_in_rule_freeze")
    if freeze.get("heldout_direct_observation_count") != 2191:
        raise ValueError("heldout_scope_count_mismatch")
    cov_receipt = read_json(covariate_receipt)
    if (cov_receipt.get("status") != "PASS" or cov_receipt.get("phase") != "COVARIATE_ONLY"
            or cov_receipt.get("source_sha256") != SOURCE_SHA256
            or cov_receipt.get("partition_contract_sha256") != sha(CONTRACT)
            or cov_receipt.get("inventory_sha256") != sha(covariate_packet)
            or cov_receipt.get("all_target_decode_count") != 0
            or cov_receipt.get("all_free_text_or_evidence_decode_count") != 0):
        raise ValueError("covariate_packet_receipt_not_pass")
    cov_review = read_json(covariate_review)
    if (cov_review.get("status") != "PASS"
            or cov_review.get("pins", {}).get("covariate_inventory_sha256") != sha(covariate_packet)
            or cov_review.get("pins", {}).get("producer_receipt_sha256") != sha(covariate_receipt)):
        raise ValueError("covariate_packet_review_not_pass")
    review = read_json(target_review)
    producer_sha = freeze.get("code_pins", {}).get("heldout_target_producer", {}).get("sha256")
    if (review.get("status") != "PASS_HELDOUT_DIRECT_PACKET" or review.get("packet_sha256") != sha(target_packet)
            or review.get("producer_sha256") != producer_sha
            or review.get("source_sha256") != SOURCE_SHA256
            or review.get("partition_contract_sha256") != sha(CONTRACT)):
        raise ValueError("heldout_packet_review_not_pass")
    receipt = read_json(target_receipt)
    if (receipt.get("status") != "PASS" or receipt.get("output_packet_sha256") != sha(target_packet)
            or receipt.get("source_sha256") != SOURCE_SHA256
            or receipt.get("partition_contract_sha256") != sha(CONTRACT)
            or receipt.get("producer_code_sha256") != producer_sha
            or receipt.get("rule_freeze_manifest_sha256") != sha(rule_freeze)):
        raise ValueError("heldout_target_packet_receipt_not_pass")
    if receipt.get("permitted_record_count") != 2191 or receipt.get("protected_alias_only_target_decode_count") != 0:
        raise ValueError("heldout_packet_scope_receipt_invalid")
    baseline_receipt = read_json(validation_baseline_receipt)
    if (baseline_receipt.get("status") != "PASS"
            or baseline_receipt.get("phase") != "HELDOUT_VALIDATION_SEALED_BASELINE_GENERATION"
            or baseline_receipt.get("output_packet_sha256") != sha(validation_baseline_packet)
            or baseline_receipt.get("validation_baseline_rows") != 949
            or baseline_receipt.get("test_targets_decoded") != 0
            or baseline_receipt.get("partition_contract_sha256") != sha(CONTRACT)
            or baseline_receipt.get("identity_loader_code_sha256") != freeze.get("code_pins", {}).get("identity_loader", {}).get("sha256")
            or baseline_receipt.get("producer_code_sha256") != freeze.get("code_pins", {}).get("validation_baseline_reader", {}).get("sha256")):
        raise ValueError("sealed_validation_baseline_packet_not_pass")
    if baseline_receipt.get("baseline_source_sha256") != freeze.get("baseline_validation_source_sha256"):
        raise ValueError("sealed_validation_baseline_source_pin_mismatch")

    contract = read_json(CONTRACT)
    partition = {}
    for row in contract.get("records", []):
        obs, part = row.get("observation_id"), row.get("partition")
        if not isinstance(obs, str) or part not in {"train", "validation", "test"} or obs in partition:
            raise ValueError("partition_contract_identity_missing_duplicate_or_invalid")
        partition[obs] = part
    direct = {obs for obs, part in partition.items() if part in {"validation", "test"}}
    validation = {obs for obs in direct if partition[obs] == "validation"}
    test = {obs for obs in direct if partition[obs] == "test"}
    if len(direct) != 2191 or len(validation) != 949 or len(test) != 1242 or id_hash(direct) != freeze.get("heldout_direct_observation_ids_sha256"):
        raise ValueError("exact_direct_partition_id_scope_mismatch")
    if receipt.get("selected_direct_observation_ids_sha256") != id_hash(direct):
        raise ValueError("heldout_receipt_direct_id_hash_mismatch")
    if review.get("direct_observation_ids_sha256") != id_hash(direct):
        raise ValueError("heldout_review_direct_id_hash_mismatch")
    cov_rows = read_jsonl(covariate_packet)
    target_rows = read_jsonl(target_packet)
    baseline_rows = read_jsonl(validation_baseline_packet)
    cov = {r.get("observation_id"): r for r in cov_rows}
    targets = {r.get("observation_id"): r for r in target_rows}
    baselines = {r.get("observation_id"): r for r in baseline_rows}
    if len(cov) != len(cov_rows) or len(targets) != len(target_rows) or set(targets) != direct:
        raise ValueError("heldout_packet_identity_set_mismatch")
    if any(set(row) != rules.COVARIATE_ROW_KEYS for row in cov_rows):
        raise ValueError("covariate_packet_field_allowlist_mismatch")
    if len(baselines) != len(baseline_rows) or set(baselines) != validation:
        raise ValueError("sealed_validation_baseline_identity_set_mismatch")
    baseline_indices = [r.get("baseline_record_index") for r in baseline_rows]
    if any(not isinstance(i, int) or isinstance(i, bool) for i in baseline_indices) or len(set(baseline_indices)) != 949:
        raise ValueError("sealed_validation_baseline_record_indices_invalid")
    target_indices = [r.get("record_index") for r in target_rows]
    if any(not isinstance(i, int) or isinstance(i, bool) for i in target_indices) or len(set(target_indices)) != 2191:
        raise ValueError("heldout_target_record_indices_invalid")
    index_hash = hashlib.sha256(json.dumps(sorted(target_indices), separators=(",", ":")).encode("ascii")).hexdigest()
    if receipt.get("selected_row_index_set_sha256") != index_hash:
        raise ValueError("heldout_receipt_row_index_set_mismatch")
    if any(row.get("heldout_masked") is not True for row in (cov.get(i) for i in direct)):
        raise ValueError("direct_heldout_not_protected_in_covariate_packet")
    for obs, target in targets.items():
        c = cov.get(obs)
        if set(target) != TARGET_PACKET_FIELDS:
            raise ValueError(f"heldout_target_packet_fields_mismatch:{obs}")
        if c is None or any(target.get(k) != c.get(k) for k in ("record_index", "source_listing_id", "property_cluster_id")):
            raise ValueError(f"heldout_identity_join_mismatch:{obs}")
        if target.get("record_index") != c.get("record_index"):
            raise ValueError(f"heldout_record_index_mismatch:{obs}")
        if target.get("partition") != partition[obs] or target.get("target_origin") != "historical_source_record":
            raise ValueError(f"heldout_origin_or_partition_mismatch:{obs}")
        if target.get("source_json_path") != f"modeling_dataset.json#/records/{target['record_index']}":
            raise ValueError(f"heldout_source_path_mismatch:{obs}")
        if not isinstance(target.get("source_record_sha256"), str) or len(target["source_record_sha256"]) != 64 or any(c not in "0123456789abcdef" for c in target["source_record_sha256"]):
            raise ValueError(f"heldout_source_span_hash_missing:{obs}")
        if (not isinstance(target.get("source_byte_start"), int) or not isinstance(target.get("source_byte_end"), int)
                or isinstance(target.get("source_byte_start"), bool) or isinstance(target.get("source_byte_end"), bool)
                or target["source_byte_start"] >= target["source_byte_end"]):
            raise ValueError(f"heldout_source_span_invalid:{obs}")
        if not isinstance(target.get("field_coverage"), dict) or set(target["field_coverage"]) != TARGET_COVERAGE_FIELDS:
            raise ValueError(f"heldout_field_coverage_missing_or_mismatched:{obs}")
        if any(v not in {"PRESENT", "NOT_PRESENT"} for v in target["field_coverage"].values()):
            raise ValueError(f"heldout_field_coverage_status_invalid:{obs}")
        if target.get("evidence_fields") != sorted(target.get("evidence_spans", {})):
            raise ValueError(f"heldout_evidence_span_keys_mismatch:{obs}")
        for span in target.get("evidence_spans", {}).values():
            if (not isinstance(span, dict) or set(span) != {"byte_start", "byte_end", "slice_sha256"}
                    or not isinstance(span.get("byte_start"), int) or not isinstance(span.get("byte_end"), int)
                    or span["byte_start"] >= span["byte_end"] or span["byte_start"] < target["source_byte_start"]
                    or span["byte_end"] > target["source_byte_end"] or not isinstance(span.get("slice_sha256"), str)
                    or len(span["slice_sha256"]) != 64):
                raise ValueError(f"heldout_evidence_span_invalid:{obs}")
        for key in ("unit_tuple_evidence",):
            if target.get(key) is not None and (not isinstance(target[key], str) or len(target[key]) > 4096):
                raise ValueError(f"heldout_evidence_bound_invalid:{obs}:{key}")
        for key in ("source_asking_price_vnd", "semantic_review_confidence", "unit_tuple_price_vnd", "unit_tuple_area_m2", "unit_tuple_source_row"):
            value = target.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"heldout_numeric_domain_invalid:{obs}:{key}")
    for row in baseline_rows:
        if set(row) != BASELINE_PACKET_FIELDS or row.get("partition") != "validation":
            raise ValueError("sealed_validation_baseline_packet_fields_mismatch")
        if row.get("baseline_source_sha256") != freeze.get("baseline_validation_source_sha256"):
            raise ValueError("sealed_validation_baseline_row_source_pin_mismatch")
        if row.get("baseline_source_path") != "mentor_submission/avm_research_v1/data/upstream/core_train_validation.json":
            raise ValueError("sealed_validation_baseline_source_path_mismatch")
        coverage = row.get("field_coverage")
        if (not isinstance(coverage, dict) or set(coverage) != {"asking_price_vnd", "area_m2"}
                or any(v not in {"PRESENT", "NOT_PRESENT"} for v in coverage.values())):
            raise ValueError("sealed_validation_baseline_field_coverage_invalid")
        for key in ("baseline_asking_price_vnd", "baseline_area_m2"):
            value = row.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"sealed_baseline_numeric_domain_invalid:{key}")

    flags: list[dict[str, Any]] = []
    ppsqm_by_city: dict[str, list[tuple[str, float]]] = defaultdict(list)
    patterns: Counter[str] = Counter()
    listing_groups: dict[str, list[str]] = defaultdict(list)
    cluster_groups: dict[str, list[str]] = defaultdict(list)
    same_unit_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for obs in direct:
        c = cov[obs]
        row = dict(c); row["heldout_masked"] = False
        if not c.get("source_listing_id"):
            rules._add_flag(flags, row, "LISTING_ID_MISSING", "WARNING", details={"field": "source_listing_id"})
        if not c.get("property_cluster_id"):
            rules._add_flag(flags, row, "PROPERTY_CLUSTER_ID_MISSING", "WARNING", details={"field": "property_cluster_id"})
        if c.get("source_listing_id"):
            listing_groups[str(c["source_listing_id"])].append(obs)
        if c.get("property_cluster_id"):
            cluster_groups[str(c["property_cluster_id"])].append(obs)
    for group_type, groups, rule_id in (("listing", listing_groups, "LISTING_IDENTITY_METADATA_INCONSISTENT"),
                                        ("cluster", cluster_groups, "CLUSTER_IDENTITY_METADATA_INCONSISTENT")):
        for group_id, members in groups.items():
            conflicts = {field: sorted({str(cov[o][field]) for o in members if cov[o].get(field) not in (None, "")})
                         for field in ("city", "project_id")}
            conflicts = {field: vals for field, vals in conflicts.items() if len(vals) > 1}
            if conflicts:
                for obs in members:
                    row = dict(cov[obs]); row["heldout_masked"] = False
                    rules._add_flag(flags, row, rule_id, "REVIEW", details={"group_type": group_type, "group_id": group_id, "conflicts": conflicts})
    for obs in sorted(direct):
        original = cov[obs]
        row = dict(original)
        # The reviewed source-QA authorization explicitly opens these direct IDs.
        row["heldout_masked"] = False
        target = targets[obs]
        area = rules._number(row.get("area_m2"))
        price = rules._number(target.get("source_asking_price_vnd"))
        tuple_area = rules._number(target.get("unit_tuple_area_m2"))
        tuple_price = rules._number(target.get("unit_tuple_price_vnd"))
        if area is None or area <= 0:
            rules._add_flag(flags, row, "AREA_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="source", details={"field": "area_m2"}, source_confirmation_needed=True)
        elif area < 10 or area > 500:
            rules._add_flag(flags, row, "AREA_OUTSIDE_PREDECLARED_RANGE_REVIEW", "WARNING", details={"area_m2": area, "thresholds_m2": [10, 500]})
        beds, baths = rules._number(row.get("bedrooms")), rules._number(row.get("bathrooms"))
        if beds is not None and (beds == 0 or beds > 5):
            rules._add_flag(flags, row, "BEDROOMS_IMPLAUSIBLE_REVIEW", "WARNING", details={"bedrooms": beds, "preexisting_threshold": "==0 or >5"})
        if baths is not None and baths > 5:
            rules._add_flag(flags, row, "BATHROOMS_IMPLAUSIBLE_REVIEW", "WARNING", details={"bathrooms": baths, "preexisting_threshold": ">5"})
        if price is None or price <= 0:
            rules._add_flag(flags, row, "PRICE_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="source", details={"field": "source_asking_price_vnd"}, source_confirmation_needed=True)
        if tuple_area is not None and (tuple_area <= 0):
            rules._add_flag(flags, row, "AREA_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="source", details={"field": "unit_tuple_area_m2"}, source_confirmation_needed=True)
        if tuple_price is not None and tuple_price <= 0:
            rules._add_flag(flags, row, "PRICE_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="source", details={"field": "unit_tuple_price_vnd"}, source_confirmation_needed=True)
        if price is not None and price > 0 and tuple_price is not None and abs(tuple_price-price) > max(1.0, abs(price)*.01):
            rules._add_flag(flags, row, "SOURCE_TARGET_FIELD_CONFLICT_REVIEW", "REVIEW", target_version="source_pair", details={"relative_difference": abs(tuple_price-price)/max(abs(price), 1), "binding_status": "UNAVAILABLE"}, source_confirmation_needed=True)
            rules._add_flag(flags, row, "PRICE_PAIR_SOURCE_DISAGREEMENT", "REVIEW", target_version="source", details={"tuple_price_vnd": tuple_price, "primary_price_vnd": price, "binding_status": "UNAVAILABLE"}, source_confirmation_needed=True)
        if tuple_area is not None and area is not None and area > 0 and abs(tuple_area-area) > max(.75, area*.01):
            rules._add_flag(flags, row, "AREA_PAIR_SOURCE_DISAGREEMENT", "REVIEW", target_version="source", details={"tuple_area_m2": tuple_area, "primary_area_m2": area, "binding_status": "UNAVAILABLE"}, source_confirmation_needed=True)
        if target.get("evidence_oversized_fields"):
            rules._add_flag(flags, row, "SOURCE_EVIDENCE_SPAN_OVERSIZED_REVIEW", "REVIEW", target_version="source", details={"field_paths": target["evidence_oversized_fields"], "omitted_character_count": target.get("evidence_truncated_char_count")}, source_confirmation_needed=True)
        for field in ("provenance_raw_parser_version", "provenance_raw_snapshot_path", "source_path", "source_sha256"):
            if not original.get(field):
                rules._add_flag(flags, row, "PROVENANCE_MISSING", "WARNING", details={"field": field})
        adverse = []
        for field in ("semantic_review_label", "avm_eligibility", "quality_eligibility", "identity_eligibility", "quality_reason", "price_quality", "price_outlier_reason"):
            value = target.get(field)
            for code in value if isinstance(value, list) else [value]:
                if ((field == "semantic_review_label" and code == "multi_unit")
                    or (field in {"avm_eligibility", "quality_eligibility", "identity_eligibility"} and code == "quarantine")
                    or (field == "price_quality" and code in {"suspicious", "misparsed"})
                    or (field in {"quality_reason", "price_outlier_reason"} and code in ADVERSE_REASON_CODES)):
                    adverse.append({"field": field, "code": code})
        if adverse:
            rules._add_flag(flags, row, "LEGACY_ADVERSE_CODE_REVIEW", "REVIEW", target_version="source", details={"adverse_codes": adverse}, source_confirmation_needed=True)
        if price is not None and price > 0 and area is not None and area > 0:
            ppsqm = price / area
            ppsqm_by_city[str(row.get("city") or "UNKNOWN")].append((obs, ppsqm))
            if ppsqm < 1_000_000 or ppsqm >= 500_000_000:
                rules._add_flag(flags, row, "PRICE_PER_SQM_EXTREME_REVIEW", "REVIEW", target_version="source", details={"price_per_sqm_vnd": ppsqm})
        if tuple_price is not None and tuple_price > 0 and tuple_area is not None and tuple_area > 0:
            tuple_ppsqm = tuple_price / tuple_area
            if tuple_ppsqm < 1_000_000 or tuple_ppsqm >= 500_000_000:
                rules._add_flag(flags, row, "PRICE_PER_SQM_EXTREME_REVIEW", "REVIEW", target_version="unit_tuple", details={"price_per_sqm_vnd": tuple_ppsqm})
        rules._target_scope_markers(target, flags, row, "source", patterns)
        unit_row = target.get("unit_tuple_source_row")
        if unit_row is not None and original.get("source_listing_id"):
            same_unit_groups[(str(original["source_listing_id"]), str(unit_row))].append(obs)

    for (listing_id, unit_key), members in same_unit_groups.items():
        tuples = {(targets[o].get("source_asking_price_vnd"), targets[o].get("unit_tuple_price_vnd"), targets[o].get("unit_tuple_area_m2")) for o in members}
        if len(members) > 1 and len(tuples) > 1:
            for obs in members:
                row = dict(cov[obs]); row["heldout_masked"] = False
                rules._add_flag(flags, row, "DUPLICATE_LISTING_UNIT_PRICE_CONFLICT", "REVIEW", target_version="source", details={"unit_binding": unit_key, "listing_id": listing_id, "member_count": len(members)}, source_confirmation_needed=True)

    robust = {}
    for city, values in ppsqm_by_city.items():
        logs = [math.log10(v) for _, v in values if v > 0]
        if len(logs) < 30:
            continue
        median = statistics.median(logs)
        mad = statistics.median(abs(v-median) for v in logs)
        if mad <= 0:
            continue
        robust[city] = {"support": len(logs), "median_log10": median, "mad_log10": mad}
        for obs, value in values:
            z = .6745*(math.log10(value)-median)/mad
            if abs(z) >= 5:
                row = dict(cov[obs]); row["heldout_masked"] = False
                rules._add_flag(flags, row, "CITY_ROBUST_PRICE_PER_SQM_REVIEW", "REVIEW", target_version="source", details={"robust_log10_z": z, "city_support": len(logs)})

    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for flag in flags:
        by_id[str(flag["observation_id"])].append(flag)
    ledger = []
    for obs in sorted(direct):
        row_flags = by_id.get(obs, [])
        needs_confirmation = any(f["source_confirmation_needed"] for f in row_flags)
        status = ("NOT_FLAGGED" if not row_flags else
                  "FLAGGED_PENDING_SOURCE_CONFIRMATION" if needs_confirmation else
                  "STRUCTURAL_WARNING_ONLY")
        target = targets[obs]
        baseline = baselines.get(obs)
        comparison = None
        if baseline is not None:
            source_price, old_price = target.get("source_asking_price_vnd"), baseline.get("baseline_asking_price_vnd")
            source_area, old_area = cov[obs].get("area_m2"), baseline.get("baseline_area_m2")
            comparison = {
                "baseline_source_path": baseline.get("baseline_source_path"),
                "baseline_source_sha256": baseline.get("baseline_source_sha256"),
                "baseline_asking_price_vnd": old_price,
                "source_asking_price_vnd": source_price,
                "asking_price_comparison": "UNAVAILABLE" if source_price is None or old_price is None else "MATCH" if source_price == old_price else "DIFFERS",
                "baseline_area_m2": old_area,
                "source_area_m2": source_area,
                "area_comparison": "UNAVAILABLE" if source_area is None or old_area is None else "MATCH" if source_area == old_area else "DIFFERS",
            }
        ledger.append({"observation_id": obs, "partition": partition[obs], "target_origin": "historical_source_record",
                       "verdict": None, "status": status, "flag_count": len(row_flags),
                       "flag_ids": sorted({f["rule_id"] for f in row_flags}),
                       "source_confirmation_needed": needs_confirmation,
                       "source_asking_price_vnd": target.get("source_asking_price_vnd"),
                       "source_area_m2": cov[obs].get("area_m2"),
                       "sealed_baseline_comparison": comparison,
                       "flags": row_flags if row_flags else [],
                       "historical_test_label_status": "NO_PRIOR_SEALED_TEST_TARGET_FOUND" if partition[obs] == "test" else None})
    out_dir.mkdir(parents=True, exist_ok=False)
    ledger_path = out_dir / "heldout_source_qa_ledger_v1.jsonl"
    queue_path = out_dir / "heldout_source_qa_queue_v1.jsonl"
    for path, rows in ((ledger_path, ledger), (queue_path, [r for r in ledger if r["flag_count"]])):
        tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
        with tmp.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n")
        tmp.replace(path)
    summary = {"schema_version": SCHEMA, "status": "PASS_SOURCE_SCREENING_ONLY", "source_sha256": SOURCE_SHA256,
               "partition_contract_sha256": sha(CONTRACT), "rule_registry_sha256": sha(RULE_REGISTRY),
               "rule_freeze_sha256": sha(rule_freeze), "evaluator_code_sha256": sha(Path(__file__)),
               "target_packet_sha256": sha(target_packet), "target_receipt_sha256": sha(target_receipt),
               "target_review_sha256": sha(target_review), "source_rows": 2191, "validation_rows": 949, "test_rows": 1242,
               "validation_baseline_packet_sha256": sha(validation_baseline_packet),
               "validation_baseline_receipt_sha256": sha(validation_baseline_receipt),
               "validation_ids_sha256": id_hash(validation), "test_ids_sha256": id_hash(test),
               "flag_events": len(flags), "flagged_rows": sum(bool(r["flag_count"]) for r in ledger),
               "unflagged_rows": sum(not r["flag_count"] for r in ledger),
               "source_confirmation_rows": sum(r["source_confirmation_needed"] for r in ledger),
               "flag_counts": dict(sorted(Counter(f["rule_id"] for f in flags).items())),
               "pattern_counts": dict(sorted(patterns.items())), "city_robust_support": robust,
               "model_or_performance_computed": False, "verdicts_assigned": False,
               "ledger_path": ledger_path.relative_to(ROOT).as_posix(), "ledger_sha256": sha(ledger_path),
               "queue_path": queue_path.relative_to(ROOT).as_posix(), "queue_sha256": sha(queue_path)}
    summary_path = out_dir / "heldout_source_qa_summary_v1.json"
    tmp = summary_path.with_name(summary_path.name+".tmp."+uuid.uuid4().hex)
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    tmp.replace(summary_path)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("covariate-packet", "covariate-receipt", "covariate-review", "target-packet", "target-receipt", "target-review", "validation-baseline-packet", "validation-baseline-receipt", "rule-freeze", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(covariate_packet=args.covariate_packet, covariate_receipt=args.covariate_receipt,
                         covariate_review=args.covariate_review, target_packet=args.target_packet,
                         target_receipt=args.target_receipt, target_review=args.target_review,
                         validation_baseline_packet=args.validation_baseline_packet,
                         validation_baseline_receipt=args.validation_baseline_receipt,
                         rule_freeze=args.rule_freeze, out_dir=args.out_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
