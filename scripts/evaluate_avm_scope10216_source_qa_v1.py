"""Run one frozen deterministic QA pass over the exact 10,216 action IDs.

All verdicts remain null in this pass. It screens source evidence and current
version values using the pinned Stage1 rule helpers and approved source packets.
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
import qa_ruleset_freeze as freeze_validator

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"
CONTRACT = ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"
RULE_REGISTRY = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/integrity_audit_stage1_full_population_attempt_002/rule_registry.json"
SOURCE_ADJUDICATOR = ROOT / "scripts/adjudicate_flagged_source_records_v1.py"
SOURCE_PARSER = ROOT / "src/avm/parsing/batdongsan.py"
BASELINE_SOURCE_SHA = "ae15338180021bb444371a67ceafed958e5836553927db2396f247bfb9eebbbd"
SCHEMA = "avm.full-population-qa.scope10216-source-qa.v1"
ADVERSE_CODES = {"missing_or_non_positive_total_price", "extreme_derived_price_per_m2",
                 "combined_apartment_area_is_not_single_unit_area", "listing_semantics_quarantined",
                 "land_listing_area_is_not_apartment_area"}
TARGET_ALLOWED = {
    "record_index", "observation_id", "source_listing_id", "property_cluster_id", "partition", "target_origin",
    "current_population_group", "selected_for_development", "current_status", "applied_correction_history",
    "current_asking_price_vnd", "current_area_m2", "source_asking_price_vnd", "semantic_review_confidence",
    "unit_tuple_price_vnd", "unit_tuple_area_m2", "unit_tuple_source_row", "unit_tuple_extraction_method",
    "unit_tuple_evidence", "price_quality", "target_quality", "price_outlier_reason", "semantic_review_label",
    "semantic_rule", "avm_eligibility", "quality_eligibility", "identity_eligibility", "quality_reason",
    "evidence_oversized_fields", "evidence_truncated_char_count", "source_json_path", "source_byte_start",
    "source_byte_end", "source_record_sha256", "evidence_fields", "evidence_spans", "field_coverage",
    "scope_membership", "current_target_status", "historical_test_label_status",
}
BASELINE_FIELDS = {"observation_id", "partition", "baseline_source_path", "baseline_source_sha256",
                   "baseline_record_index", "baseline_asking_price_vnd", "baseline_area_m2", "field_coverage"}
TARGET_COVERAGE = {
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
    result = []
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            row = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            if not isinstance(row, dict):
                raise ValueError(f"packet_row_not_object:{n}")
            result.append(row)
    return result


def id_hash(ids: set[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode("utf-8")).hexdigest()


def run(*, covariate_packet: Path, covariate_receipt: Path, covariate_review: Path,
        scope_manifest: Path, current_overlay: Path, current_overlay_receipt: Path,
        current_overlay_review: Path, target_packet: Path, target_receipt: Path,
        target_review: Path, validation_baseline_packet: Path,
        validation_baseline_receipt: Path, rule_freeze: Path, out_dir: Path) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"refusing_to_overwrite:{out_dir}")
    freeze = freeze_validator.validate_freeze(rule_freeze)
    if (freeze.get("source_sha256") != SOURCE_SHA256
            or freeze.get("partition_contract_sha256") != sha(CONTRACT)
            or freeze.get("rule_registry_sha256") != sha(RULE_REGISTRY)
            or freeze.get("source_adjudicator_sha256") != sha(SOURCE_ADJUDICATOR)
            or freeze.get("source_parser_sha256") != sha(SOURCE_PARSER)):
        raise ValueError("frozen_ruleset_not_bound_to_exact_codes_and_inputs")
    target_hash = sha(target_packet)
    target_review_json = read_json(target_review)
    target_receipt_json = read_json(target_receipt)
    cov_receipt_json = read_json(covariate_receipt)
    cov_review_json = read_json(covariate_review)
    overlay_receipt_json = read_json(current_overlay_receipt)
    overlay_review_json = read_json(current_overlay_review)
    baseline_receipt_json = read_json(validation_baseline_receipt)
    expected_producer = freeze.get("target_evidence_producer_sha256")
    if (target_review_json.get("status") != "PASS_SCOPE10216_TARGET_PACKET"
            or target_review_json.get("packet_sha256") != target_hash
            or target_review_json.get("producer_sha256") != expected_producer
            or target_receipt_json.get("status") != "PASS"
            or target_receipt_json.get("output_packet_sha256") != target_hash
            or target_receipt_json.get("producer_code_sha256") != expected_producer
            or target_receipt_json.get("source_sha256") != SOURCE_SHA256
            or target_receipt_json.get("partition_contract_sha256") != sha(CONTRACT)
            or target_receipt_json.get("rule_freeze_manifest_sha256") != sha(rule_freeze)
            or target_receipt_json.get("permitted_record_count") != 10216
            or target_receipt_json.get("protected_alias_record_count") != 5
            or target_receipt_json.get("outside_scope_target_decode_count") != 0
            or target_receipt_json.get("protected_financial_value_decode_count") != 0):
        raise ValueError("scope10216_target_packet_review_or_receipt_not_pass")
    if (cov_receipt_json.get("status") != "PASS" or cov_receipt_json.get("phase") != "COVARIATE_ONLY"
            or cov_receipt_json.get("inventory_sha256") != sha(covariate_packet)
            or cov_receipt_json.get("source_sha256") != SOURCE_SHA256
            or cov_receipt_json.get("all_target_decode_count") != 0
            or cov_receipt_json.get("all_free_text_or_evidence_decode_count") != 0
            or cov_review_json.get("status") != "PASS"
            or cov_review_json.get("pins", {}).get("covariate_inventory_sha256") != sha(covariate_packet)):
        raise ValueError("covariate_packet_not_reviewed_target_free")
    overlay_path_hash = sha(current_overlay)
    if (overlay_receipt_json.get("overlay_sha256") != overlay_path_hash
            or overlay_review_json.get("status") != "PASS_TARGET_FREE_IDENTITY_AND_MEMBERSHIP_ONLY"
            or overlay_review_json.get("overlay_sha256") != overlay_path_hash
            or overlay_review_json.get("receipt_sha256") != sha(current_overlay_receipt)):
        raise ValueError("current_overlay_review_not_pass")
    if (baseline_receipt_json.get("status") != "PASS"
            or baseline_receipt_json.get("phase") != "HELDOUT_VALIDATION_SEALED_BASELINE_GENERATION"
            or baseline_receipt_json.get("output_packet_sha256") != sha(validation_baseline_packet)
            or baseline_receipt_json.get("baseline_source_sha256") != BASELINE_SOURCE_SHA
            or baseline_receipt_json.get("partition_contract_sha256") != sha(CONTRACT)
            or baseline_receipt_json.get("test_targets_decoded") != 0):
        raise ValueError("validation_baseline_not_pass")

    contract_json = read_json(CONTRACT)
    partitions: dict[str, str] = {}
    for item in contract_json.get("records", []):
        obs, part = item.get("observation_id"), item.get("partition")
        if not isinstance(obs, str) or part not in {"train", "validation", "test"} or obs in partitions:
            raise ValueError("partition_contract_duplicate_or_invalid_identity")
        partitions[obs] = part
    heldout_ids = {obs for obs, p in partitions.items() if p in {"validation", "test"}}
    val_ids = {obs for obs, p in partitions.items() if p == "validation"}
    test_ids = {obs for obs, p in partitions.items() if p == "test"}
    if len(heldout_ids) != 2191 or len(val_ids) != 949 or len(test_ids) != 1242:
        raise ValueError("direct_partition_count_mismatch")

    cov_rows = read_jsonl(covariate_packet)
    if len(cov_rows) != 11495 or any(set(r) != rules.COVARIATE_ROW_KEYS for r in cov_rows):
        raise ValueError("covariate_packet_row_count_or_allowlist_mismatch")
    cov_by_obs: dict[str, dict[str, Any]] = {}
    cov_by_index: dict[int, dict[str, Any]] = {}
    for row in cov_rows:
        obs, idx = row.get("observation_id"), row.get("record_index")
        if not isinstance(obs, str) or obs in cov_by_obs or not isinstance(idx, int) or isinstance(idx, bool) or idx in cov_by_index:
            raise ValueError("covariate_identity_or_record_index_duplicate")
        if row.get("source_sha256") != SOURCE_SHA256:
            raise ValueError("covariate_source_hash_mismatch")
        cov_by_obs[obs] = row; cov_by_index[idx] = row

    scope = read_json(scope_manifest)
    if scope.get("source_sha256") != SOURCE_SHA256 or scope.get("partition_contract_sha256") != sha(CONTRACT):
        raise ValueError("scope_manifest_hash_mismatch")
    protected_direct = set(scope.get("protected_observation_ids", []))
    if protected_direct != heldout_ids:
        raise ValueError("scope_manifest_direct_partition_set_mismatch")
    overlay_rows = read_jsonl(current_overlay)
    overlay: dict[str, dict[str, Any]] = {}
    overlay_allowed = {"observation_id", "source_match", "protected", "overlay_sources", "current_population_group",
                       "selected_for_development", "fold_id", "current_status", "prior_population_group",
                       "prior_modeling_group", "prior_decision", "prior_disposition", "quarantine_status",
                       "quarantine_source_listing_id", "quarantine_source_snapshot_sha256", "applied_correction_history"}
    for row in overlay_rows:
        obs = row.get("observation_id")
        if not isinstance(obs, str) or obs in overlay or set(row) - overlay_allowed:
            raise ValueError("overlay_allowlist_or_identity_mismatch")
        if row.get("source_match") is not True or row.get("protected") is not False:
            raise ValueError("overlay_source_identity_not_verified")
        overlay[obs] = row
    current_ids = {obs for obs, row in overlay.items()
                   if row.get("selected_for_development") is True
                   or (row.get("selected_for_development") is False and row.get("current_population_group") == "new_clean")}
    if len(current_ids) != 8025 or current_ids & heldout_ids:
        raise ValueError("current_membership_scope_invalid")
    action_ids = current_ids | heldout_ids
    if len(action_ids) != 10216 or id_hash(action_ids) != freeze.get("final_scope_observation_ids_sha256"):
        raise ValueError("final_scope_id_set_mismatch")
    masked = {obs for obs, row in cov_by_obs.items() if row.get("heldout_masked") is True}
    if len(masked) != 2196 or heldout_ids - masked or len(masked - heldout_ids) != 5:
        raise ValueError("protected_mask_direct_and_alias_scope_mismatch")
    if any(cov_by_obs[obs].get("heldout_masked") is not False for obs in current_ids):
        raise ValueError("current_id_is_protected")

    target_rows = read_jsonl(target_packet)
    targets = {r.get("observation_id"): r for r in target_rows}
    if len(targets) != len(target_rows) or set(targets) != action_ids:
        raise ValueError("target_packet_scope_identity_set_mismatch")
    for row in target_rows:
        obs = row["observation_id"]
        if set(row) - TARGET_ALLOWED:
            raise ValueError(f"target_packet_unknown_fields:{obs}")
        c = cov_by_obs.get(obs)
        if c is None or any(row.get(k) != c.get(k) for k in ("record_index", "source_listing_id", "property_cluster_id")):
            raise ValueError(f"target_covariate_identity_join_mismatch:{obs}")
        if row.get("source_json_path") != f"modeling_dataset.json#/records/{c['record_index']}":
            raise ValueError(f"target_source_path_not_canonical:{obs}")
        if (row.get("target_origin") != "historical_source_record"
                or row.get("scope_membership") != ("CURRENT" if obs in current_ids else "HELDOUT_" + partitions[obs].upper())):
            raise ValueError(f"target_source_origin_or_scope_mismatch:{obs}")
        if not isinstance(row.get("field_coverage"), dict) or set(row["field_coverage"]) != set(heldout_base.FIELD_ALLOWLIST):
            raise ValueError(f"target_field_coverage_invalid:{obs}")
        for key in ("source_asking_price_vnd", "current_asking_price_vnd", "current_area_m2", "semantic_review_confidence",
                    "unit_tuple_price_vnd", "unit_tuple_area_m2", "unit_tuple_source_row"):
            v = row.get(key)
            if v is not None and (type(v) not in (int, float) or not math.isfinite(v)):
                raise ValueError(f"target_numeric_domain_invalid:{obs}:{key}")
        if row.get("unit_tuple_evidence") is not None and (not isinstance(row["unit_tuple_evidence"], str) or len(row["unit_tuple_evidence"]) > 4096):
            raise ValueError(f"target_evidence_bound_invalid:{obs}")
        if obs in current_ids and (row.get("current_population_group") != overlay[obs].get("current_population_group")
                                   or row.get("selected_for_development") != overlay[obs].get("selected_for_development")
                                   or row.get("current_status") != overlay[obs].get("current_status")
                                   or row.get("applied_correction_history") != overlay[obs].get("applied_correction_history")):
            raise ValueError(f"current_overlay_join_mismatch:{obs}")
        if obs in heldout_ids and cov_by_obs[obs].get("heldout_masked") is not True:
            raise ValueError(f"heldout_target_row_not_protected_in_source_mask:{obs}")

    baseline_rows = read_jsonl(validation_baseline_packet)
    baseline = {r.get("observation_id"): r for r in baseline_rows}
    baseline_indices = [r.get("baseline_record_index") for r in baseline_rows]
    if set(baseline) != val_ids or len(baseline) != 949 or any(not isinstance(i, int) or isinstance(i, bool) for i in baseline_indices) or len(set(baseline_indices)) != 949:
        raise ValueError("validation_baseline_id_or_index_coverage_invalid")
    for row in baseline_rows:
        if set(row) != BASELINE_FIELDS or row.get("partition") != "validation" or row.get("baseline_source_sha256") != BASELINE_SOURCE_SHA:
            raise ValueError("validation_baseline_row_schema_or_source_mismatch")

    flag_rows: list[dict[str, Any]] = []
    token_counts: Counter[str] = Counter()
    ppsqm_city: dict[str, dict[str, list[tuple[str, float]]]] = {"source": defaultdict(list), "current": defaultdict(list)}
    same_unit: dict[tuple[str, str], list[str]] = defaultdict(list)
    groups_by_key: dict[str, dict[str, list[str]]] = {"listing": defaultdict(list), "cluster": defaultdict(list)}
    for obs in action_ids:
        c = cov_by_obs[obs]
        row = dict(c); row["heldout_masked"] = False
        if not c.get("source_listing_id"):
            rules._add_flag(flag_rows, row, "LISTING_ID_MISSING", "WARNING", details={"field": "source_listing_id"})
        if not c.get("property_cluster_id"):
            rules._add_flag(flag_rows, row, "PROPERTY_CLUSTER_ID_MISSING", "WARNING", details={"field": "property_cluster_id"})
        if c.get("source_listing_id"):
            groups_by_key["listing"][str(c["source_listing_id"])].append(obs)
        if c.get("property_cluster_id"):
            groups_by_key["cluster"][str(c["property_cluster_id"])].append(obs)
        area = rules._number(c.get("area_m2"))
        bedrooms, bathrooms = rules._number(c.get("bedrooms")), rules._number(c.get("bathrooms"))
        if area is None or area <= 0:
            rules._add_flag(flag_rows, row, "AREA_NUMERIC_OR_UNIT_INVALID", "ERROR", details={"field": "area_m2"}, source_confirmation_needed=True)
        elif area < 10 or area > 500:
            rules._add_flag(flag_rows, row, "AREA_OUTSIDE_PREDECLARED_RANGE_REVIEW", "WARNING", details={"area_m2": area, "thresholds_m2": [10, 500]})
        if bedrooms is not None and (bedrooms == 0 or bedrooms > 5):
            rules._add_flag(flag_rows, row, "BEDROOMS_IMPLAUSIBLE_REVIEW", "WARNING", details={"bedrooms": bedrooms, "preexisting_threshold": "==0 or >5"})
        if bathrooms is not None and bathrooms > 5:
            rules._add_flag(flag_rows, row, "BATHROOMS_IMPLAUSIBLE_REVIEW", "WARNING", details={"bathrooms": bathrooms, "preexisting_threshold": ">5"})
        for field in ("provenance_raw_parser_version", "provenance_raw_snapshot_path", "source_path", "source_sha256"):
            if not c.get(field):
                rules._add_flag(flag_rows, row, "PROVENANCE_MISSING", "WARNING", details={"field": field})
        target = targets[obs]
        source_price = rules._number(target.get("source_asking_price_vnd"))
        current_price = rules._number(target.get("current_asking_price_vnd"))
        tuple_price = rules._number(target.get("unit_tuple_price_vnd"))
        tuple_area = rules._number(target.get("unit_tuple_area_m2"))
        current_area = rules._number(target.get("current_area_m2"))
        is_current = obs in current_ids
        if source_price is None or source_price <= 0:
            rules._add_flag(flag_rows, row, "PRICE_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="source", details={"field": "source_asking_price_vnd"}, source_confirmation_needed=True)
        if is_current and (current_price is None or current_price <= 0):
            rules._add_flag(flag_rows, row, "PRICE_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="current", details={"field": "current_asking_price_vnd"}, source_confirmation_needed=True)
        if is_current and (current_area is None or current_area <= 0):
            rules._add_flag(flag_rows, row, "AREA_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="current", details={"field": "current_area_m2"}, source_confirmation_needed=True)
        if tuple_area is not None and tuple_area <= 0:
            rules._add_flag(flag_rows, row, "AREA_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="source", details={"field": "unit_tuple_area_m2"}, source_confirmation_needed=True)
        if tuple_price is not None and tuple_price <= 0:
            rules._add_flag(flag_rows, row, "PRICE_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="source", details={"field": "unit_tuple_price_vnd"}, source_confirmation_needed=True)
        if source_price and tuple_price and source_price > 0 and abs(tuple_price-source_price) > max(1.0, abs(source_price)*.01):
            details = {"relative_difference": abs(tuple_price-source_price)/abs(source_price), "binding_status": "UNAVAILABLE"}
            rules._add_flag(flag_rows, row, "SOURCE_TARGET_FIELD_CONFLICT_REVIEW", "REVIEW", target_version="source_pair", details=details, source_confirmation_needed=True)
            rules._add_flag(flag_rows, row, "PRICE_PAIR_SOURCE_DISAGREEMENT", "REVIEW", target_version="source", details={"tuple_price_vnd": tuple_price, "primary_price_vnd": source_price, "binding_status": "UNAVAILABLE"}, source_confirmation_needed=True)
        if tuple_area is not None and area is not None and area > 0 and abs(tuple_area-area) > max(.75, area*.01):
            rules._add_flag(flag_rows, row, "AREA_PAIR_SOURCE_DISAGREEMENT", "REVIEW", target_version="source", details={"tuple_area_m2": tuple_area, "primary_area_m2": area, "binding_status": "UNAVAILABLE"}, source_confirmation_needed=True)
        if target.get("evidence_oversized_fields"):
            rules._add_flag(flag_rows, row, "SOURCE_EVIDENCE_SPAN_OVERSIZED_REVIEW", "REVIEW", target_version="source", details={"field_paths": target["evidence_oversized_fields"], "omitted_character_count": target.get("evidence_truncated_char_count")}, source_confirmation_needed=True)
        adverse = []
        for field in ("semantic_review_label", "avm_eligibility", "quality_eligibility", "identity_eligibility", "quality_reason", "price_quality", "price_outlier_reason"):
            value = target.get(field)
            for code in value if isinstance(value, list) else [value]:
                if ((field == "semantic_review_label" and code == "multi_unit")
                    or (field in {"avm_eligibility", "quality_eligibility", "identity_eligibility"} and code == "quarantine")
                    or (field == "price_quality" and code in {"suspicious", "misparsed"})
                    or (field in {"quality_reason", "price_outlier_reason"} and code in ADVERSE_CODES)):
                    adverse.append({"field": field, "code": code})
        if adverse:
            rules._add_flag(flag_rows, row, "LEGACY_ADVERSE_CODE_REVIEW", "REVIEW", target_version="source", details={"adverse_codes": adverse}, source_confirmation_needed=True)
        for version, price, denominator in (("source", source_price, area), ("current", current_price, current_area)):
            if price is not None and price > 0 and denominator is not None and denominator > 0:
                ppsqm = price / denominator
                ppsqm_city[version][str(c.get("city") or "UNKNOWN")].append((obs, ppsqm))
                if ppsqm < 1_000_000 or ppsqm >= 500_000_000:
                    rules._add_flag(flag_rows, row, "PRICE_PER_SQM_EXTREME_REVIEW", "REVIEW", target_version=version, details={"price_per_sqm_vnd": ppsqm})
        if tuple_price is not None and tuple_area is not None and tuple_price > 0 and tuple_area > 0:
            tuple_ppsqm = tuple_price / tuple_area
            if tuple_ppsqm < 1_000_000 or tuple_ppsqm >= 500_000_000:
                rules._add_flag(flag_rows, row, "PRICE_PER_SQM_EXTREME_REVIEW", "REVIEW", target_version="unit_tuple", details={"price_per_sqm_vnd": tuple_ppsqm})
        if is_current and current_area is not None and area is not None and area > 0 and abs(current_area-area) > max(.75, area*.01):
            rules._add_flag(flag_rows, row, "CURRENT_SOURCE_VERSION_AREA_DIFFERS", "REVIEW", target_version="cross_version", details={"historical_area_m2": area, "current_area_m2": current_area})
        history = target.get("applied_correction_history") or []
        if is_current and source_price is not None and current_price is not None and source_price > 0 and current_price > 0 and abs(source_price-current_price) > max(1.0, abs(source_price)*.01) and not history:
            rules._add_flag(flag_rows, row, "CURRENT_SOURCE_VERSION_TARGET_DIFFERS", "REVIEW", target_version="cross_version", details={"relative_difference": abs(source_price-current_price)/abs(source_price), "prior_correction_status": "NOT_ADJUDICATED", "new_error_claimed": False}, source_confirmation_needed=True)
        if target.get("unit_tuple_source_row") is not None and c.get("source_listing_id"):
            same_unit[(str(c["source_listing_id"]), str(target["unit_tuple_source_row"]))].append(obs)
        rules._target_scope_markers(target, flag_rows, row, "source", token_counts)

    for group_name, groups, rule_id in (("listing", groups_by_key["listing"], "LISTING_IDENTITY_METADATA_INCONSISTENT"),
                                        ("cluster", groups_by_key["cluster"], "CLUSTER_IDENTITY_METADATA_INCONSISTENT")):
        for group_id, members in groups.items():
            conflicts = {field: sorted({str(cov_by_obs[o][field]) for o in members if cov_by_obs[o].get(field) not in (None, "")}) for field in ("city", "project_id")}
            conflicts = {field: v for field, v in conflicts.items() if len(v) > 1}
            if conflicts:
                for obs in members:
                    row = dict(cov_by_obs[obs]); row["heldout_masked"] = False
                    rules._add_flag(flag_rows, row, rule_id, "REVIEW", details={"group_type": group_name, "group_id": group_id, "conflicts": conflicts})
    for (listing, unit), members in same_unit.items():
        pairs = {(targets[o].get("source_asking_price_vnd"), targets[o].get("unit_tuple_price_vnd"), targets[o].get("unit_tuple_area_m2")) for o in members}
        if len(members) > 1 and len(pairs) > 1:
            for obs in members:
                row = dict(cov_by_obs[obs]); row["heldout_masked"] = False
                rules._add_flag(flag_rows, row, "DUPLICATE_LISTING_UNIT_PRICE_CONFLICT", "REVIEW", target_version="source", details={"unit_binding": unit, "listing_id": listing, "member_count": len(members)}, source_confirmation_needed=True)

    robust_stats: dict[str, dict[str, dict[str, float]]] = {}
    for version, cities in ppsqm_city.items():
        robust_stats[version] = {}
        for city, values in cities.items():
            logs = [math.log10(v) for _, v in values if v > 0]
            if len(logs) >= 30:
                median = statistics.median(logs); mad = statistics.median(abs(v-median) for v in logs)
                if mad > 0:
                    robust_stats[version][city] = {"support": len(logs), "median_log10": median, "mad_log10": mad}
                    for obs, value in values:
                        z = .6745*(math.log10(value)-median)/mad
                        if abs(z) >= 5:
                            row = dict(cov_by_obs[obs]); row["heldout_masked"] = False
                            rules._add_flag(flag_rows, row, "CITY_ROBUST_PRICE_PER_SQM_REVIEW", "REVIEW", target_version=version, details={"robust_log10_z": z, "city_support": len(logs)})

    flags_by_obs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for flag in flag_rows:
        flags_by_obs[str(flag["observation_id"])].append(flag)
    ledger = []
    for obs in sorted(action_ids):
        source = targets[obs]; c = cov_by_obs[obs]; row_flags = flags_by_obs.get(obs, [])
        needs = any(f["source_confirmation_needed"] for f in row_flags)
        status = "NOT_FLAGGED" if not row_flags else "FLAGGED_PENDING_SOURCE_CONFIRMATION" if needs else "STRUCTURAL_WARNING_ONLY"
        baseline_row = baseline.get(obs)
        compare = None
        if baseline_row:
            old_price, old_area = baseline_row.get("baseline_asking_price_vnd"), baseline_row.get("baseline_area_m2")
            src_price, src_area = source.get("source_asking_price_vnd"), c.get("area_m2")
            compare = {"baseline_source_path": baseline_row["baseline_source_path"], "baseline_source_sha256": baseline_row["baseline_source_sha256"],
                       "baseline_asking_price_vnd": old_price, "source_asking_price_vnd": src_price,
                       "asking_price_comparison": "UNAVAILABLE" if old_price is None or src_price is None else "MATCH" if old_price == src_price else "DIFFERS",
                       "baseline_area_m2": old_area, "source_area_m2": src_area,
                       "area_comparison": "UNAVAILABLE" if old_area is None or src_area is None else "MATCH" if old_area == src_area else "DIFFERS"}
        ledger.append({"observation_id": obs, "record_index": c["record_index"], "scope_membership": source["scope_membership"],
                       "partition": source["partition"], "source_origin": source["target_origin"], "verdict": None,
                       "status": status, "flag_count": len(row_flags), "flag_ids": sorted({f["rule_id"] for f in row_flags}),
                       "source_confirmation_needed": needs, "source_asking_price_vnd": source.get("source_asking_price_vnd"),
                       "current_asking_price_vnd": source.get("current_asking_price_vnd"),
                       "source_area_m2": c.get("area_m2"), "current_area_m2": source.get("current_area_m2"),
                       "applied_correction_history": source.get("applied_correction_history", []),
                       "sealed_validation_baseline": compare,
                       "historical_test_label_status": source.get("historical_test_label_status"),
                       "flags": row_flags})
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
        ledger_path = out_dir / "scope10216_source_qa_ledger_v1.jsonl"
        queue_path = out_dir / "scope10216_source_qa_queue_v1.jsonl"
        queue = [r for r in ledger if r["flag_count"]]
        for path, rows in ((ledger_path, ledger), (queue_path, queue)):
            temp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
            with temp.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n")
            temp.replace(path)
        summary = {
            "schema_version": SCHEMA, "status": "PASS_DETERMINISTIC_SCREENING_ONLY", "source_sha256": SOURCE_SHA256,
            "partition_contract_sha256": sha(CONTRACT), "rule_registry_sha256": sha(RULE_REGISTRY),
            "source_adjudicator_sha256": sha(SOURCE_ADJUDICATOR), "source_parser_sha256": sha(SOURCE_PARSER),
            "rule_freeze_sha256": sha(rule_freeze), "target_packet_sha256": target_hash,
            "target_receipt_sha256": sha(target_receipt), "target_review_sha256": sha(target_review),
            "source_rows": 10216, "current_rows": 8025, "validation_rows": 949, "test_rows": 1242,
            "source_confirmation_unique_rows": sum(r["source_confirmation_needed"] for r in ledger),
            "flag_events": len(flag_rows), "flagged_rows": sum(bool(r["flag_count"]) for r in ledger),
            "structural_warning_only_rows": sum(r["status"] == "STRUCTURAL_WARNING_ONLY" for r in ledger),
            "not_flagged_rows": sum(r["status"] == "NOT_FLAGGED" for r in ledger),
            "flag_counts": dict(sorted(Counter(f["rule_id"] for f in flag_rows).items())),
            "token_pattern_counts": dict(sorted(token_counts.items())), "robust_city_statistics": robust_stats,
            "source_values_and_current_values_kept_separate": True, "verdicts_assigned": False,
            "model_fit_or_predictions_or_performance_computed": False,
            "ledger_path": ledger_path.relative_to(ROOT).as_posix(), "ledger_sha256": sha(ledger_path),
            "queue_path": queue_path.relative_to(ROOT).as_posix(), "queue_sha256": sha(queue_path),
        }
        summary_path = out_dir / "scope10216_source_qa_summary_v1.json"
        temp = summary_path.with_name(summary_path.name + ".tmp." + uuid.uuid4().hex)
        temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
        temp.replace(summary_path)
        return summary
    except BaseException:
        for name in ("ledger_path", "queue_path", "summary_path", "temp"):
            partial = locals().get(name)
            if partial is not None:
                Path(partial).unlink(missing_ok=True)
        # Also clean any per-file temp path retained from the write loop.
        for pattern in ("scope10216_source_qa_ledger_v1.jsonl.tmp.*", "scope10216_source_qa_queue_v1.jsonl.tmp.*", "scope10216_source_qa_summary_v1.json.tmp.*"):
            for partial in out_dir.glob(pattern):
                partial.unlink(missing_ok=True)
        raise


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("covariate-packet", "covariate-receipt", "covariate-review", "scope-manifest", "current-overlay",
                 "current-overlay-receipt", "current-overlay-review", "target-packet", "target-receipt", "target-review",
                 "validation-baseline-packet", "validation-baseline-receipt", "rule-freeze", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(**{k.replace("-", "_"): v for k, v in vars(args).items()}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
