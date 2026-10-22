"""Produce append-only full-population QA from independently approved packets.

This program never opens the source candidate. It hashes and validates the
independent root gates before decoding the safe covariate and nonheldout target
evidence packets. Protected target values and free text are rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import statistics
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001"
DEFAULT_MANIFEST = RUN_DIR / "target_free_identity_inventory.json"
DEFAULT_ROWS = RUN_DIR / "identity_spans_target_free.jsonl"
DEFAULT_RECEIPT = RUN_DIR / "identity_scope_review_receipt_v1.json"
DEFAULT_OUT = RUN_DIR / "integrity_stage1_target_free_attempt_004"
DEFAULT_FINAL_OUT = RUN_DIR / "integrity_audit_stage1_full_population_attempt_002"

SCOPE_SCHEMA = "avm.full-population-qa.scope-review.v1"
SOURCE_SHA256 = "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"
PARTITION_SHA256 = "88faca9dee6af36d5e0e9b1f0be7e3a25c4103096a5ac07dd70d1c9af89ffd8c"
IDENTITY_FIELDS = {
    "record_index", "byte_start", "byte_end", "observation_id",
    "property_cluster_id", "source_listing_id", "heldout_masked",
}

COVARIATE_FIELDS = {
    "area_m2", "bedrooms", "bathrooms", "latitude", "longitude", "project_match_confidence",
    "project_completion_year", "project_construction_start_year", "project_handover_year",
    "project_land_area", "project_num_floors", "project_num_towers", "project_total_units",
    "property_cluster_confidence", "commercial_land_share_3km",
    "cultural_pois_3km", "distance_airport_m", "distance_coast_m", "distance_cultural_poi_m",
    "distance_employment_cluster_m", "distance_hospital_m", "distance_industrial_zone_m",
    "distance_lake_m", "distance_major_road_m", "distance_mall_m", "distance_operational_urban_rail_m",
    "distance_park_m", "distance_primary_center_m", "distance_railway_station_m", "distance_river_m",
    "distance_school_m", "distance_secondary_center_m", "distance_tourist_attraction_m",
    "distance_university_m", "elevation_m", "employment_poi_density_3km", "flood_risk_score",
    "green_share_1km", "hospitals_2km", "hotels_3km", "industrial_land_share_3km", "malls_3km",
    "nightlight_mean_1km", "parks_1km", "poi_density_1km", "poi_diversity_1km",
    "population_density_1km", "road_density_1km", "schools_1km", "tourist_attractions_3km",
    "universities_3km", "urban_rail_stations_2km", "water_share_1km", "geo_point_id", "geo_status",
    "geo_coordinate_source", "geo_feature_status", "coordinate_quality", "coordinate_resolution_status",
    "identity_status", "observation_type", "project_id", "project_match_method",
    "source", "city", "district", "ward", "urban_rail_available", "unit_tuple_area_m2",
    "unit_tuple_source_row", "unit_tuple_extraction_method", "unit_tuple_configuration", "unit_tuple_eligibility",
    "provenance_raw_parser_version", "provenance_raw_snapshot_path", "project_metadata_source_project_id", "project_metadata_status",
    "project_metadata_completion_year", "project_metadata_construction_start_year", "project_metadata_handover_year",
    "project_metadata_land_area", "project_metadata_num_floors", "project_metadata_num_towers", "project_metadata_total_units",
}
COVARIATE_STRING_FIELDS = {
    "geo_point_id", "geo_status", "geo_coordinate_source", "geo_feature_status", "coordinate_quality",
    "coordinate_resolution_status", "identity_status", "observation_type", "project_id", "project_match_method",
    "source", "city", "district", "ward", "unit_tuple_extraction_method", "unit_tuple_configuration",
    "unit_tuple_eligibility", "provenance_raw_parser_version", "provenance_raw_snapshot_path",
    "project_metadata_source_project_id", "project_metadata_status",
}
COVARIATE_BOOL_FIELDS = {"urban_rail_available"}
COVARIATE_ROW_KEYS = IDENTITY_FIELDS | COVARIATE_FIELDS | {
    "byte_start", "byte_end", "mask_reason", "source_path", "source_sha256",
    "provenance_quality_listing_id", "provenance_quality_observation_id",
}
TARGET_FIELDS = {
    "source_asking_price_vnd", "current_asking_price_vnd", "unit_tuple_price_vnd", "unit_tuple_area_m2",
    "source_price_vnd", "source_price_per_sqm_vnd", "evidence_fields", "evidence_oversized_fields", "evidence_truncated_char_count",
    "current_area_m2", "current_source_group", "current_population_group", "selected_for_development",
    "current_status", "prior_population_group", "prior_modeling_group", "prior_decision", "prior_disposition",
    "quarantine_status", "applied_correction_history", "semantic_review_confidence", "semantic_review_label",
    "semantic_rule", "avm_eligibility", "quality_eligibility", "identity_eligibility", "quality_reason",
    "price_quality", "target_quality", "price_outlier_reason",
    "unit_tuple_source_row", "unit_tuple_extraction_method", "source_price_text", "source_area_text",
    "unit_tuple_evidence", "source_json_path", "source_byte_start", "source_byte_end", "source_evidence_sha256",
    "truncated_char_count", "price_scope", "area_scope", "binding", "sale_or_rent", "property_use",
    "unit_count", "title_summary_body_match", "price_tokens", "area_tokens", "price_quality",
    "legacy_price_flags", "source_parser_version", "source_snapshot_path", "current_version_id",
    "current_source_path", "current_source_sha256", "current_target_status", "current_record_version_count",
    "display_price_per_sqm_vnd", "metadata_city", "coordinate_city", "metadata_project_id",
    "coordinate_project_id", "metadata_tower_id", "metadata_building_id", "project_identity_status",
    "tower_identity_status", "building_identity_status", "display_price_per_sqm_independent",
}
TARGET_ROW_KEYS = {"record_index", "observation_id", "source_listing_id", "property_cluster_id"} | TARGET_FIELDS

FIELD_CLASSES = {
    "price_vnd": "TARGET", "price_per_sqm_vnd": "TARGET_DERIVED",
    "area_m2": "COVARIATE", "bedrooms": "COVARIATE", "bathrooms": "COVARIATE",
    "city": "COVARIATE", "district": "COVARIATE", "project_id": "COVARIATE",
    "coordinates": "COVARIATE", "coordinate_provenance": "PROVENANCE",
    "observation_type": "COVARIATE", "extraction_method": "PROVENANCE",
    "source_row_number": "PROVENANCE", "quality_class": "METADATA",
    "stable_reason_codes": "METADATA", "source_path": "PROVENANCE",
    "source_hash": "PROVENANCE", "parser_version": "PROVENANCE",
    "free_text_source_evidence": "PROHIBITED",
}

RULE_REGISTRY = {
    "registry_version": "1.0.0",
    "source_version": "batdongsan-national-avm-v1.14-32bad1199895",
    "partition_contract_sha256": PARTITION_SHA256,
    "source_sha256": SOURCE_SHA256,
    "current_stage": "UNIFIED_STAGE1_REQUIRES_V2_COVARIATE_AND_SEPARATE_TARGET_GATES",
    "safe_packet_field_map": {
        "row_identity": ["record_index", "observation_id", "source_listing_id", "property_cluster_id", "heldout_masked"],
        "source_covariates": {
            "area_m2": "top-level area_m2; permitted on protected rows",
            "unit_tuple_area_m2": "unit_tuple.area_m2; explicit extracted-unit area child",
            "bedrooms": "top-level bedrooms", "bathrooms": "top-level bathrooms",
            "location": ["city", "district", "ward", "latitude", "longitude"],
            "geo_metadata": ["geo_status", "geo_coordinate_source", "geo_feature_status", "coordinate_quality", "coordinate_resolution_status"],
            "project_metadata": ["project_id", "project_match_method", "project_match_confidence", "project_metadata_source_project_id", "project_metadata_status"],
            "source_provenance": ["source_path", "source_sha256", "provenance_raw_parser_version", "provenance_raw_snapshot_path", "observed_at_provenance", "unit_tuple_source_row", "unit_tuple_extraction_method", "unit_tuple_configuration", "unit_tuple_eligibility"],
            "quality_metadata": ["identity_status"],
        },
        "target_evidence": {
            "scope": "nonheldout source record instances only, after separate reviewer/root generation gate",
            "historical_source": ["asking_price_vnd", "unit_tuple.price_vnd", "unit_tuple.area_m2", "unit_tuple.source_row", "unit_tuple.extraction_method", "unit_tuple.evidence"],
            "coded_metadata": ["semantic_review_confidence", "semantic_review_label", "semantic_rule", "avm_eligibility", "quality_eligibility", "identity_eligibility", "quality_reason", "price_quality", "target_quality", "price_outlier_reason"],
            "current_value_sources": ["development_rows.jsonl:asking_price_vnd,area_m2", "research_only_excluded_new_clean_rows.jsonl:asking_price_vnd,area_m2"],
            "current_dev_overlay": "join to canonical source row using reviewed observation/listing/cluster crosswalk; retain membership, prior disposition, quarantine, and applied-correction metadata without duplicate ledger rows",
            "source_evidence": "unit_tuple.evidence only; decode only when <=4096 Unicode characters; oversized values are lexically counted and skipped",
            "other_text": "PROHIBITED; title, description, raw HTML, project narrative and unknown fields are skipped",
        },
    },
    "reference_algorithms": {
        "city_robust_screen": "scripts/audit_avm_candidate_price_area_semantics.py constants MIN_CITY_SAMPLE_FOR_ROBUST_SCREEN=30, ROBUST_LOG_Z_REVIEW_THRESHOLD=5.0; formula 0.6745*(log10(ppsqm)-city_median)/city_MAD",
        "price_per_area_text_pattern": "[number] [tỷ|ty|triệu|trieu|tr|nghìn|ngàn] / [optional scale] m2|m²; approved structured token field only",
        "area_review_bounds": "prior audit MIN_AREA_M2_REVIEW=10.0 and MAX_AREA_M2_REVIEW=500.0; review only",
    },
    "rules": [
        {"id": "DUPLICATE_OBSERVATION_ID", "severity": "ERROR", "expression": "count(observation_id) != 1 OR observation_id is empty", "rationale": "Each source observation must have one auditable row."},
        {"id": "LISTING_ID_MISSING", "severity": "WARNING", "expression": "source_listing_id is null/empty", "rationale": "Listing linkage is required to verify alias masking and repeated listing consistency."},
        {"id": "PROPERTY_CLUSTER_ID_MISSING", "severity": "WARNING", "expression": "property_cluster_id is null/empty", "rationale": "Property cluster linkage is required to check repeated-unit consistency."},
        {"id": "LISTING_IDENTITY_METADATA_INCONSISTENT", "severity": "REVIEW", "expression": "same source_listing_id has >1 nonempty city OR >1 nonempty project_id", "rationale": "Detects internal listing identity conflicts; never reconciles IDs automatically."},
        {"id": "CLUSTER_IDENTITY_METADATA_INCONSISTENT", "severity": "REVIEW", "expression": "same property_cluster_id has >1 nonempty city OR >1 nonempty project_id", "rationale": "Detects internal cluster identity conflicts; repeated area may represent distinct units and is not itself an error."},
        {"id": "DUPLICATE_LISTING_UNIT_PRICE_CONFLICT", "severity": "REVIEW", "expression": "same source_listing_id and unit_tuple.source_row have >1 distinct (source_asking_price_vnd, unit_tuple.area_m2) pair", "rationale": "Possible same-unit target pairing conflict; requires source confirmation."},
        {"id": "AREA_NUMERIC_OR_UNIT_INVALID", "severity": "ERROR", "expression": "area_m2 is missing, nonfinite, nonnumeric or <= 0", "rationale": "To run only on later reviewer-approved safe covariates; area remains permitted on heldout rows."},
        {"id": "AREA_OUTSIDE_PREDECLARED_RANGE_REVIEW", "severity": "WARNING", "expression": "area_m2 < 10 OR area_m2 > 500", "rationale": "Implausibility is a review signal, never automatic invalidation."},
        {"id": "BEDROOMS_IMPLAUSIBLE_REVIEW", "severity": "WARNING", "expression": "bedrooms == 0 OR bedrooms > 5", "rationale": "Existing deterministic Data v2 review screen; metadata signal only."},
        {"id": "BATHROOMS_IMPLAUSIBLE_REVIEW", "severity": "WARNING", "expression": "bathrooms > 5", "rationale": "Existing deterministic Data v2 review screen; metadata signal only."},
        {"id": "PROVENANCE_MISSING", "severity": "WARNING", "expression": "parser/extraction/source path/type/snapshot field unavailable", "rationale": "Summarize legacy gaps; do not infer provenance."},
        {"id": "PRICE_PAIR_SOURCE_DISAGREEMENT", "severity": "REVIEW", "expression": "binding == same_unit AND relative price mismatch > 0.01", "rationale": "Numeric pair disagreement is a source review signal, not proof of which price is correct."},
        {"id": "AREA_PAIR_SOURCE_DISAGREEMENT", "severity": "REVIEW", "expression": "binding == same_unit AND abs(tuple area - listing area) > max(0.75 m2, 0.01*listing area)", "rationale": "Area binding needs source verification."},
        {"id": "SOURCE_EVIDENCE_SPAN_OVERSIZED_REVIEW", "severity": "REVIEW", "expression": "approved bounded evidence field exceeds 4096 Unicode characters and is skipped without decode", "rationale": "The omitted span needs targeted source review; no source text is stored."},
        {"id": "SOURCE_TARGET_FIELD_CONFLICT_REVIEW", "severity": "REVIEW", "expression": "top-level asking_price_vnd and nested unit_tuple.price_vnd differ by >1% or 1 VND", "rationale": "Potential source pair conflict; tuple binding is unknown absent approved binding metadata."},
        {"id": "CURRENT_SOURCE_VERSION_AREA_DIFFERS", "severity": "REVIEW", "expression": "abs(current area-source_m2 - historical top-level area_m2) > max(0.75, 0.01*historical area_m2)", "rationale": "Versioned area drift is a review signal; do not rewrite prior source area."},
        {"id": "PRICE_PER_SQM_EXTREME_REVIEW", "severity": "REVIEW", "expression": "price/area < 1,000,000 OR >= 500,000,000 VND/m2", "rationale": "Review signal only; price pass is held behind a separate root gate."},
        {"id": "PRICE_NUMERIC_OR_UNIT_INVALID", "severity": "ERROR", "expression": "approved nonheldout price_vnd missing OR nonfinite OR <= 0", "rationale": "Target arithmetic pass only after the separate root gate; heldout targets remain NOT_CLEARED."},
        {"id": "DERIVED_PRICE_PER_SQM_DISPLAY_DISAGREEMENT", "severity": "WARNING", "expression": "abs((approved_price_vnd/area_m2)-approved_displayed_price_per_sqm_vnd)/max(abs(displayed),1) > 0.05", "rationale": "New fixed premodel warning only when an independent source display is explicitly bound; derived price-per-area alone is arithmetic, not independent semantic evidence."},
        {"id": "PRICE_SOURCE_SCOPE_REVIEW", "severity": "REVIEW", "expression": "source_price_text/source_area_text/unit_tuple.evidence token patterns or approved scope enums indicate ambiguity", "rationale": "Bounded primary-listing evidence only; values never establish a verdict without source adjudication."},
        {"id": "PRICE_TOKEN_SCALE_OR_FORMAT_REVIEW", "severity": "REVIEW", "expression": "approved structured token has /m2 denominator OR million/billion scale OR decimal comma OR fraction/tail notation", "rationale": "Parser pattern and source binding need review; aggregate patterns alone cannot establish a verdict."},
        {"id": "PROJECT_TOWER_BUILDING_METADATA_CONFLICT", "severity": "REVIEW", "expression": "an explicit same-namespace project/tower/building identity status is conflict", "rationale": "Project ID namespaces are not interchangeable; only explicit source metadata conflict is actionable."},
        {"id": "COORDINATE_CITY_PROJECT_MISMATCH", "severity": "REVIEW", "expression": "verified coordinate-derived city/project metadata differs from record metadata", "rationale": "Do not guess geography from bounding rectangles."},
        {"id": "LEGACY_ADVERSE_CODE_REVIEW", "severity": "REVIEW", "expression": "explicit adverse code: quarantine, suspicious/misparsed price, multi-unit semantic scope, or concrete price/area reason", "rationale": "Normal clean/valid/proxy/unresolved classifications are not flags; adverse codes still need source adjudication."},
        {"id": "CITY_ROBUST_PRICE_PER_SQM_REVIEW", "severity": "REVIEW", "expression": "support(city)>=30 AND MAD(log10(price/area))>0 AND abs(0.6745*(log10(price/area)-median)/MAD)>=5", "rationale": "Pre-existing city robust screen, review only; no residual tuning."},
        {"id": "CURRENT_SOURCE_VERSION_TARGET_DIFFERS", "severity": "REVIEW", "expression": "abs(source target-current joined target) > max(1 VND, 0.01*abs(source target)) AND no applied correction history", "rationale": "Uncorrected version drift needs review; rows with applied correction history are recorded as historically resolved and excluded from new-action flags."},
    ],
    "verdict_policy": {
        "unflagged_status": "NOT_FLAGGED",
        "unflagged_verdict": None,
        "flagged_status": "NOT_ADJUDICATED",
        "allowed_future_verdicts": ["SOURCE_SUPPORTED", "CONFIRMED_TARGET_ERROR", "CONFIRMED_AREA_ERROR", "CONFIRMED_PAIRING_ERROR", "OUT_OF_SCOPE", "UNRESOLVED", "STRUCTURAL_WARNING_ONLY"],
        "source_supported_requires_adjudication": True,
    },
    "source_confirmation_policy": {
        "default": False,
        "protected_row_override": False,
        "structural_warning_only_when_false": True,
        "source_confirmation_rule_ids": [
            "DUPLICATE_OBSERVATION_ID", "AREA_NUMERIC_OR_UNIT_INVALID", "PRICE_NUMERIC_OR_UNIT_INVALID",
            "SOURCE_TARGET_FIELD_CONFLICT_REVIEW", "SOURCE_EVIDENCE_SPAN_OVERSIZED_REVIEW",
            "PRICE_PAIR_SOURCE_DISAGREEMENT", "AREA_PAIR_SOURCE_DISAGREEMENT",
            "DUPLICATE_LISTING_UNIT_PRICE_CONFLICT", "PRICE_SOURCE_SCOPE_REVIEW",
            "PRICE_TOKEN_SCALE_OR_FORMAT_REVIEW", "LEGACY_ADVERSE_CODE_REVIEW",
            "CURRENT_SOURCE_VERSION_TARGET_DIFFERS", "DERIVED_PRICE_PER_SQM_DISPLAY_DISAGREEMENT",
            "COORDINATE_CITY_PROJECT_MISMATCH", "PROJECT_TOWER_BUILDING_METADATA_CONFLICT",
        ],
        "statistical_implausibility_and_city_robust_signals": "source_confirmation_needed=false; warning only",
        "metadata_and_provenance_only_signals": "source_confirmation_needed=false; warning only",
    },
    "not_in_scope": ["model fit", "predictions", "residuals", "APE", "performance flags", "automatic corrections", "protected target statistics"],
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_keys(value: dict[str, Any], allowed: set[str], label: str) -> None:
    extra = set(value) - allowed
    if extra:
        raise ValueError(f"{label} contains unapproved fields: {sorted(extra)}")


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON numeric constant: {value}")


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_pairs, parse_constant=_reject_constant)


def _read_jsonl(path: Path, allowed_fields: set[str], label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            value = json.loads(line, object_pairs_hook=_no_duplicate_pairs, parse_constant=_reject_constant)
            if not isinstance(value, dict):
                raise ValueError(f"{label} row {line_number} is not an object")
            _check_keys(value, allowed_fields, f"{label} row {line_number}")
            rows.append(value)
    return rows


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return float(value)


def _path_hash(path: Path, expected: str, label: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA256 mismatch")


def _root_gate_file(gate: dict[str, Any], key: str, path: Path) -> None:
    item = gate.get(key)
    if not isinstance(item, dict) or item.get("sha256") != _sha256(path):
        raise ValueError(f"root gate does not bind {key} hash")


def _add_flag(flags: list[dict[str, Any]], row: dict[str, Any], rule_id: str, severity: str,
              *, target_version: str | None = None, details: dict[str, Any] | None = None,
              source_confirmation_needed: bool = False) -> None:
    source_confirmation_needed = bool(source_confirmation_needed and not row.get("heldout_masked", False))
    flags.append({
        "row_id": row.get("record_index"), "observation_id": row.get("observation_id"),
        "source_listing_id": row.get("source_listing_id"), "property_cluster_id": row.get("property_cluster_id"),
        "target_version": target_version, "rule_id": rule_id, "severity": severity,
        "status": "NOT_ADJUDICATED", "verdict": None,
        "source_confirmation_needed": source_confirmation_needed,
        "details": details or {},
    })


def _load_reviewed_identity_packet(manifest_path: Path, rows_path: Path, receipt_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    # Verify byte hashes before decoding identity rows. Receipt content is
    # limited to source hashes/counts and contains no row targets or text.
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema") != SCOPE_SCHEMA or receipt.get("status") != "PASS":
        raise ValueError("independent scope review receipt is not PASS")
    if receipt.get("identity_manifest_sha256") != _sha256(manifest_path):
        raise ValueError("identity manifest hash does not match reviewed receipt")
    if receipt.get("identity_rows_sha256") != _sha256(rows_path):
        raise ValueError("identity rows hash does not match reviewed receipt")
    if receipt.get("partition_contract_sha256") != PARTITION_SHA256:
        raise ValueError("partition contract hash does not match pinned contract")
    source = receipt.get("source", {})
    if source.get("sha256") != SOURCE_SHA256 or source.get("target_values_decoded") != 0 or source.get("raw_text_decoded") != 0:
        raise ValueError("receipt does not establish target-free source access")
    reconciliation = receipt.get("identity_mask_reconciliation", {})
    if reconciliation.get("mask_mismatch_count") != 0 or reconciliation.get("missing_identity_count") != 0 or reconciliation.get("duplicate_observation_id_count") != 0:
        raise ValueError("heldout alias mask reconciliation failed")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "population_target_free_identity_spans_v1":
        raise ValueError("unsupported identity inventory schema")
    if manifest.get("source_sha256") != SOURCE_SHA256 or manifest.get("contract_sha256") != PARTITION_SHA256:
        raise ValueError("identity inventory source or partition contract mismatch")
    if manifest.get("target_decode_count") != 0 or manifest.get("raw_text_decode_count") != 0:
        raise ValueError("identity inventory is not target/free-text free")
    rows: list[dict[str, Any]] = []
    with rows_path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"identity row {index} is not an object")
            _check_keys(row, IDENTITY_FIELDS, f"identity row {index}")
            if row.get("record_index") != index:
                raise ValueError(f"identity row order/index mismatch at {index}")
            rows.append(row)
    expected_count = receipt.get("identity_mask_reconciliation", {}).get("source_records")
    if len(rows) != manifest.get("records") or len(rows) != expected_count:
        raise ValueError("identity row count differs from reviewed manifest")
    return manifest, rows, receipt


def run(manifest_path: Path, rows_path: Path, receipt_path: Path, out_dir: Path) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite published QA output: {out_dir}")
    manifest, rows, receipt = _load_reviewed_identity_packet(manifest_path, rows_path, receipt_path)
    obs_counts = Counter(str(row.get("observation_id") or "") for row in rows)
    flags: list[dict[str, Any]] = []
    for row in rows:
        if not row.get("observation_id") or obs_counts[str(row.get("observation_id") or "")] != 1:
            flags.append({"row_id": row["record_index"], "observation_id": row.get("observation_id"), "rule_id": "DUPLICATE_OBSERVATION_ID", "severity": "ERROR", "status": "NOT_ADJUDICATED", "verdict": None, "source_confirmation_needed": True})
        if not row.get("source_listing_id"):
            flags.append({"row_id": row["record_index"], "observation_id": row.get("observation_id"), "rule_id": "LISTING_ID_MISSING", "severity": "WARNING", "status": "NOT_ADJUDICATED", "verdict": None, "source_confirmation_needed": True})
        if not row.get("property_cluster_id"):
            flags.append({"row_id": row["record_index"], "observation_id": row.get("observation_id"), "rule_id": "PROPERTY_CLUSTER_ID_MISSING", "severity": "WARNING", "status": "NOT_ADJUDICATED", "verdict": None, "source_confirmation_needed": True})
    rules_by_row: dict[int, list[str]] = {}
    for flag in flags:
        rules_by_row.setdefault(flag["row_id"], []).append(flag["rule_id"])
    ledger = []
    for row in rows:
        masked = row["heldout_masked"] is True
        if not isinstance(row["heldout_masked"], bool):
            raise ValueError("heldout_masked must be a boolean from the receipt-validated ID/alias mask")
        coverage = {
            "record_index": "AVAILABLE",
            "observation_id": "AVAILABLE" if row.get("observation_id") else "UNAVAILABLE",
            "source_listing_id": "AVAILABLE" if row.get("source_listing_id") else "UNAVAILABLE",
            "property_cluster_id": "AVAILABLE" if row.get("property_cluster_id") else "UNAVAILABLE",
        }
        for field, group in FIELD_CLASSES.items():
            if group == "PROHIBITED":
                coverage[field] = "NOT_PERMITTED"
            elif group.startswith("TARGET"):
                coverage[field] = "NOT_CLEARED" if masked else "NOT_YET_AUTHORIZED"
            else:
                coverage[field] = "NOT_YET_MATERIALIZED"
        row_rules = rules_by_row.get(row["record_index"], [])
        ledger.append({
            "row_id": row["record_index"], "observation_id": row.get("observation_id"),
            "source_listing_id": row.get("source_listing_id"), "property_cluster_id": row.get("property_cluster_id"),
            "byte_start": row["byte_start"], "byte_end": row["byte_end"], "heldout_masked": masked,
            "field_coverage": coverage, "flag_rule_ids": row_rules,
            "screening_status": "NOT_FLAGGED" if not row_rules else "FLAGGED_NOT_ADJUDICATED",
            "source_verdict": None, "verdict": None,
        })
    masked_count = sum(row["heldout_masked"] for row in rows)
    if masked_count != receipt["identity_mask_reconciliation"]["records_masked_by_union_of_observation_listing_cluster_aliases"]:
        raise ValueError("per-row alias mask count differs from independent receipt")
    summary = {
        "run_id": "full_population_integrity_stage1_target_free_attempt_004",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": SOURCE_SHA256,
        "identity_manifest_sha256": _sha256(manifest_path),
        "identity_rows_sha256": _sha256(rows_path),
        "scope_review_receipt_sha256": _sha256(receipt_path),
        "row_count": len(rows), "heldout_alias_union_masked_record_count": masked_count,
        "unmasked_record_count": len(rows) - masked_count,
        "partition_contract_counts": receipt.get("partition_contract_counts"),
        "identity_mask_reconciliation": receipt.get("identity_mask_reconciliation"),
        "field_coverage_complete_for_identity_spans": True,
        "target_values_decoded": 0, "raw_text_decoded": 0,
        "status": "IDENTITY_SCOPE_VERIFIED_COVARIATE_PACKET_PENDING_TARGETS_NOT_AUTHORIZED",
        "model_fit_or_performance_metrics_run": False, "trusted_7023_modified": False,
        "flag_count": len(flags), "source_population": manifest.get("source_population"),
    }
    out_dir.mkdir(parents=True)
    artifacts = {
        "summary.json": summary,
        "row_ledger.json": {"rows": ledger},
        "flag_queue.json": {"flags": flags},
        "rule_registry.json": RULE_REGISTRY,
        "pattern_counts.json": {
            "rules": dict(sorted(Counter(flag["rule_id"] for flag in flags).items())),
            "cities": "NOT_YET_MATERIALIZED", "projects": "NOT_YET_MATERIALIZED",
            "parser_extraction_versions": "NOT_YET_MATERIALIZED",
            "source_path_type_concentration": "NOT_YET_MATERIALIZED",
        },
    }
    for name, payload in artifacts.items():
        (out_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _verify_covariate_gate(packet: Path, producer_receipt_path: Path, root_gate_path: Path,
                          scope_manifest_path: Path, review_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    receipt = _read_json(producer_receipt_path)
    gate = _read_json(root_gate_path)
    review = _read_json(review_path)
    if receipt.get("schema_version") != "avm.full-population-qa.covariate-producer.v2" or receipt.get("status") != "PASS" or receipt.get("phase") != "COVARIATE_ONLY":
        raise ValueError("covariate producer receipt is not PASS/COVARIATE_ONLY")
    if gate.get("schema") != "avm.full-population-qa.access-gate.v1" or gate.get("status") != "PASS" or gate.get("phase") != "COVARIATE_ONLY":
        raise ValueError("independent root covariate gate is missing or not PASS")
    if gate.get("target_decode_authorized") is not False:
        raise ValueError("root gate does not prohibit target decoding in the covariate phase")
    if not isinstance(gate.get("permitted_rows"), int) or gate["permitted_rows"] != receipt.get("inventory_rows"):
        raise ValueError("root covariate gate does not permit the full source population")
    if gate.get("source_sha256") != SOURCE_SHA256 or gate.get("partition_contract_sha256") != PARTITION_SHA256:
        raise ValueError("root covariate gate source/partition binding mismatch")
    if gate.get("allowed_raw_text_decode") is True:
        raise ValueError("root covariate gate permits raw source text")
    _root_gate_file(gate, "producer_receipt", producer_receipt_path)
    _root_gate_file(gate, "safe_packet", packet)
    _root_gate_file(gate, "scope_manifest", scope_manifest_path)
    _root_gate_file(gate, "independent_review", review_path)
    if receipt.get("inventory_sha256") != _sha256(packet) or receipt.get("inventory_rows") != gate.get("permitted_rows"):
        raise ValueError("covariate producer receipt does not bind the full safe packet")
    if receipt.get("protected_target_decode_count") != 0 or receipt.get("all_target_decode_count") != 0:
        raise ValueError("covariate producer decoded target fields")
    if receipt.get("protected_raw_text_or_evidence_decode_count") != 0 or receipt.get("all_free_text_or_evidence_decode_count") != 0:
        raise ValueError("covariate producer decoded raw source text or evidence")
    if receipt.get("source_sha256") != SOURCE_SHA256 or receipt.get("partition_contract_sha256") != PARTITION_SHA256:
        raise ValueError("covariate packet source/partition hash mismatch")
    return receipt, gate, review


def _verify_target_gate(packet: Path, producer_receipt_path: Path, root_gate_path: Path,
                        scope_manifest_path: Path, review_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    receipt = _read_json(producer_receipt_path)
    gate = _read_json(root_gate_path)
    review = _read_json(review_path)
    if receipt.get("schema_version") not in {"avm.full-population-qa.target-evidence-access-receipt.v1", "avm.full-population-qa.target-evidence-access-receipt.v2"} or receipt.get("status") != "PASS" or receipt.get("phase") != "NON_HELDOUT_TARGET_EVIDENCE_GENERATION":
        raise ValueError("target evidence producer receipt is not PASS/NON_HELDOUT_TARGET_EVIDENCE_GENERATION")
    if gate.get("schema") != "avm.full-population-qa.access-gate.v1" or gate.get("status") != "PASS" or gate.get("phase") != "NON_HELDOUT_TARGET_EVIDENCE":
        raise ValueError("independent root target gate is missing or not PASS")
    if gate.get("target_decode_authorized") is not True or not isinstance(gate.get("permitted_rows", gate.get("permitted_record_count")), int) or not isinstance(gate.get("protected_rows", gate.get("protected_record_count")), int):
        raise ValueError("root target gate does not match the nonheldout alias-union scope")
    if gate.get("source_sha256") != SOURCE_SHA256 or gate.get("partition_contract_sha256") != PARTITION_SHA256:
        raise ValueError("root target gate source/partition binding mismatch")
    _root_gate_file(gate, "producer_receipt", producer_receipt_path)
    _root_gate_file(gate, "safe_packet", packet)
    _root_gate_file(gate, "scope_manifest", scope_manifest_path)
    _root_gate_file(gate, "independent_review", review_path)
    if receipt.get("target_evidence_sha256") != _sha256(packet):
        raise ValueError("target producer receipt does not bind the evidence packet")
    permitted = gate.get("permitted_rows", gate.get("permitted_record_count"))
    protected = gate.get("protected_rows", gate.get("protected_record_count"))
    if receipt.get("target_rows") != permitted:
        raise ValueError("target producer packet row count differs from the allowed scope")
    if receipt.get("protected_target_decode_count") != 0 or receipt.get("protected_raw_text_or_evidence_decode_count") != 0 or receipt.get("protected_key_scan_decode_count") != 0:
        raise ValueError("target producer accessed protected target or evidence fields")
    return receipt, gate, review


def _load_scope_manifest(path: Path, expected_sha: str) -> dict[str, set[str]]:
    _path_hash(path, expected_sha, "protected scope manifest")
    payload = _read_json(path)
    contract_sha = payload.get("source_contract_sha256", payload.get("partition_contract_sha256"))
    if payload.get("schema_version") != "avm.protected-scope-manifest.v2" or contract_sha != PARTITION_SHA256:
        raise ValueError("unsupported protected scope manifest")
    return {
        "observation_id": set(payload.get("protected_observation_ids", [])),
        "source_listing_id": set(payload.get("protected_listing_ids", [])),
        "property_cluster_id": set(payload.get("protected_property_cluster_ids", [])),
    }


PRICE_AMOUNT_RE = re.compile(r"(?<![\w.,])([\d.,]+)\s*(t\u1ef7|ty|tri\u1ec7u|trieu|tr|ngh\u00ecn|ng\u00e0n)\b", re.IGNORECASE)
RANGE_RE = re.compile(r"\d[\d.,]*\s*(?:-|\u0111\u1ebfn|t\u1eeb)\s*\d[\d.,]*", re.IGNORECASE)
INSTALLMENT_RE = re.compile(r"\b(?:\u0111\u1eb7t\s+c\u1ecdc|thanh\s+to\u00e1n|tr\u1ea3\s+tr\u01b0\u1edbc|g\u00f3p|\u0111\u1ee3t)\b", re.IGNORECASE)
PER_AREA_RE = re.compile(r"/\s*(?:\d+(?:[,.]\d+)?\s*)?m(?:2|\u00b2)\b", re.IGNORECASE)


def _token_pattern_counts(text_value: Any, counts: Counter[str]) -> set[str]:
    if not isinstance(text_value, str):
        return set()
    if len(text_value) > 4096:
        raise ValueError("approved source evidence exceeds the 4096-character bound")
    found: set[str] = set()
    if PRICE_AMOUNT_RE.search(text_value):
        counts["amount_with_vietnamese_scale"] += 1
        found.add("scale_token")
    if PER_AREA_RE.search(text_value):
        counts["per_area_denominator"] += 1
        found.add("per_area_denominator")
    if re.search(r"\d+,\d+", text_value):
        counts["decimal_comma"] += 1
        found.add("decimal_comma")
    if re.search(r"\d+\.\d{3}\b", text_value):
        counts["thousands_dot"] += 1
        found.add("thousands_dot")
    if re.search(r"\d+\s*/\s*\d+", text_value):
        counts["fraction"] += 1
        found.add("fraction")
    if re.search(r"\d+(?:,\d+|\.\d+)?\s*(?:t\u1ef7|ty|tri\u1ec7u|trieu|tr)\s*(?:l\u1ebb|le|\u0111u\u00f4i|tail)\b", text_value, re.IGNORECASE):
        counts["fractional_tail"] += 1
        found.add("fractional_tail")
    if RANGE_RE.search(text_value):
        counts["range_token"] += 1
        found.add("range_token")
    return found


def _target_scope_markers(target: dict[str, Any], flags: list[dict[str, Any]], row: dict[str, Any], version: str,
                          token_counts: Counter[str]) -> None:
    source_text = target.get("source_price_text")
    tuple_text = target.get("unit_tuple_evidence")
    area_text = target.get("source_area_text")
    token_markers: set[str] = set()
    for item in (source_text, tuple_text, area_text):
        token_markers |= _token_pattern_counts(item, token_counts)
    markers: list[str] = []
    combined = " ".join(v for v in (source_text, tuple_text, area_text) if isinstance(v, str))
    if len(PRICE_AMOUNT_RE.findall(combined)) > 1:
        markers.append("multiple_price_amounts")
    if RANGE_RE.search(combined):
        markers.append("price_or_area_range");
    if INSTALLMENT_RE.search(combined):
        markers.append("installment_or_payment_terms")
    if PER_AREA_RE.search(combined):
        markers.append("per_area_rate")
    for key, val in (("price_scope", target.get("price_scope")), ("area_scope", target.get("area_scope")), ("binding", target.get("binding")), ("sale_or_rent", target.get("sale_or_rent")), ("property_use", target.get("property_use")), ("unit_count", target.get("unit_count")), ("title_summary_body_match", target.get("title_summary_body_match"))):
        if val is not None and (not isinstance(val, (str, int, float, bool))):
            raise ValueError(f"structured evidence {key} must be scalar")
    if target.get("price_scope") in {"multiple", "range", "installment", "per_area", "rent", "commercial", "multiunit", "ambiguous"}:
        markers.append("price_scope:" + str(target["price_scope"]))
    if target.get("area_scope") in {"range", "combined_multiple_units", "per_area_denominator", "land_or_nonresidential", "ambiguous"}:
        markers.append("area_scope:" + str(target["area_scope"]))
    if target.get("binding") in {"different_unit", "unbound", "conflicting", "unknown"}:
        markers.append("pair_binding:" + str(target["binding"]))
    if target.get("sale_or_rent") in {"rent", "both", "conflict", "uncertain"} or target.get("property_use") in {"commercial", "mixed", "conflict", "uncertain"}:
        markers.append("listing_use_ambiguity")
    if _number(target.get("unit_count")) is not None and float(target["unit_count"]) > 1:
        markers.append("multiple_units")
    if target.get("title_summary_body_match") == "conflict":
        markers.append("title_summary_body_disagreement")
    if re.search(r"\b(?:cho\s+thu\u00ea|thu\u00ea|rent|monthly)\b", combined, re.IGNORECASE):
        markers.append("rent_language")
    if re.search(r"\b(?:th\u01b0\u01a1ng\s+m\u1ea1i|commercial|v\u0103n\s+ph\u00f2ng|shophouse)\b", combined, re.IGNORECASE):
        markers.append("commercial_use_language")
    if re.search(r"\b(?:c\u0103n\s+h\u1ed9|chung\s+c\u01b0|apartment|residential)\b", combined, re.IGNORECASE):
        markers.append("residential_use_language")
    for left, right in (("metadata_city", "coordinate_city"), ("metadata_project_id", "coordinate_project_id")):
        if target.get(left) and target.get(right) and target[left] != target[right]:
            _add_flag(flags, row, "COORDINATE_CITY_PROJECT_MISMATCH", "REVIEW", target_version=version,
                      details={"fields": [left, right], "evidence_sha256": target.get("source_evidence_sha256")}, source_confirmation_needed=True)
    for identity_field in ("project_identity_status", "tower_identity_status", "building_identity_status"):
        if target.get(identity_field) == "conflict":
            _add_flag(flags, row, "PROJECT_TOWER_BUILDING_METADATA_CONFLICT", "REVIEW", target_version=version,
                      details={"field": identity_field}, source_confirmation_needed=True)
    if markers:
        _add_flag(flags, row, "PRICE_SOURCE_SCOPE_REVIEW", "REVIEW", target_version=version,
                  details={"markers": sorted(set(markers)), "evidence_sha256": target.get("source_evidence_sha256"),
                           "evidence_path": target.get("source_json_path"), "truncated_char_count": target.get("truncated_char_count")}, source_confirmation_needed=True)
    if token_markers:
        _add_flag(flags, row, "PRICE_TOKEN_SCALE_OR_FORMAT_REVIEW", "REVIEW", target_version=version,
                  details={"patterns": sorted(token_markers), "evidence_sha256": target.get("source_evidence_sha256"),
                           "evidence_path": target.get("source_json_path"), "truncated_char_count": target.get("evidence_truncated_char_count")}, source_confirmation_needed=True)


def _validate_target_row(row: dict[str, Any], cov: dict[str, Any]) -> None:
    _check_keys(row, TARGET_ROW_KEYS, "target evidence row")
    for key in ("record_index", "observation_id", "source_listing_id", "property_cluster_id"):
        if row.get(key) != cov.get(key):
            raise ValueError(f"target evidence identity mismatch in {key}")
    for key in ("source_asking_price_vnd", "source_price_vnd", "source_price_per_sqm_vnd", "current_asking_price_vnd", "unit_tuple_price_vnd", "unit_tuple_area_m2", "display_price_per_sqm_vnd"):
        value = row.get(key)
        if value is not None and _number(value) is None:
            raise ValueError(f"target evidence {key} must be finite numeric or null")
    for key in ("source_price_text", "source_area_text", "unit_tuple_evidence"):
        value = row.get(key)
        if value is not None and (not isinstance(value, str) or len(value) > 4096):
            raise ValueError(f"target evidence {key} exceeds approved bounded-span schema")
    if any(row.get(key) is not None for key in ("source_price_text", "source_area_text", "unit_tuple_evidence")):
        if not row.get("source_json_path") or not row.get("source_evidence_sha256"):
            raise ValueError("bounded source evidence requires source JSON path and hash")
        if _number(row.get("source_byte_start")) is None or _number(row.get("source_byte_end")) is None:
            raise ValueError("bounded source evidence requires byte spans")
        if not isinstance(row.get("source_evidence_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", row["source_evidence_sha256"]):
            raise ValueError("bounded source evidence requires a lowercase SHA256 digest")
    if row.get("truncated_char_count") is not None and (not isinstance(row["truncated_char_count"], int) or isinstance(row["truncated_char_count"], bool) or row["truncated_char_count"] < 0):
        raise ValueError("truncated_char_count must be a nonnegative integer")
    for field in ("evidence_fields", "evidence_oversized_fields"):
        value = row.get(field)
        if value is not None and (not isinstance(value, list) or any(not isinstance(x, str) or len(x) > 80 for x in value)):
            raise ValueError(f"{field} must be a bounded list of approved field paths")
    truncated = row.get("evidence_truncated_char_count")
    if truncated is not None and (not isinstance(truncated, int) or isinstance(truncated, bool) or truncated < 0):
        raise ValueError("evidence_truncated_char_count must be a nonnegative integer")
    for field in ("current_area_m2", "semantic_review_confidence"):
        if row.get(field) is not None and _number(row[field]) is None:
            raise ValueError(f"{field} must be finite numeric or null")
    for field in ("current_source_group", "current_population_group", "current_status", "prior_population_group",
                  "prior_modeling_group", "prior_decision", "prior_disposition", "quarantine_status",
                  "semantic_review_label", "semantic_rule", "avm_eligibility", "quality_eligibility",
                  "identity_eligibility", "price_quality", "target_quality", "price_outlier_reason"):
        value = row.get(field)
        if value is not None and (not isinstance(value, str) or len(value) > 200):
            raise ValueError(f"{field} must be a bounded category string or null")
    if row.get("current_source_group") not in (None, "development", "research"):
        raise ValueError("current_source_group is outside the fixed cohort vocabulary")
    if row.get("selected_for_development") is not None and not isinstance(row["selected_for_development"], bool):
        raise ValueError("selected_for_development must be boolean or null")
    reason = row.get("quality_reason")
    if reason is not None and not ((isinstance(reason, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:._/-]{0,159}", reason)) or
                                   (isinstance(reason, list) and all(isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:._/-]{0,159}", x) for x in reason))):
        raise ValueError("quality_reason must contain stable reason codes only")
    correction_history = row.get("applied_correction_history")
    if correction_history is not None:
        if not isinstance(correction_history, list) or len(correction_history) > 1:
            raise ValueError("applied_correction_history must be a zero/one-event list")
        for event in correction_history:
            if not isinstance(event, dict) or set(event) != {"status", "verdict", "source_listing_id", "source_snapshot_path", "source_snapshot_sha256"}:
                raise ValueError("applied correction event has unexpected metadata fields")
            for key in ("status", "verdict", "source_listing_id", "source_snapshot_path"):
                if event.get(key) is not None and (not isinstance(event[key], str) or len(event[key]) > 320):
                    raise ValueError("applied correction event metadata is not a bounded string")
            digest = event.get("source_snapshot_sha256")
            if digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError("applied correction event snapshot hash is invalid")
    categories = {
        "price_scope": {"single", "multiple", "range", "installment", "per_area", "rent", "commercial", "multiunit", "ambiguous", "unknown"},
        "area_scope": {"single_unit", "range", "combined_multiple_units", "per_area_denominator", "land_or_nonresidential", "ambiguous", "unknown"},
        "binding": {"same_unit", "different_unit", "unbound", "conflicting", "unknown"},
        "sale_or_rent": {"sale", "rent", "both", "conflict", "uncertain", "unknown"},
        "property_use": {"residential", "commercial", "mixed", "conflict", "uncertain", "unknown"},
        "title_summary_body_match": {"match", "conflict", "unknown", "not_available"},
        "project_identity_status": {"match", "conflict", "unknown", "not_available"},
        "tower_identity_status": {"match", "conflict", "unknown", "not_available"},
        "building_identity_status": {"match", "conflict", "unknown", "not_available"},
    }
    for field, values in categories.items():
        if row.get(field) is not None and row[field] not in values:
            raise ValueError(f"target evidence {field} is outside the closed category vocabulary")
    for field in ("source_json_path", "current_version_id", "current_source_path", "current_target_status", "source_parser_version", "source_snapshot_path", "unit_tuple_extraction_method", "metadata_city", "coordinate_city", "metadata_project_id", "coordinate_project_id", "metadata_tower_id", "metadata_building_id", "project_identity_status", "tower_identity_status", "building_identity_status"):
        if row.get(field) is not None and not isinstance(row[field], str):
            raise ValueError(f"target evidence {field} must be a string or null")
    for field in ("source_byte_start", "source_byte_end", "unit_tuple_source_row", "current_record_version_count"):
        if row.get(field) is not None and (not isinstance(row[field], int) or isinstance(row[field], bool) or row[field] < 0):
            raise ValueError(f"target evidence {field} must be a nonnegative integer")
    for key in ("price_tokens", "area_tokens", "legacy_price_flags"):
        value = row.get(key)
        if value is not None and (not isinstance(value, list) or any(not isinstance(v, str) or len(v) > 160 for v in value)):
            raise ValueError(f"{key} must be a bounded list of token/code strings")
    unit_count = row.get("unit_count")
    if unit_count is not None and (not isinstance(unit_count, int) or isinstance(unit_count, bool) or unit_count < 1):
        raise ValueError("unit_count must be a positive integer or null")


def run_full_population(*, covariate_packet: Path, covariate_receipt: Path,
                        covariate_root_gate: Path, scope_manifest: Path,
                        identity_review: Path, target_packet: Path,
                        target_receipt: Path, target_root_gate: Path,
                        target_review: Path, out_dir: Path) -> dict[str, Any]:
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite published QA output: {out_dir}")
    cov_receipt, cov_gate, _ = _verify_covariate_gate(
        covariate_packet, covariate_receipt, covariate_root_gate, scope_manifest, identity_review
    )
    scope_gate_entry = cov_gate["scope_manifest"]
    scope = _load_scope_manifest(scope_manifest, scope_gate_entry["sha256"])
    target_rec, target_gate, _ = _verify_target_gate(
        target_packet, target_receipt, target_root_gate, scope_manifest, target_review
    )

    cov_rows = _read_jsonl(covariate_packet, COVARIATE_ROW_KEYS, "covariate packet")
    source_record_count = int(cov_gate["permitted_rows"])
    if len(cov_rows) != source_record_count:
        raise ValueError("covariate packet row count differs from root-approved source population")
    cov_by_index: dict[int, dict[str, Any]] = {}
    for row in cov_rows:
        index = row.get("record_index")
        if not isinstance(index, int) or isinstance(index, bool) or index in cov_by_index:
            raise ValueError("covariate packet record_index missing or duplicated")
        if row.get("source_sha256") != SOURCE_SHA256:
            raise ValueError("covariate record source hash mismatch")
        if any(not isinstance(row.get(k), int) or isinstance(row.get(k), bool) for k in ("byte_start", "byte_end")) or row["byte_start"] >= row["byte_end"]:
            raise ValueError("covariate record source span missing or invalid")
        if not isinstance(row.get("heldout_masked"), bool):
            raise ValueError("covariate record mask must be boolean")
        for alias_key in ("provenance_quality_listing_id", "provenance_quality_observation_id"):
            if row.get(alias_key) is not None and not isinstance(row[alias_key], str):
                raise ValueError(f"covariate {alias_key} must be a string or null")
        expected_mask = (
            row.get("observation_id") in scope["observation_id"]
            or row.get("source_listing_id") in scope["source_listing_id"]
            or row.get("property_cluster_id") in scope["property_cluster_id"]
            or row.get("provenance_quality_observation_id") in scope["observation_id"]
            or row.get("provenance_quality_listing_id") in scope["source_listing_id"]
        )
        if row["heldout_masked"] != expected_mask:
            raise ValueError(f"covariate record {index} mask differs from protected ID/listing/cluster union")
        if any(key in row for key in ("asking_price_vnd", "price_vnd", "price_per_sqm_vnd", "raw_price_text", "description", "title", "unit_tuple_evidence")):
            raise ValueError(f"covariate record {index} contains a target or source evidence field")
        for key in COVARIATE_FIELDS:
            if key not in row or row[key] is None:
                continue
            if key in COVARIATE_STRING_FIELDS:
                if not isinstance(row[key], str):
                    raise ValueError(f"covariate {key} must be a string or null")
            elif key in COVARIATE_BOOL_FIELDS:
                if not isinstance(row[key], bool):
                    raise ValueError(f"covariate {key} must be a boolean or null")
            elif _number(row[key]) is None:
                raise ValueError(f"covariate {key} must be finite numeric or null")
        if "area_m2" not in row:
            raise ValueError(f"area_m2 coverage absent for row {index}")
        cov_by_index[index] = row
    if set(cov_by_index) != set(range(source_record_count)):
        raise ValueError("covariate record indices are not contiguous source row instances")
    masked_rows = sum(row["heldout_masked"] for row in cov_rows)
    if masked_rows != target_gate.get("protected_rows", target_gate.get("protected_record_count")):
        raise ValueError("covariate packet protected alias union count mismatch")

    target_rows = _read_jsonl(target_packet, TARGET_ROW_KEYS, "nonheldout target evidence packet")
    permitted_target_rows = target_gate.get("permitted_rows", target_gate.get("permitted_record_count"))
    if len(target_rows) != permitted_target_rows:
        raise ValueError("target evidence packet row count differs from root-approved scope")
    target_by_index: dict[int, dict[str, Any]] = {}
    for row in target_rows:
        index = row.get("record_index")
        if not isinstance(index, int) or isinstance(index, bool) or index in target_by_index:
            raise ValueError("target evidence record_index missing or duplicated")
        cov = cov_by_index.get(index)
        if cov is None or cov["heldout_masked"]:
            raise ValueError("target evidence includes an absent/protected source row")
        _validate_target_row(row, cov)
        target_by_index[index] = row
    expected_target_indices = {index for index, row in cov_by_index.items() if not row["heldout_masked"]}
    if set(target_by_index) != expected_target_indices:
        raise ValueError("target evidence rows do not exactly match allowed nonheldout source row instances")

    obs_counts = Counter(str(row.get("observation_id") or "") for row in cov_rows)
    flags: list[dict[str, Any]] = []
    for row in cov_rows:
        if not row.get("observation_id") or obs_counts[str(row.get("observation_id") or "")] != 1:
            _add_flag(flags, row, "DUPLICATE_OBSERVATION_ID", "ERROR", details={"count": obs_counts[str(row.get("observation_id") or "")]}, source_confirmation_needed=True)
        if not row.get("source_listing_id"):
            _add_flag(flags, row, "LISTING_ID_MISSING", "WARNING", details={"field": "source_listing_id"})
        if not row.get("property_cluster_id"):
            _add_flag(flags, row, "PROPERTY_CLUSTER_ID_MISSING", "WARNING", details={"field": "property_cluster_id"})

    listing_groups: dict[str, list[dict[str, Any]]] = {}
    cluster_groups: dict[str, list[dict[str, Any]]] = {}
    for row in cov_rows:
        if row.get("source_listing_id"):
            listing_groups.setdefault(str(row["source_listing_id"]), []).append(row)
        if row.get("property_cluster_id"):
            cluster_groups.setdefault(str(row["property_cluster_id"]), []).append(row)
    for group_name, groups, rule in (
        ("listing", listing_groups, "LISTING_IDENTITY_METADATA_INCONSISTENT"),
        ("cluster", cluster_groups, "CLUSTER_IDENTITY_METADATA_INCONSISTENT"),
    ):
        for group_id, members in groups.items():
            conflicts = {
                field: sorted({str(r[field]) for r in members if r.get(field) not in (None, "")})
                for field in ("city", "project_id")
            }
            conflicts = {field: values for field, values in conflicts.items() if len(values) > 1}
            if conflicts:
                for member in members:
                    _add_flag(flags, member, rule, "REVIEW", details={"group_type": group_name, "group_id": group_id, "conflicts": conflicts})

    token_counts: Counter[str] = Counter()
    robust_values: dict[str, dict[str, list[tuple[int, float]]]] = {"source": {}, "current": {}}
    same_unit_groups: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    # All covariate checks run over each permitted row; protected targets remain absent.
    for index, cov in cov_by_index.items():
        area = _number(cov.get("area_m2"))
        if area is None or area <= 0:
            _add_flag(flags, cov, "AREA_NUMERIC_OR_UNIT_INVALID", "ERROR", details={"field": "area_m2"}, source_confirmation_needed=True)
        elif area < 10 or area > 500:
            _add_flag(flags, cov, "AREA_OUTSIDE_PREDECLARED_RANGE_REVIEW", "WARNING", details={"area_m2": area, "thresholds_m2": [10, 500]})
        bedrooms, bathrooms = _number(cov.get("bedrooms")), _number(cov.get("bathrooms"))
        if bedrooms is not None and (bedrooms == 0 or bedrooms > 5):
            _add_flag(flags, cov, "BEDROOMS_IMPLAUSIBLE_REVIEW", "WARNING", details={"bedrooms": bedrooms, "preexisting_threshold": "==0 or >5"})
        if bathrooms is not None and bathrooms > 5:
            _add_flag(flags, cov, "BATHROOMS_IMPLAUSIBLE_REVIEW", "WARNING", details={"bathrooms": bathrooms, "preexisting_threshold": ">5"})
        for field in ("provenance_raw_parser_version", "provenance_raw_snapshot_path", "source_path", "source_sha256"):
            if not cov.get(field):
                _add_flag(flags, cov, "PROVENANCE_MISSING", "WARNING", details={"field": field})
        if cov.get("unit_tuple_area_m2") is not None:
            tuple_area = _number(cov.get("unit_tuple_area_m2"))
            if tuple_area is None or tuple_area <= 0:
                _add_flag(flags, cov, "AREA_NUMERIC_OR_UNIT_INVALID", "ERROR", details={"field": "unit_tuple_area_m2"}, source_confirmation_needed=True)

        target = target_by_index.get(index)
        if target is None:
            if not cov["heldout_masked"]:
                raise ValueError(f"nonheldout covariate row {index} is missing approved target evidence")
            continue
        source_price = _number(target.get("source_asking_price_vnd"))
        current_price = _number(target.get("current_asking_price_vnd"))
        tuple_price = _number(target.get("unit_tuple_price_vnd"))
        if source_price is None or source_price <= 0:
            _add_flag(flags, cov, "PRICE_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="source", details={"field": "source_asking_price_vnd"}, source_confirmation_needed=True)
        if current_price is not None and current_price <= 0 or (target.get("current_source_group") is not None and current_price is None):
            _add_flag(flags, cov, "PRICE_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="current", details={"field": "current_asking_price_vnd", "coverage": "current_record_price_missing_or_invalid"}, source_confirmation_needed=True)
        if source_price is not None and tuple_price is not None and abs(tuple_price-source_price) > max(1.0, abs(source_price)*0.01):
            _add_flag(flags, cov, "SOURCE_TARGET_FIELD_CONFLICT_REVIEW", "REVIEW", target_version="source_pair", details={"relative_difference": abs(tuple_price-source_price)/max(abs(source_price),1), "binding_status": "UNAVAILABLE"}, source_confirmation_needed=True)
        if target.get("evidence_oversized_fields"):
            _add_flag(flags, cov, "SOURCE_EVIDENCE_SPAN_OVERSIZED_REVIEW", "REVIEW", target_version="source", details={"field_paths": target["evidence_oversized_fields"], "omitted_character_count": target.get("evidence_truncated_char_count")}, source_confirmation_needed=True)
        adverse_reason_codes = {
            "missing_or_non_positive_total_price", "extreme_derived_price_per_m2",
            "combined_apartment_area_is_not_single_unit_area", "listing_semantics_quarantined",
            "land_listing_area_is_not_apartment_area",
        }
        adverse_codes = []
        for field in ("semantic_review_label", "avm_eligibility", "quality_eligibility", "identity_eligibility",
                      "quality_reason", "price_quality", "price_outlier_reason"):
            value = target.get(field)
            values = value if isinstance(value, list) else [value]
            for code in values:
                if field == "semantic_review_label" and code == "multi_unit":
                    adverse_codes.append({"field": field, "code": code})
                elif field in {"avm_eligibility", "quality_eligibility", "identity_eligibility"} and code == "quarantine":
                    adverse_codes.append({"field": field, "code": code})
                elif field == "price_quality" and code in {"suspicious", "misparsed"}:
                    adverse_codes.append({"field": field, "code": code})
                elif field in {"quality_reason", "price_outlier_reason"} and code in adverse_reason_codes:
                    adverse_codes.append({"field": field, "code": code})
        if adverse_codes:
            _add_flag(flags, cov, "LEGACY_ADVERSE_CODE_REVIEW", "REVIEW", target_version="source", details={"adverse_codes": adverse_codes}, source_confirmation_needed=True)
        current_area = _number(target.get("current_area_m2"))
        if target.get("current_source_group") is not None and (current_area is None or current_area <= 0):
            _add_flag(flags, cov, "AREA_NUMERIC_OR_UNIT_INVALID", "ERROR", target_version="current", details={"field": "current_area_m2"}, source_confirmation_needed=True)
        elif current_area is not None and area is not None and area > 0 and abs(current_area-area) > max(0.75, area*0.01):
            _add_flag(flags, cov, "CURRENT_SOURCE_VERSION_AREA_DIFFERS", "REVIEW", target_version="cross_version", details={"historical_area_m2": area, "current_area_m2": current_area})
        if area is not None and area > 0:
            for version, price in (("source", source_price), ("current", current_price)):
                if price is None or price <= 0:
                    continue
                ppsqm = price / area
                city = str(cov.get("city") or "UNKNOWN")
                robust_values.setdefault(version, {}).setdefault(city, []).append((index, ppsqm))
                if ppsqm < 1_000_000 or ppsqm >= 500_000_000:
                    _add_flag(flags, cov, "PRICE_PER_SQM_EXTREME_REVIEW", "REVIEW", target_version=version, details={"price_per_sqm_vnd": ppsqm})
                if version == "source" and target.get("display_price_per_sqm_independent") is True and _number(target.get("display_price_per_sqm_vnd")) is not None:
                    displayed = float(target["display_price_per_sqm_vnd"])
                    if abs(ppsqm - displayed) / max(abs(displayed), 1.0) > 0.05:
                        _add_flag(flags, cov, "DERIVED_PRICE_PER_SQM_DISPLAY_DISAGREEMENT", "WARNING", target_version=version, details={"derived": ppsqm, "displayed": displayed, "relative_tolerance": 0.05, "independent_source_display": True}, source_confirmation_needed=True)
        tuple_area = _number(target.get("unit_tuple_area_m2"))
        if tuple_price is not None and source_price is not None and source_price > 0 and abs(tuple_price - source_price) / max(abs(source_price), 1.0) > 0.01:
            _add_flag(flags, cov, "PRICE_PAIR_SOURCE_DISAGREEMENT", "REVIEW", target_version="source", details={"tuple_price_vnd": tuple_price, "primary_price_vnd": source_price, "binding_status": target.get("binding", "UNAVAILABLE")}, source_confirmation_needed=True)
        if tuple_area is not None and area is not None and area > 0 and abs(tuple_area - area) > max(0.75, area * 0.01):
            _add_flag(flags, cov, "AREA_PAIR_SOURCE_DISAGREEMENT", "REVIEW", target_version="source", details={"tuple_area_m2": tuple_area, "primary_area_m2": area, "binding_status": target.get("binding", "UNAVAILABLE")}, source_confirmation_needed=True)
        tuple_source_row = target.get("unit_tuple_source_row")
        if tuple_source_row is not None and cov.get("source_listing_id"):
            same_unit_groups.setdefault((str(cov["source_listing_id"]), str(tuple_source_row)), []).append((cov, target))
        if tuple_price is not None and tuple_price > 0 and tuple_area is not None and tuple_area > 0:
            tuple_ppsqm = tuple_price / tuple_area
            if tuple_ppsqm < 1_000_000 or tuple_ppsqm >= 500_000_000:
                _add_flag(flags, cov, "PRICE_PER_SQM_EXTREME_REVIEW", "REVIEW", target_version="unit_tuple", details={"price_per_sqm_vnd": tuple_ppsqm})
        _target_scope_markers(target, flags, cov, "source", token_counts)
        applied_history = target.get("applied_correction_history") or []
        if source_price is not None and current_price is not None and abs(source_price - current_price) > max(1.0, abs(source_price) * 0.01) and not applied_history:
            _add_flag(flags, cov, "CURRENT_SOURCE_VERSION_TARGET_DIFFERS", "REVIEW", target_version="cross_version", details={
                "relative_difference": abs(source_price-current_price)/abs(source_price),
                "prior_correction_status": "NOT_ADJUDICATED", "new_error_claimed": False,
            }, source_confirmation_needed=True)

    for (listing_id, unit_key), group in same_unit_groups.items():
        source_pairs = {(item.get("source_asking_price_vnd"), item.get("unit_tuple_price_vnd"), item.get("unit_tuple_area_m2")) for _, item in group}
        if len(group) > 1 and len(source_pairs) > 1:
            for cov, _ in group:
                _add_flag(flags, cov, "DUPLICATE_LISTING_UNIT_PRICE_CONFLICT", "REVIEW", target_version="source", details={"unit_binding": unit_key, "listing_id": listing_id, "member_count": len(group)}, source_confirmation_needed=True)

    robust_stats: dict[str, dict[str, dict[str, float]]] = {}
    for version, cities in robust_values.items():
        robust_stats[version] = {}
        for city, values in cities.items():
            logs = [math.log10(value) for _, value in values if value > 0]
            if len(logs) >= 30:
                median = statistics.median(logs)
                mad = statistics.median(abs(value - median) for value in logs)
                if mad > 0:
                    robust_stats[version][city] = {"median_log10": median, "mad_log10": mad, "support": float(len(logs))}
        for city, values in cities.items():
            st = robust_stats[version].get(city)
            if not st:
                continue
            for index, value in values:
                z = 0.6745 * (math.log10(value) - st["median_log10"]) / st["mad_log10"]
                if abs(z) >= 5:
                    _add_flag(flags, cov_by_index[index], "CITY_ROBUST_PRICE_PER_SQM_REVIEW", "REVIEW", target_version=version, details={"robust_log10_z": z, "city_support": st["support"]})

    flags_by_row: dict[int, list[str]] = {}
    for flag in flags:
        flags_by_row.setdefault(flag["row_id"], []).append(flag["rule_id"])
    ledger = []
    for index in range(source_record_count):
        cov = cov_by_index[index]
        target = target_by_index.get(index)
        masked = cov["heldout_masked"]
        coverage = {
            "observation_id": "AVAILABLE" if cov.get("observation_id") else "UNAVAILABLE",
            "source_listing_id": "AVAILABLE" if cov.get("source_listing_id") else "UNAVAILABLE",
            "property_cluster_id": "AVAILABLE" if cov.get("property_cluster_id") else "UNAVAILABLE",
            "area_m2": "AVAILABLE" if cov.get("area_m2") is not None else "UNAVAILABLE",
            "bedrooms": "AVAILABLE" if cov.get("bedrooms") is not None else "UNAVAILABLE",
            "bathrooms": "AVAILABLE" if cov.get("bathrooms") is not None else "UNAVAILABLE",
            "city": "AVAILABLE" if cov.get("city") else "UNAVAILABLE",
            "project_id": "AVAILABLE" if cov.get("project_id") else "UNAVAILABLE",
            "source_price": "NOT_CLEARED" if masked else "AVAILABLE" if target and target.get("source_asking_price_vnd") is not None else "UNAVAILABLE",
            "current_price": "NOT_CLEARED" if masked else "AVAILABLE" if target and target.get("current_asking_price_vnd") is not None else "UNAVAILABLE",
            "source_evidence": "NOT_CLEARED" if masked else "AVAILABLE" if target and any(target.get(k) is not None for k in ("source_price_text", "source_area_text", "unit_tuple_evidence")) else "UNAVAILABLE",
        }
        for field in sorted(COVARIATE_FIELDS):
            coverage.setdefault(field, "AVAILABLE" if cov.get(field) is not None else "UNAVAILABLE")
        coverage.update({
            "target_row_instance": "NOT_CLEARED" if masked else "AVAILABLE" if target else "UNAVAILABLE",
            "current_source_price": "NOT_CLEARED" if masked else "AVAILABLE" if target and target.get("current_asking_price_vnd") is not None else "NOT_IN_CURRENT_VALUE_COHORT" if target and target.get("current_source_group") is None else "UNAVAILABLE",
            "current_source_area": "NOT_CLEARED" if masked else "AVAILABLE" if target and target.get("current_area_m2") is not None else "NOT_IN_CURRENT_VALUE_COHORT" if target and target.get("current_source_group") is None else "UNAVAILABLE",
        })
        vals = {"source_asking_price_vnd": None, "current_asking_price_vnd": None} if masked else {
            "source_asking_price_vnd": target.get("source_asking_price_vnd") if target else None,
            "current_asking_price_vnd": target.get("current_asking_price_vnd") if target else None,
        }
        ledger.append({
            "row_id": index, "observation_id": cov.get("observation_id"), "source_listing_id": cov.get("source_listing_id"),
            "source_byte_start": cov.get("byte_start"), "source_byte_end": cov.get("byte_end"),
            "property_cluster_id": cov.get("property_cluster_id"), "heldout_masked": masked,
            "current_membership": None if not target else {
                "population_group": target.get("current_population_group"),
                "selected_for_development": target.get("selected_for_development"),
                "current_status": target.get("current_status"),
                "prior_population_group": target.get("prior_population_group"),
                "prior_modeling_group": target.get("prior_modeling_group"),
                "prior_decision": target.get("prior_decision"),
                "prior_disposition": target.get("prior_disposition"),
                "quarantine_status": target.get("quarantine_status"),
                "applied_correction_history": target.get("applied_correction_history", []),
                "current_source_group": target.get("current_source_group"),
            },
            "covariate_status": "AUDITED" if all(coverage[key] != "UNAVAILABLE" for key in ("area_m2", "observation_id")) else "PARTIALLY_AUDITED",
            "field_coverage": coverage, "targets": vals,
            "flag_rule_ids": flags_by_row.get(index, []),
            "screening_status": "NOT_FLAGGED" if not flags_by_row.get(index) else "FLAGGED_NOT_ADJUDICATED",
            "source_verdict": None, "verdict": None,
        })

    patterns = {
        "rule_counts": dict(sorted(Counter(f["rule_id"] for f in flags).items())),
        "parser_versions": dict(Counter(str(r.get("provenance_raw_parser_version") or "UNKNOWN") for r in cov_rows)),
        "source_paths": dict(Counter(str(r.get("provenance_raw_snapshot_path") or r.get("source_path") or "UNKNOWN") for r in cov_rows)),
        "cities": dict(Counter(str(r.get("city") or "UNKNOWN") for r in cov_rows)),
        "projects": dict(Counter(str(r.get("project_id") or "UNKNOWN") for r in cov_rows)),
        "observation_types": dict(Counter(str(r.get("observation_type") or "UNKNOWN") for r in cov_rows)),
        "source_types": dict(Counter(str(r.get("source") or "UNKNOWN") for r in cov_rows)),
        "evidence_token_patterns": dict(sorted(token_counts.items())),
        "robust_city_stats": robust_stats,
        "authorized_correction_price_drift_suppressed_count": sum(
            bool((target.get("applied_correction_history") or []))
            and _number(target.get("source_asking_price_vnd")) is not None
            and _number(target.get("current_asking_price_vnd")) is not None
            and abs(float(target["source_asking_price_vnd"]) - float(target["current_asking_price_vnd"]))
                > max(1.0, abs(float(target["source_asking_price_vnd"])) * 0.01)
            for target in target_by_index.values()
        ),
    }
    summary = {
        "run_id": "full_population_integrity_stage1_unified_attempt_002",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": SOURCE_SHA256, "source_rows": len(cov_rows),
        "heldout_alias_union_masked": masked_rows,
        "nonheldout_target_rows": len(target_rows), "flag_count": len(flags),
        "covariate_producer_receipt_sha256": _sha256(covariate_receipt),
        "covariate_root_gate_sha256": _sha256(covariate_root_gate),
        "target_producer_receipt_sha256": _sha256(target_receipt),
        "target_root_gate_sha256": _sha256(target_root_gate),
        "status": "SCREENING_ONLY_NO_SOURCE_ADJUDICATION",
        "model_fit_or_performance_metrics_run": False, "trusted_7023_modified": False,
        "protected_price_or_financial_evidence_decoded": False,
    }
    out_dir.mkdir(parents=True)
    for name, payload in {
        "summary.json": summary, "row_ledger.json": {"rows": ledger},
        "flag_queue.json": {"flags": flags}, "pattern_counts.json": patterns,
        "rule_registry.json": RULE_REGISTRY,
    }.items():
        (out_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--covariate-inventory", type=Path, required=True)
    parser.add_argument("--covariate-receipt", type=Path, required=True)
    parser.add_argument("--covariate-root-gate", type=Path, required=True)
    parser.add_argument("--scope-manifest", type=Path, required=True)
    parser.add_argument("--identity-review", type=Path, required=True)
    parser.add_argument("--target-evidence", type=Path, required=True)
    parser.add_argument("--target-receipt", type=Path, required=True)
    parser.add_argument("--target-root-gate", type=Path, required=True)
    parser.add_argument("--target-review", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FINAL_OUT)
    args = parser.parse_args()
    print(json.dumps(run_full_population(
        covariate_packet=args.covariate_inventory,
        covariate_receipt=args.covariate_receipt,
        covariate_root_gate=args.covariate_root_gate,
        scope_manifest=args.scope_manifest,
        identity_review=args.identity_review,
        target_packet=args.target_evidence,
        target_receipt=args.target_receipt,
        target_root_gate=args.target_root_gate,
        target_review=args.target_review,
        out_dir=args.out_dir,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
