"""Target-free, identity-first inventory for the complete frozen source population."""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import sys
import unicodedata
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_v2_safe_loader import _decoded_string, _identity_value, _skip_value, _space, index_records, is_protected

SOURCE = Path("data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json")
CONTRACT = Path("mentor_submission/avm_research_v1/data/contracts/partitions.json")
OUT = Path("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001")
IDENTITY = {"observation_id", "source_listing_id", "property_cluster_id"}
TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._/-]{0,159}$")
PATH_TOKEN = re.compile(r"^[A-Za-z0-9:._/\\-]{1,320}$")
CONFIGURATION = re.compile(r"^(?:studio|\d{1,2}[Pp][Nn](?:\d{1,2}[Ww][Cc])?)$", re.IGNORECASE)
ELIGIBILITY = {"clean", "eligible", "accepted", "rejected", "unknown", "not_clean", "not_eligible", "review_needed"}

NUMERIC = {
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
    "universities_3km", "urban_rail_stations_2km", "water_share_1km",
}
TOKEN_FIELDS = {
    "geo_point_id", "geo_status", "geo_coordinate_source", "geo_feature_status", "coordinate_quality",
    "coordinate_resolution_status", "identity_status", "observation_type", "project_id",
    "project_match_method", "source", "city", "district", "ward",
}
BOOL_FIELDS = {"urban_rail_available"}
TOP_FIELDS = NUMERIC | TOKEN_FIELDS | BOOL_FIELDS
NESTED_SCALARS = {
    "unit_tuple": {"area_m2": ("unit_tuple_area_m2", "number"),
                   "source_row": ("unit_tuple_source_row", "number"),
                   "extraction_method": ("unit_tuple_extraction_method", "token"),
                   "configuration": ("unit_tuple_configuration", "configuration")},
    "provenance": {"quality_listing_id": ("provenance_quality_listing_id", "token"),
                   "quality_observation_id": ("provenance_quality_observation_id", "token"),
                   "raw_parser_version": ("provenance_raw_parser_version", "token"),
                   "raw_snapshot_path": ("provenance_raw_snapshot_path", "path")},
    "project_metadata": {"source_project_id": ("project_metadata_source_project_id", "token"),
                          "status": ("project_metadata_status", "token"),
                          "completion_year": ("project_metadata_completion_year", "number"),
                          "construction_start_year": ("project_metadata_construction_start_year", "number"),
                          "handover_year": ("project_metadata_handover_year", "number"),
                          "land_area": ("project_metadata_land_area", "number"),
                          "num_floors": ("project_metadata_num_floors", "number"),
                          "num_towers": ("project_metadata_num_towers", "number"),
                          "total_units": ("project_metadata_total_units", "number")},
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def decode_allowed(data: mmap.mmap, start: int, end: int, domain: str) -> tuple[bool, Any]:
    if data[start] in (ord("{"), ord("[")):
        return False, None
    val = json.loads(data[start:end])
    if val is None:
        return True, None
    if domain == "number":
        return type(val) in (int, float) and math.isfinite(val), val
    if domain == "bool":
        return type(val) is bool, val
    if domain == "token":
        return isinstance(val, str) and bool(TOKEN.fullmatch(val)), val
    if domain == "path":
        return isinstance(val, str) and bool(PATH_TOKEN.fullmatch(val)), val
    if domain == "location":
        valid = isinstance(val, str) and 0 < len(val) <= 80 and all(
            unicodedata.category(c)[0] in {"L", "N", "M"} or c in " .'-()/" for c in val
        )
        return valid, val
    if domain == "configuration":
        return isinstance(val, str) and bool(CONFIGURATION.fullmatch(val)), val
    if domain == "eligibility":
        return isinstance(val, str) and val in ELIGIBILITY, val
    return False, None


def scan_nested(data: mmap.mmap, start: int, parent: str, outrow: dict[str, Any], counts: Counter[str]) -> int:
    """Scan one declared nested object; all undeclared leaves remain lexical skips."""
    cursor = _space(data, start)
    if data[cursor] != ord("{"):
        counts[parent + "__container_nonobject"] += 1
        return _skip_value(data, cursor)
    counts[parent + "__container_object"] += 1
    cursor = _space(data, cursor + 1)
    if data[cursor] == ord("}"):
        return cursor + 1
    seen: set[str] = set()
    allow = NESTED_SCALARS[parent]
    while True:
        key, cursor = _decoded_string(data, cursor)
        if key in seen:
            raise ValueError(f"duplicate_nested_field:{parent}.{key}")
        seen.add(key)
        counts[parent + "." + key + "__key_seen"] += 1
        cursor = _space(data, cursor)
        if data[cursor] != ord(":"):
            raise ValueError("expected_nested_colon")
        value_start = _space(data, cursor + 1)
        if key in allow:
            outkey, domain = allow[key]
            end = _skip_value(data, value_start)
            ok, val = decode_allowed(data, value_start, end, domain)
            if ok:
                outrow[outkey] = val
                counts[outkey] += 1
            else:
                counts[outkey + "__omitted_domain_or_container"] += 1
            cursor = end
        else:
            cursor = _skip_value(data, value_start)
        cursor = _space(data, cursor)
        if data[cursor] == ord("}"):
            return cursor + 1
        if data[cursor] != ord(","):
            raise ValueError("expected_nested_separator")
        cursor = _space(data, cursor + 1)


def atomic_json(path: Path, value: Any) -> None:
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = [OUT / n for n in ("covariate_inventory_v2.jsonl", "covariate_producer_receipt_v2.json")]
    if any(p.exists() for p in outputs):
        raise FileExistsError("v2_output_exists_refuse_overwrite")
    contract_rows = json.loads(CONTRACT.read_text(encoding="utf-8"))["records"]
    held = [r for r in contract_rows if r["partition"] in {"validation", "test"}]
    obs = {r["observation_id"] for r in held}
    listings = {r["source_listing_id"] for r in held}
    clusters = {r["property_cluster_id"] for r in held}
    contract_hash = sha(CONTRACT)
    indexed = index_records(SOURCE)
    if len(indexed) != 11495:
        raise ValueError("source_population_row_count_mismatch")
    source_hash = sha(SOURCE)
    identity_inv = OUT / "target_free_identity_inventory.json"
    identity_rows = OUT / "identity_spans_target_free.jsonl"
    review_path = OUT / "identity_alias_scope_review_receipt_v2.json"
    alias_rows_path = OUT / "identity_alias_inventory_v2.jsonl"
    scope_path = OUT / "protected_scope_manifest_v2.json"
    if not alias_rows_path.exists() or not scope_path.exists():
        raise FileNotFoundError("nested_identity_alias_scope_missing")
    review = json.loads(review_path.read_text(encoding="utf-8"))
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    if review.get("status") != "PASS" or review.get("source_sha256") != source_hash or review.get("partition_contract_sha256") != contract_hash:
        raise ValueError("identity_scope_review_pin_mismatch")
    if (review.get("source_bytes") != SOURCE.stat().st_size
            or review.get("identity_alias_inventory_sha256") != sha(alias_rows_path)
            or review.get("protected_scope_manifest_sha256") != sha(scope_path)):
        raise ValueError("identity_artifact_hash_pin_mismatch")
    if (scope.get("source_sha256") != source_hash
            or scope.get("partition_contract_sha256") != contract_hash
            or len(scope.get("protected_observation_ids", [])) != len(obs)
            or len(scope.get("protected_listing_ids", [])) != len(listings)
            or len(scope.get("protected_property_cluster_ids", [])) != len(clusters)):
        raise ValueError("nested_alias_scope_contract_mismatch")
    aliases = [json.loads(line) for line in alias_rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(aliases) != len(indexed) or any(r.get("record_index") != i for i, r in enumerate(aliases)):
        raise ValueError("nested_alias_index_row_mismatch")

    inventory_path = outputs[0]
    temp_inventory = inventory_path.with_name(inventory_path.name + ".tmp." + uuid.uuid4().hex)
    counts: Counter[str] = Counter()
    key_counts: Counter[str] = Counter()
    protected_rows = unprotected_rows = 0
    all_fields: set[str] = set()
    duplicate_fields = 0
    with SOURCE.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data, temp_inventory.open("w", encoding="utf-8", newline="\n") as out:
        for i, record in enumerate(indexed):
            ident = record.identity
            alias = aliases[i]
            if any(alias.get(k) != ident.get(k) for k in IDENTITY):
                raise ValueError("nested_alias_identity_alignment_mismatch")
            protected = bool(alias.get("heldout_masked"))
            protected_rows += int(protected)
            unprotected_rows += int(not protected)
            row: dict[str, Any] = {"record_index": i, "byte_start": record.start, "byte_end": record.end,
                "observation_id": ident["observation_id"], "source_listing_id": ident["source_listing_id"],
                "property_cluster_id": ident["property_cluster_id"], "heldout_masked": protected,
                "mask_reason": "contract_observation_listing_or_cluster_union" if protected else None,
                "source_path": SOURCE.as_posix(), "source_sha256": source_hash}
            pos = _space(data, record.start + 1)
            seen: set[str] = set()
            while data[pos] != ord("}"):
                key, pos = _decoded_string(data, pos)
                if key in seen:
                    duplicate_fields += 1
                    raise ValueError(f"duplicate_top_level_field:{key}")
                seen.add(key)
                all_fields.add(key)
                key_counts[key] += 1
                pos = _space(data, pos)
                if data[pos] != ord(":"):
                    raise ValueError("expected_record_colon")
                value_start = _space(data, pos + 1)
                if key in IDENTITY:
                    _, pos = _identity_value(data, value_start)
                elif key in TOP_FIELDS:
                    domain = "number" if key in NUMERIC else "bool" if key in BOOL_FIELDS else "location" if key in {"city", "district", "ward"} else "token"
                    end = _skip_value(data, value_start)
                    ok, val = decode_allowed(data, value_start, end, domain)
                    if ok:
                        row[key] = val
                        counts[key] += 1
                    else:
                        counts[key + "__omitted_domain_or_container"] += 1
                    pos = end
                elif key in NESTED_SCALARS:
                    pos = scan_nested(data, value_start, key, row, counts)
                else:
                    pos = _skip_value(data, value_start)
                pos = _space(data, pos)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError("expected_record_separator")
                pos = _space(data, pos + 1)
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")

    if protected_rows != scope["protected_source_records_after_nested_alias_union"]:
        raise ValueError("protected_alias_mask_count_mismatch")
    reconciliation = review["reconciliation"]
    if (reconciliation.get("mask_mismatch_count") != 0
            or reconciliation.get("missing_identity_count") != 0
            or reconciliation.get("duplicate_observation_id_count") != 0
            or reconciliation.get("identity_row_alignment_mismatch_count") != 0):
        raise ValueError("identity_scope_review_failed_closed")
    expected_unit_keys = ("area_m2", "configuration", "eligibility", "evidence", "extraction_method", "price_vnd", "source_row")
    if counts["unit_tuple__container_object"] != 436:
        raise ValueError("unit_tuple_container_count_changed_from_key_only_census")
    if any(counts[f"unit_tuple.{key}__key_seen"] != 436 for key in expected_unit_keys):
        raise ValueError("unit_tuple_child_key_counts_changed_from_key_only_census")

    receipt = {
        "schema_version": "avm.full-population-qa.covariate-producer.v2", "status": "PASS",
        "phase": "COVARIATE_ONLY", "source_path": SOURCE.as_posix(), "source_sha256": source_hash,
        "source_bytes": SOURCE.stat().st_size, "source_record_count": len(indexed),
        "identity_lexer_path": "scripts/data_v2_safe_loader.py", "identity_lexer_sha256": sha(Path("scripts/data_v2_safe_loader.py")),
        "producer_path": Path(__file__).as_posix(), "producer_sha256": sha(Path(__file__)),
        "scope_manifest_path": scope_path.as_posix(), "scope_manifest_sha256": sha(scope_path),
        "partition_contract_sha256": contract_hash, "identity_manifest_path": identity_inv.as_posix(),
        "identity_manifest_sha256": sha(identity_inv), "identity_spans_path": identity_rows.as_posix(),
        "identity_spans_sha256": sha(identity_rows), "identity_alias_inventory_path": alias_rows_path.as_posix(),
        "identity_alias_inventory_sha256": sha(alias_rows_path), "identity_review_receipt_path": review_path.as_posix(),
        "identity_review_receipt_sha256": sha(review_path), "inventory_path": inventory_path.as_posix(),
        "inventory_sha256": sha(temp_inventory), "inventory_rows": len(indexed),
        "protected_rows": protected_rows, "unprotected_rows": unprotected_rows,
        "protected_target_decode_count": 0, "all_target_decode_count": 0,
        "protected_raw_text_or_evidence_decode_count": 0, "all_free_text_or_evidence_decode_count": 0,
        "decoded_safe_fields": sorted(TOP_FIELDS), "decoded_nested_safe_paths": sorted(f"{p}.{c}" for p, m in NESTED_SCALARS.items() for c in m),
        "decoded_field_counts": dict(sorted(counts.items())), "top_level_field_presence_counts": dict(sorted(key_counts.items())), "top_level_fields_seen": sorted(all_fields),
        "duplicate_top_level_field_count": duplicate_fields,
        "nested_key_presence_counts": {k: v for k, v in sorted(counts.items()) if "__key_seen" in k or "__container" in k},
        "not_audited_fields": ["asking_price_vnd", "target_quality", "price_quality", "price_outlier_reason", "quality_reason", "avm_eligibility", "quality_eligibility", "identity_eligibility", "semantic_review_label", "semantic_rule", "semantic_review_confidence", "unit_tuple.price_vnd", "unit_tuple.evidence", "unit_tuple.eligibility"],
        "unknown_values_and_undeclared_nested_leaves": "LEXICALLY_SKIPPED",
        "price_fields_and_target_text": "LEXICALLY_SKIPPED", "raw_source_evidence_opened": False,
        "project_metadata_area_scope_warning": "project_metadata.land_area is project-level and must not be treated as apartment unit area_m2",
        "current_research_membership_crosswalk": "NOT_INCLUDED_IN_THIS_PACKET; join by observation_id in a separate target-free audit",
        "protected_source_quality_flags": "NOT_AUDITED",
    }
    receipt_tmp = outputs[1].with_name(outputs[1].name + ".tmp." + uuid.uuid4().hex)
    receipt_tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if any(p.exists() for p in outputs):
        raise FileExistsError("v2_output_appeared_before_commit")
    os.replace(temp_inventory, inventory_path)
    os.replace(receipt_tmp, outputs[1])
    print(json.dumps({"status": "PASS", "records": len(indexed), "protected_rows": protected_rows,
        "unprotected_rows": unprotected_rows, "inventory_sha256": sha(inventory_path),
        "receipt_sha256": sha(outputs[1])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
