"""Build target-free population inventory with identity-first field access."""

from __future__ import annotations

import hashlib
import json
import mmap
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_v2_safe_loader import _decoded_string, _identity_value, _skip_value, _space, index_records, is_protected

BASE = Path("data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895")
SOURCE = BASE / "modeling_dataset.json"
CONTRACT = Path("mentor_submission/avm_research_v1/data/contracts/partitions.json")
OUT = Path("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001")
IDENTITY = {"observation_id", "source_listing_id", "property_cluster_id"}

# All emitted nonidentity fields are scalar numeric/enum/geospatial metadata.
# Text/evidence/URLs, nested objects, unit_tuple, prices, and unknown keys are skipped.
SAFE_TYPES: dict[str, set[type]] = {
    "area_m2": {int, float}, "bedrooms": {int, float}, "bathrooms": {int, float},
    "city": {str}, "district": {str}, "ward": {str},
    "latitude": {int, float}, "longitude": {int, float},
    "geo_point_id": {str}, "geo_status": {str}, "geo_coordinate_source": {str},
    "geo_feature_status": {str}, "coordinate_quality": {str},
    "coordinate_resolution_status": {str}, "avm_eligibility": {str},
    "quality_eligibility": {str}, "identity_eligibility": {str},
    "identity_status": {str}, "observation_type": {str},
    "observed_at_provenance": {str}, "project_id": {str},
    "project_match_confidence": {int, float}, "project_match_method": {str},
    "project_completion_year": {int, float}, "project_construction_start_year": {int, float},
    "project_handover_year": {int, float}, "project_land_area": {int, float},
    "project_num_floors": {int, float}, "project_num_towers": {int, float},
    "project_total_units": {int, float}, "property_cluster_confidence": {int, float},
    "semantic_review_confidence": {int, float}, "semantic_review_label": {str},
    "semantic_rule": {str}, "urban_rail_available": {bool},
    "commercial_land_share_3km": {int, float}, "cultural_pois_3km": {int, float},
    "distance_airport_m": {int, float}, "distance_coast_m": {int, float},
    "distance_cultural_poi_m": {int, float}, "distance_employment_cluster_m": {int, float},
    "distance_hospital_m": {int, float}, "distance_industrial_zone_m": {int, float},
    "distance_lake_m": {int, float}, "distance_major_road_m": {int, float},
    "distance_mall_m": {int, float}, "distance_operational_urban_rail_m": {int, float},
    "distance_park_m": {int, float}, "distance_primary_center_m": {int, float},
    "distance_railway_station_m": {int, float}, "distance_river_m": {int, float},
    "distance_school_m": {int, float}, "distance_secondary_center_m": {int, float},
    "distance_tourist_attraction_m": {int, float}, "distance_university_m": {int, float},
    "elevation_m": {int, float}, "employment_poi_density_3km": {int, float},
    "flood_risk_score": {int, float}, "green_share_1km": {int, float},
    "hospitals_2km": {int, float}, "hotels_3km": {int, float},
    "industrial_land_share_3km": {int, float}, "malls_3km": {int, float},
    "nightlight_mean_1km": {int, float}, "parks_1km": {int, float},
    "poi_density_1km": {int, float}, "poi_diversity_1km": {int, float},
    "population_density_1km": {int, float}, "road_density_1km": {int, float},
    "schools_1km": {int, float}, "tourist_attractions_3km": {int, float},
    "universities_3km": {int, float}, "urban_rail_stations_2km": {int, float},
    "water_share_1km": {int, float},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scalar_value(data: mmap.mmap, start: int, end: int) -> tuple[bool, Any]:
    # Containers remain opaque; even selected names are decoded only as scalars.
    if data[start] in (ord("{"), ord("[")):
        return False, None
    return True, json.loads(data[start:end])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    contract_rows = json.loads(CONTRACT.read_text(encoding="utf-8"))["records"]
    held = [r for r in contract_rows if r["partition"] in {"validation", "test"}]
    obs = {r["observation_id"] for r in held}
    listings = {r["source_listing_id"] for r in held}
    clusters = {r["property_cluster_id"] for r in held}
    contract_sha = sha256(CONTRACT)

    # Stage 1 has already indexed each source row and verified all identities.
    indexed = index_records(SOURCE)
    if len(indexed) != 11495:
        raise ValueError("source_population_row_count_mismatch")

    scope = {
        "schema_version": "avm.protected-scope-manifest.v1",
        "source_contract_path": CONTRACT.as_posix(), "source_contract_sha256": contract_sha,
        "partition_rule": "validation_or_test", "protected_observation_ids": sorted(obs),
        "protected_listing_ids": sorted(listings), "protected_property_cluster_ids": sorted(clusters),
        "protected_contract_rows": len(held), "protected_observation_count": len(obs),
        "protected_listing_count": len(listings), "protected_cluster_count": len(clusters),
        "source_row_protection_rule": "identity OR listing OR property-cluster match; apply before any covariate decode",
        "protected_rows_have_only_identity_fields": True,
    }
    scope_path = OUT / "protected_scope_manifest.json"
    scope_path.write_text(json.dumps(scope, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fields_seen: set[str] = set()
    decoded_counts: dict[str, int] = {field: 0 for field in SAFE_TYPES}
    type_mismatch_counts: dict[str, int] = {}
    protected_rows = 0
    non_scalar_counts: dict[str, int] = {}
    duplicate_nonidentity_fields = 0
    output_path = OUT / "covariate_inventory.jsonl"
    source_sha = sha256(SOURCE)
    with SOURCE.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data, output_path.open("w", encoding="utf-8", newline="\n") as out:
        for i, item in enumerate(indexed):
            ident = item.identity
            protected = is_protected(ident, observation_ids=obs, listing_ids=listings, cluster_ids=clusters)
            if protected:
                protected_rows += 1
            row: dict[str, Any] = {
                "record_index": i, "byte_start": item.start, "byte_end": item.end,
                "observation_id": ident["observation_id"], "source_listing_id": ident["source_listing_id"],
                "property_cluster_id": ident["property_cluster_id"], "heldout_masked": protected,
                "mask_reason": "identity_or_listing_or_cluster_match" if protected else None,
                "source_path": SOURCE.as_posix(), "source_sha256": source_sha,
            }
            pos = _space(data, item.start + 1)
            row_keys: set[str] = set()
            while data[pos] != ord("}"):
                key, pos = _decoded_string(data, pos)
                if key in row_keys:
                    duplicate_nonidentity_fields += 1
                    raise ValueError(f"duplicate_top_level_field:{key}")
                row_keys.add(key)
                fields_seen.add(key)
                pos = _space(data, pos)
                if data[pos] != ord(":"):
                    raise ValueError("expected_record_colon")
                value_start = _space(data, pos + 1)
                if key in IDENTITY:
                    _, pos = _identity_value(data, value_start)
                elif not protected and key in SAFE_TYPES:
                    value_end = _skip_value(data, value_start)
                    is_scalar, value = scalar_value(data, value_start, value_end)
                    if not is_scalar:
                        non_scalar_counts[key] = non_scalar_counts.get(key, 0) + 1
                    elif value is not None and type(value) not in SAFE_TYPES[key]:
                        type_mismatch_counts[key] = type_mismatch_counts.get(key, 0) + 1
                    else:
                        row[key] = value
                        decoded_counts[key] += 1
                    pos = value_end
                else:
                    pos = _skip_value(data, value_start)
                pos = _space(data, pos)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError("expected_record_separator")
                pos = _space(data, pos + 1)
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    receipt = {
        "schema_version": "avm.full-population-qa.access-receipt.v1",
        "status": "PASS" if len(indexed) == 11495 and protected_rows >= len(obs) else "FAIL",
        "phase": "COVARIATE_ONLY", "source_path": SOURCE.as_posix(), "source_sha256": source_sha,
        "source_bytes": SOURCE.stat().st_size, "source_record_count": len(indexed),
        "identity_lexer_path": "scripts/data_v2_safe_loader.py", "identity_lexer_sha256": sha256(Path("scripts/data_v2_safe_loader.py")),
        "producer_path": Path(__file__).as_posix(), "producer_sha256": sha256(Path(__file__)),
        "protected_scope_manifest_path": scope_path.as_posix(), "protected_scope_manifest_sha256": sha256(scope_path),
        "partition_contract_sha256": contract_sha, "identity_spans_path": (OUT / "identity_spans_target_free.jsonl").as_posix(),
        "identity_spans_sha256": sha256(OUT / "identity_spans_target_free.jsonl"), "covariate_inventory_path": output_path.as_posix(),
        "covariate_inventory_sha256": sha256(output_path), "inventory_rows": len(indexed),
        "protected_rows_identity_only": protected_rows, "unprotected_rows_covariate_decoded": len(indexed) - protected_rows,
        "protected_target_decode_count": 0, "all_target_decode_count": 0,
        "protected_free_text_decode_count": 0, "all_free_text_decode_count": 0,
        "decoded_whitelist": sorted(SAFE_TYPES), "decoded_field_counts": decoded_counts,
        "whitelist_type_mismatch_counts": type_mismatch_counts, "whitelist_non_scalar_counts": non_scalar_counts,
        "duplicate_top_level_nonidentity_fields": duplicate_nonidentity_fields,
        "top_level_source_fields_seen": sorted(fields_seen),
        "nonwhitelist_values": "LEXICALLY_SKIPPED", "nested_values": "LEXICALLY_SKIPPED",
        "raw_free_text_sources_opened": False,
    }
    (OUT / "covariate_producer_receipt_v1.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("status", "source_record_count", "protected_rows_identity_only", "unprotected_rows_covariate_decoded", "covariate_inventory_sha256", "all_target_decode_count", "all_free_text_decode_count")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
