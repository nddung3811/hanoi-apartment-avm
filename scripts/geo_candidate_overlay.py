"""Build a target-free GEO candidate overlay and missingness audit.

This CLI is deliberately separate from the locked protocol-v3 GEO overlay.  It
joins only by ``observation_id`` and keeps project-map coordinates in a
project-scope auxiliary artifact; they are never accepted as listing GEO.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "avm-geo34-candidate-overlay-v1"
COORDINATE_SCHEMA_VERSION = "avm-geo-coordinate-decisions-v1"
PROJECT_SCOPE_SCHEMA_VERSION = "avm-geo-project-scope-overlay-v1"
EXTERNAL_PLAN_SCHEMA_VERSION = "avm-geo-external-source-plan-v1"
GEO_SNAPSHOT = "vietnam-260916"
GEO_SCHEMA = "geo-v4"

BASELINE_FIELDS = (
    "distance_primary_center_m",
    "distance_major_road_m",
    "distance_airport_m",
    "distance_coast_m",
    "distance_lake_m",
    "distance_river_m",
    "poi_density_1km",
    "poi_diversity_1km",
    "road_density_1km",
    "parks_1km",
    "schools_1km",
    "hospitals_2km",
    "malls_3km",
    "urban_rail_stations_2km",
    "cultural_pois_3km",
)
ADDITIONAL_FIELDS = (
    "commercial_land_share_3km",
    "distance_cultural_poi_m",
    "distance_hospital_m",
    "distance_industrial_zone_m",
    "distance_mall_m",
    "distance_operational_urban_rail_m",
    "distance_park_m",
    "distance_railway_station_m",
    "distance_school_m",
    "distance_tourist_attraction_m",
    "distance_university_m",
    "employment_poi_density_3km",
    "green_share_1km",
    "hotels_3km",
    "industrial_land_share_3km",
    "tourist_attractions_3km",
    "universities_3km",
    "urban_rail_available",
    "water_share_1km",
)
ALL_FIELDS = BASELINE_FIELDS + ADDITIONAL_FIELDS
UNAVAILABLE_SOURCE_FIELDS = {
    "population_density_1km",
    "nightlight_mean_1km",
    "elevation_m",
    "flood_risk_score",
    "distance_secondary_center_m",
    "distance_employment_cluster_m",
}
STRICT_STATUSES = {
    "listing_valid": "accepted_existing_listing_coordinate",
    "project_map_proxy": "rejected_project_proxy",
    "project_city_mismatch": "rejected_city_mismatch",
    "project_map_point_cross_city": "rejected_cross_city_project_point",
    "unresolved": "unresolved_coordinate_evidence",
}
EXPECTED_HASHES = {
    "candidate_dataset": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",  # noqa: E501
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",  # noqa: E501
    "modeling_view": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",  # noqa: E501
    "snapshot_cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",  # noqa: E501
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def records_from(payload: Any, label: str) -> list[dict[str, Any]]:
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not all(
        isinstance(row, dict) for row in records
    ):
        raise ValueError(f"{label} must contain a records list")
    return records


def unique_records(
    records: list[dict[str, Any]], label: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in records:
        identifier = row.get("observation_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"{label} contains a row without observation_id")
        if identifier in result:
            raise ValueError(f"{label} contains duplicate observation_id {identifier}")
        result[identifier] = row
    return result


def accepted_listing_coordinate(row: dict[str, Any]) -> bool:
    latitude = finite_number(row.get("latitude"))
    longitude = finite_number(row.get("longitude"))
    provenance = row.get("geo_provenance")
    return bool(
        row.get("coordinate_quality") == "valid"
        and row.get("coordinate_resolution_status") == "listing_valid"
        and row.get("geo_coordinate_source") == "listing_valid"
        and latitude is not None
        and longitude is not None
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
        and isinstance(provenance, dict)
        and provenance.get("osm_snapshot") == GEO_SNAPSHOT
        and provenance.get("geo_schema_version") == GEO_SCHEMA
    )


def value_is_valid(field: str, value: Any) -> bool:
    if field == "urban_rail_available":
        return isinstance(value, bool)
    number = finite_number(value)
    if number is None:
        return False
    if field.endswith("_share_1km") or field.endswith("_share_3km"):
        return 0.0 <= number <= 1.0
    if field.endswith("_3km") or field.endswith("_2km") or field.endswith("_1km"):
        return number >= 0.0
    if field.startswith("distance_") or field.endswith("_density_3km"):
        return number >= 0.0
    return True


def missing_reason(
    *, field: str, raw_status: str | None, raw_value: Any, strict: bool
) -> str | None:
    if not strict:
        return {
            "project_map_proxy": "coordinate_not_accepted_project_map_proxy",
            "project_city_mismatch": "coordinate_not_accepted_city_mismatch",
            "project_map_point_cross_city": (
                "coordinate_not_accepted_cross_city_project_point"
            ),
            "unresolved": "coordinate_unresolved",
        }.get(raw_status or "", "coordinate_not_accepted")
    if raw_status != "available":
        return (
            "source_not_registered"
            if field in UNAVAILABLE_SOURCE_FIELDS
            else "feature_source_not_available"
        )
    if raw_value is None:
        return "source_available_no_nearby_object_or_value"
    if not value_is_valid(field, raw_value):
        return "invalid_value_or_out_of_range"
    return None


def evidence_for(
    geo: dict[str, Any] | None,
    *,
    field: str | None,
    geo_sha: str,
    geo_report_sha: str,
    admin_sha: str,
    admin_proposal_sha: str,
) -> dict[str, Any]:
    provenance = (geo or {}).get("geo_provenance") or {}
    return {
        "source": "geo_v4_osm_snapshot_vietnam-260916",
        "field": field,
        "observation_id": (geo or {}).get("observation_id"),
        "source_listing_id": (geo or {}).get("source_listing_id"),
        "geo_dataset_sha256": geo_sha,
        "geo_report_sha256": geo_report_sha,
        "geo_point_id": (geo or {}).get("geo_point_id"),
        "osm_snapshot": provenance.get("osm_snapshot"),
        "geo_schema_version": provenance.get("geo_schema_version"),
        "admin_review_sha256": admin_sha,
        "admin_proposal_sha256": admin_proposal_sha,
    }


def partition_map(cohort: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for partition, block in cohort.get("partitions", {}).items():
        for identifier in block.get("b_ids", []):
            if identifier in result:
                raise ValueError(f"Cohort overlap for {identifier}")
            result[identifier] = partition
    return result


def admin_intersection(
    admin: dict[str, Any], core_ids: set[str]
) -> tuple[set[str], dict[str, Any]]:
    fgeo = admin.get("content_review", {}).get("fgeo_585_per_id", [])
    fgeo_ids = {
        row.get("observation_id")
        for row in fgeo
        if isinstance(row, dict) and isinstance(row.get("observation_id"), str)
    }
    intersection = fgeo_ids & core_ids
    return intersection, {
        "fgeo_mapping_rows": len(fgeo),
        "fgeo_unique_observation_ids": len(fgeo_ids),
        "core_missing_candidate_intersection": len(intersection),
        "mapping_status": "proposed",
        "pin_verification": False,
        "interpretation": (
            "Administrative mapping is not coordinate/pin verification; no F-GEO "
            "mapping row was applied to rescue a core missing coordinate."
        ),
    }


def build_coordinate_decisions(
    core_rows: list[dict[str, Any]],
    geo_by_id: dict[str, dict[str, Any]],
    partitions: dict[str, str],
    *,
    geo_sha: str,
    geo_report_sha: str,
    admin_sha: str,
    admin_proposal_sha: str,
    fgeo_intersection: set[str],
) -> tuple[dict[str, Any], Counter[str]]:
    counts: Counter[str] = Counter()
    decisions: list[dict[str, Any]] = []
    for base in core_rows:
        identifier = str(base["observation_id"])
        geo = geo_by_id.get(identifier)
        status = str(
            (geo or {}).get("coordinate_resolution_status") or "geo_record_missing"
        )
        action = STRICT_STATUSES.get(status, "unresolved_coordinate_evidence")
        if status == "listing_valid" and accepted_listing_coordinate(geo or {}):
            outcome = "accepted_existing"
            decision = "retain_existing_listing_valid"
            confidence = "high"
        elif status == "project_map_proxy":
            outcome = "rejected"
            decision = "reject_project_map_proxy_for_strict_listing_geo"
            confidence = "none"
        elif status in {"project_city_mismatch", "project_map_point_cross_city"}:
            outcome = "rejected"
            decision = "reject_coordinate_scope_conflict"
            confidence = "none"
        else:
            outcome = "unresolved"
            decision = "retain_missing_unresolved"
            confidence = "none"
        if outcome == "accepted_existing":
            counts["accepted_existing"] += 1
        else:
            counts[outcome] += 1
        counts[f"status:{status}"] += 1
        decisions.append(
            {
                "observation_id": identifier,
                "source_listing_id": base.get("source_listing_id"),
                "partition": partitions.get(identifier),
                "property_cluster_id": base.get("property_cluster_id"),
                "project_id": (geo or {}).get("project_id"),
                "project_name": (geo or {}).get("project_name_raw"),
                "tower": (geo or {}).get("listing_building_tower"),
                "current_status": status,
                "decision": decision,
                "outcome": outcome,
                "confidence": confidence,
                "scope_unit": "listing"
                if status == "listing_valid"
                else "project"
                if status == "project_map_proxy"
                else "unknown",
                "original_coordinate": {
                    "latitude": (geo or {}).get("listing_latitude"),
                    "longitude": (geo or {}).get("listing_longitude"),
                    "source": "listing_source_fields",
                },
                "candidate_coordinate": {
                    "latitude": (geo or {}).get("latitude"),
                    "longitude": (geo or {}).get("longitude"),
                    "source": (geo or {}).get("geo_coordinate_source"),
                },
                "uncertainty": (
                    "listing point accepted under geo-v4 listing_valid policy"
                    if outcome == "accepted_existing"
                    else "project coordinate is not a listing coordinate"
                    if status == "project_map_proxy"
                    else "city/scope conflict or no evidence; no centroid inference"
                ),
                "admin_epoch": {
                    "reference": "VN_COMMUNE_WARD_2025-07-01",
                    "mapping_applied": False,
                    "fgeo_intersection": identifier in fgeo_intersection,
                },
                "evidence": evidence_for(
                    geo,
                    field=None,
                    geo_sha=geo_sha,
                    geo_report_sha=geo_report_sha,
                    admin_sha=admin_sha,
                    admin_proposal_sha=admin_proposal_sha,
                ),
                "missing_reason": None if outcome == "accepted_existing" else action,
            }
        )
    return {
        "schema_version": COORDINATE_SCHEMA_VERSION,
        "status": "candidate_review_only",
        "join_key": "observation_id",
        "records": decisions,
        "policy": {
            "accepted_coordinate_status": ["listing_valid"],
            "project_proxy_is_not_listing_valid": True,
            "admin_mapping_does_not_verify_pin": True,
            "epoch_rescue_requires_coordinate_evidence": True,
        },
        "counts": dict(sorted(counts.items())),
    }, counts


def build_project_scope_overlay(
    core_rows: list[dict[str, Any]],
    geo_by_id: dict[str, dict[str, Any]],
    partitions: dict[str, str],
    *,
    geo_sha: str,
    geo_report_sha: str,
    admin_sha: str,
    admin_proposal_sha: str,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for base in core_rows:
        identifier = str(base["observation_id"])
        geo = geo_by_id.get(identifier) or {}
        if geo.get("coordinate_resolution_status") != "project_map_proxy":
            continue
        project_id = geo.get("project_id")
        latitude = finite_number(geo.get("latitude"))
        longitude = finite_number(geo.get("longitude"))
        has_project_evidence = bool(
            project_id
            and latitude is not None
            and longitude is not None
            and geo.get("project_match_method") == "explicit_project_href"
            and finite_number(geo.get("project_match_confidence")) == 1.0
            and geo.get("project_address")
        )
        records.append(
            {
                "observation_id": identifier,
                "source_listing_id": base.get("source_listing_id"),
                "partition": partitions.get(identifier),
                "property_cluster_id": base.get("property_cluster_id"),
                "project_id": project_id,
                "project_name": geo.get("project_name_raw"),
                "project_coordinate": {"latitude": latitude, "longitude": longitude},
                "scope_unit": "project",
                "verification_status": (
                    "verified_project_scope_auxiliary"
                    if has_project_evidence
                    else "project_scope_unverified"
                ),
                "listing_valid_for_model": False,
                "confidence": "medium" if has_project_evidence else "none",
                "uncertainty": (
                    "Explicit project link and project map point; not verified as "
                    "listing point, parcel centroid, or historical coordinate."
                ),
                "evidence": evidence_for(
                    geo,
                    field=None,
                    geo_sha=geo_sha,
                    geo_report_sha=geo_report_sha,
                    admin_sha=admin_sha,
                    admin_proposal_sha=admin_proposal_sha,
                ),
            }
        )
    return {
        "schema_version": PROJECT_SCOPE_SCHEMA_VERSION,
        "status": "auxiliary_only_not_model_ready",
        "join_key": "observation_id",
        "records": records,
        "policy": {
            "strict_listing_geo_unchanged": True,
            "project_proxy_not_promoted": True,
            "admin_normalized_match_not_pin_proof": True,
        },
        "counts": dict(Counter(row["verification_status"] for row in records)),
    }


def build_feature_overlay(
    core_rows: list[dict[str, Any]],
    geo_by_id: dict[str, dict[str, Any]],
    partitions: dict[str, str],
    *,
    geo_sha: str,
    geo_report_sha: str,
    admin_sha: str,
    admin_proposal_sha: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], Counter[str]]:
    records: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for base in core_rows:
        identifier = str(base["observation_id"])
        geo = geo_by_id.get(identifier)
        if geo is None:
            status = "geo_record_missing"
            strict = False
        else:
            status = str(geo.get("coordinate_resolution_status") or "unresolved")
            strict = accepted_listing_coordinate(geo)
        feature_values: dict[str, Any] = {}
        feature_provenance: dict[str, dict[str, Any]] = {}
        for field in ALL_FIELDS:
            raw_status = (geo or {}).get("geo_feature_status", {}).get(field)
            raw_value = (geo or {}).get(field)
            value = (
                raw_value
                if strict
                and raw_status == "available"
                and value_is_valid(field, raw_value)
                else None
            )
            reason = missing_reason(
                field=field, raw_status=raw_status, raw_value=raw_value, strict=strict
            )
            available = reason is None
            if available:
                counts[f"available:{field}"] += 1
            else:
                counts[f"missing:{field}:{reason}"] += 1
                missing_rows.append(
                    {
                        "observation_id": identifier,
                        "source_listing_id": base.get("source_listing_id"),
                        "partition": partitions.get(identifier),
                        "property_cluster_id": base.get("property_cluster_id"),
                        "city": base.get("city"),
                        "feature": field,
                        "coordinate_status": status,
                        "feature_source_status": raw_status,
                        "missing_reason": reason,
                        "confidence": "none",
                    }
                )
            feature_values[field] = value
            feature_provenance[field] = {
                "value": value,
                "source": "geo_v4_osm_snapshot_vietnam-260916",
                "status": "available" if available else "missing",
                "confidence": "high" if available else "none",
                "missing_reason": reason,
                "scope": "listing" if strict else "none",
                "evidence": evidence_for(
                    geo,
                    field=field,
                    geo_sha=geo_sha,
                    geo_report_sha=geo_report_sha,
                    admin_sha=admin_sha,
                    admin_proposal_sha=admin_proposal_sha,
                ),
            }
        records.append(
            {
                "observation_id": identifier,
                "source_listing_id": base.get("source_listing_id"),
                "partition": partitions.get(identifier),
                "property_cluster_id": base.get("property_cluster_id"),
                "geo_coordinate_status": status,
                "strict_listing_geo": strict,
                "feature_values": feature_values,
                "feature_provenance": feature_provenance,
            }
        )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "candidate_target_free_pending_eda_review",
        "target_included": False,
        "join_key": "observation_id",
        "feature_sets": {
            "baseline_15": list(BASELINE_FIELDS),
            "additional_19": list(ADDITIONAL_FIELDS),
            "geo34": list(ALL_FIELDS),
        },
        "contract": {
            "source": "geo_v4_osm_snapshot_vietnam-260916",
            "accepted_coordinate_status": ["listing_valid"],
            "project_map_proxy_used_for_listing_features": False,
            "zero_policy": (
                "retain zero only when source status is available and source value "
                "is zero"
            ),
            "missing_policy": "null value with status, confidence and missing_reason",
            "city_district_policy": "adapted modeling view remains authoritative",
        },
        "records": records,
    }
    return payload, missing_rows, counts


def write_missing_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "observation_id",
        "source_listing_id",
        "partition",
        "property_cluster_id",
        "city",
        "feature",
        "coordinate_status",
        "feature_source_status",
        "missing_reason",
        "confidence",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def external_source_plan() -> dict[str, Any]:
    common = {
        "status": "not_registered",
        "downloaded": False,
        "auto_download": False,
        "version_required": (
            "Pin provider release/version, file hash and processing schema before use"
        ),
        "coverage_check": (
            "Vietnam extent plus row/city coverage and valid CRS must be measured "
            "before join"
        ),
        "license_check": (
            "Record license, attribution and commercial/model-use terms before "
            "ingestion"
        ),
        "epoch_plan": (
            "Align source observation/reference epoch to listing snapshot; do not "
            "backdate current rasters"
        ),
        "gating": "null until source, hash, coverage, license and epoch checks pass",
    }
    plans = {
        "population": {
            "feature_fields": ["population_density_1km"],
            "source_class": "local population raster or official statistical grid",
            "spatial_unit": "1 km raster mean",
            "feasibility": (
                "feasible only after a locally licensed Vietnam raster is registered"
            ),
        },
        "nightlight": {
            "feature_fields": ["nightlight_mean_1km"],
            "source_class": "local nightlight raster with acquisition date",
            "spatial_unit": "1 km raster mean",
            "feasibility": (
                "feasible as a dated contextual source; current map is not a "
                "historical listing proxy"
            ),
        },
        "elevation": {
            "feature_fields": ["elevation_m"],
            "source_class": "local DEM raster",
            "spatial_unit": "point or local buffer statistic",
            "feasibility": (
                "feasible after vertical datum, resolution and Vietnam coverage are "
                "pinned"
            ),
        },
        "flood": {
            "feature_fields": ["flood_risk_score"],
            "source_class": "official or licensed flood hazard raster",
            "spatial_unit": "provider-defined score and hazard epoch",
            "feasibility": (
                "requires a documented risk methodology; no subjective score "
                "fabrication"
            ),
        },
        "secondary_center": {
            "feature_fields": ["distance_secondary_center_m"],
            "source_class": "curated urban-center registry",
            "spatial_unit": "nearest registered center",
            "feasibility": (
                "feasible after center definition, city coverage and historical "
                "availability are pinned"
            ),
        },
        "employment_cluster": {
            "feature_fields": ["distance_employment_cluster_m"],
            "source_class": "curated employment-cluster layer or licensed POI registry",
            "spatial_unit": "nearest verified cluster; not an employer-name proxy",
            "feasibility": (
                "requires explicit cluster inclusion rules and non-duplicative "
                "source coverage"
            ),
        },
    }
    return {
        "schema_version": EXTERNAL_PLAN_SCHEMA_VERSION,
        "status": "planning_only_no_external_download",
        "sources": {name: common | details for name, details in plans.items()},
        "policy": {
            "unavailable_values_remain_null": True,
            "no_fill_from_city_centroid": True,
            "no_large_automatic_download": True,
            "candidate_feature_use_requires_new_eda_and_validation": True,
        },
    }


def check_inputs(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "candidate_dataset": args.candidate_dataset,
        "candidate_manifest": args.candidate_manifest,
        "modeling_view": args.modeling_view,
        "snapshot_cohort": args.cohort,
        "adapted_modeling_view": args.adapted_view,
        "geo_dataset": args.geo_dataset,
        "geo_report": args.geo_report,
        "baseline_overlay": args.baseline_overlay,
        "baseline_final_manifest": args.baseline_final_manifest,
        "admin_decisions": args.admin_decisions,
        "admin_proposal": args.admin_proposal,
        "admin_temporal_manifest": args.admin_temporal_manifest,
        "input_export_map": args.input_export_map,
        "project_candidates_export": args.project_candidates_export,
        "research_notes": args.research_notes,
    }
    hashes: dict[str, str] = {}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(path)
        hashes[name] = sha256(path)
    for name, expected in EXPECTED_HASHES.items():
        if hashes[name] != expected:
            raise ValueError(f"Pinned hash mismatch for {name}: {hashes[name]}")
    export_map = load_json(args.input_export_map)
    export_entry = export_map.get("exports", {}).get(
        "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/project_candidates_frozen.json"
    )
    if not isinstance(export_entry, dict):
        raise ValueError(
            "Pinned project_candidates_frozen export is missing from input_export_map"
        )
    expected_export = export_entry.get("sha256")
    if expected_export != hashes["project_candidates_export"]:
        raise ValueError("Pinned project_candidates_frozen export hash mismatch")
    baseline = load_json(args.baseline_overlay)
    baseline_sets = baseline.get("feature_sets", {})
    baseline_fields = tuple(baseline_sets.get("F2-GEO-location-poi", []))
    if baseline_fields != BASELINE_FIELDS:
        raise ValueError(
            "Locked baseline overlay 15-field schema does not match expected fields"
        )
    return {
        "paths": {name: str(path) for name, path in paths.items()},
        "sha256": hashes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dataset", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--modeling-view", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--adapted-view", type=Path, required=True)
    parser.add_argument("--geo-dataset", type=Path, required=True)
    parser.add_argument("--geo-report", type=Path, required=True)
    parser.add_argument("--baseline-overlay", type=Path, required=True)
    parser.add_argument("--baseline-final-manifest", type=Path, required=True)
    parser.add_argument("--admin-decisions", type=Path, required=True)
    parser.add_argument("--admin-proposal", type=Path, required=True)
    parser.add_argument("--admin-temporal-manifest", type=Path, required=True)
    parser.add_argument("--input-export-map", type=Path, required=True)
    parser.add_argument("--project-candidates-export", type=Path, required=True)
    parser.add_argument("--research-notes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_info = check_inputs(args)
    core_view = load_json(args.modeling_view)
    adapted_view = load_json(args.adapted_view)
    cohort = load_json(args.cohort)
    geo_dataset = load_json(args.geo_dataset)
    admin = load_json(args.admin_decisions)
    temporal_manifest = load_json(args.admin_temporal_manifest)
    core_rows = records_from(adapted_view, "adapted_modeling_view")
    adapted_by_id = unique_records(core_rows, "adapted_modeling_view")
    core_all_by_id = unique_records(
        records_from(core_view, "modeling_view"), "modeling_view"
    )
    geo_by_id = unique_records(records_from(geo_dataset, "geo_dataset"), "geo_dataset")
    partitions = partition_map(cohort)
    if set(adapted_by_id) != set(partitions):
        raise ValueError("Adapted view IDs do not match cohort B IDs")
    if len(core_all_by_id) != 11495 or len(adapted_by_id) != 6263:
        raise ValueError("Unexpected core/adapted row counts")
    if len(geo_by_id) != 11495:
        raise ValueError("Unexpected GEO row count")
    for identifier, row in adapted_by_id.items():
        source = core_all_by_id.get(identifier)
        if source is None:
            raise ValueError(f"Adapted ID missing from modeling view: {identifier}")
        for field in ("source_listing_id", "asking_price_vnd", "property_cluster_id"):
            if row.get(field) != source.get(field):
                raise ValueError(
                    f"Core/adapted preservation mismatch {field}: {identifier}"
                )
    geo_sha = input_info["sha256"]["geo_dataset"]
    geo_report_sha = input_info["sha256"]["geo_report"]
    admin_sha = input_info["sha256"]["admin_decisions"]
    admin_proposal_sha = input_info["sha256"]["admin_proposal"]
    fgeo_intersection, admin_audit = admin_intersection(admin, set(adapted_by_id))
    coordinate_payload, coordinate_counts = build_coordinate_decisions(
        core_rows,
        geo_by_id,
        partitions,
        geo_sha=geo_sha,
        geo_report_sha=geo_report_sha,
        admin_sha=admin_sha,
        admin_proposal_sha=admin_proposal_sha,
        fgeo_intersection=fgeo_intersection,
    )
    coordinate_payload["input_hashes"] = input_info["sha256"]
    coordinate_payload["code"] = {
        "path": "scripts/geo_candidate_overlay.py",
        "sha256": sha256(Path(__file__)),
    }
    feature_payload, missing_rows, feature_counts = build_feature_overlay(
        core_rows,
        geo_by_id,
        partitions,
        geo_sha=geo_sha,
        geo_report_sha=geo_report_sha,
        admin_sha=admin_sha,
        admin_proposal_sha=admin_proposal_sha,
    )
    feature_payload["input_hashes"] = input_info["sha256"]
    feature_payload["code"] = {
        "path": "scripts/geo_candidate_overlay.py",
        "sha256": sha256(Path(__file__)),
    }
    project_payload = build_project_scope_overlay(
        core_rows,
        geo_by_id,
        partitions,
        geo_sha=geo_sha,
        geo_report_sha=geo_report_sha,
        admin_sha=admin_sha,
        admin_proposal_sha=admin_proposal_sha,
    )
    project_payload["input_hashes"] = input_info["sha256"]
    project_payload["code"] = {
        "path": "scripts/geo_candidate_overlay.py",
        "sha256": sha256(Path(__file__)),
    }
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "geo34_feature_overlay": output_dir / "geo34_feature_overlay.json",
        "coordinate_decisions": output_dir / "coordinate_decisions.json",
        "coverage_missing_reasons": output_dir / "coverage_missing_reasons.csv",
        "project_scope_overlay": output_dir / "project_scope_overlay.json",
        "external_source_plan": output_dir / "external_source_plan.json",
        "summary": output_dir / "summary.json",
        "changes": output_dir / "changes.txt",
        "checks": output_dir / "checks.txt",
        "limitations": output_dir / "limitations.txt",
    }
    write_json(paths["geo34_feature_overlay"], feature_payload)
    write_json(paths["coordinate_decisions"], coordinate_payload)
    write_missing_csv(paths["coverage_missing_reasons"], missing_rows)
    write_json(paths["project_scope_overlay"], project_payload)
    write_json(paths["external_source_plan"], external_source_plan())
    strict_count = sum(
        row.get("strict_listing_geo") is True for row in feature_payload["records"]
    )
    summary = {
        "schema_version": "avm-geo34-candidate-summary-v1",
        "status": "CANDIDATE_BUILT_FOR_REVIEW",
        "scope": (
            "TASK 02_geo candidate GEO rescue/audit and 15-to-34 feature expansion"
        ),
        "counts": {
            "candidate_observations": 11495,
            "candidate_listings": 11228,
            "core_observations": len(core_rows),
            "strict_listing_geo": strict_count,
            "coordinate_rescued": coordinate_counts.get("rescued", 0),
            "coordinate_rejected": coordinate_counts.get("rejected", 0),
            "coordinate_unresolved": coordinate_counts.get("unresolved", 0),
            "fgeo_admin_mapping_rows": admin_audit["fgeo_mapping_rows"],
            "fgeo_core_missing_intersection": admin_audit[
                "core_missing_candidate_intersection"
            ],
            "missing_csv_rows": len(missing_rows),
            "project_scope_auxiliary_rows": len(project_payload["records"]),
        },
        "coordinate_status_counts": dict(
            sorted(
                Counter(
                    row["current_status"] for row in coordinate_payload["records"]
                ).items()
            )
        ),
        "feature_coverage": {
            field: {
                "available": feature_counts.get(f"available:{field}", 0),
                "missing": sum(
                    count
                    for key, count in feature_counts.items()
                    if key.startswith(f"missing:{field}:")
                ),
            }
            for field in ALL_FIELDS
        },
        "adoption_decisions": {
            "admin_corrections": "proposed_only_not_adopted",
            "coordinate_rescue": (
                "none; F-GEO 585 intersection with core missing 829 is zero and "
                "admin review is not pin verification"
            ),
            "geo_feature_bank": (
                "candidate_only; no model selection or model integration"
            ),
            "project_scope": "auxiliary_only; never listing_valid",
        },
        "input_hashes": input_info["sha256"],
        "temporal_reference": temporal_manifest.get("dataset_version"),
        "research_notes_role": (
            "hypothesis source only; no Vietnam effectiveness guarantee"
        ),
    }
    write_json(paths["summary"], summary)
    paths["changes"].write_text(
        "Created a new target-free candidate GEO overlay and audit artifacts.\n"
        "No candidate, frozen input, baseline overlay, cohort, model code, or "
        "admin proposal was modified.\n"
        "Admin mappings remain proposed; project-map coordinates remain "
        "auxiliary-only.\n",
        encoding="utf-8",
    )
    paths["checks"].write_text(
        "PASS: pinned input hashes and export hash verified.\n"
        "PASS: adapted view, cohort, GEO dataset and modeling view IDs are "
        "unique and cardinality-checked.\n"
        "PASS: adapted target/source/cluster fields match modeling view for all "
        "6263 rows.\n"
        "PASS: feature overlay is target-free and contains 15 baseline + 19 "
        "additional = 34 fields.\n"
        "PASS: strict listing GEO accepts only "
        "coordinate_resolution_status=listing_valid with geo-v4 provenance.\n"
        "PASS: project proxy, city mismatch, cross-city point and unresolved rows "
        "are not promoted.\n"
        "PASS: missing values retain reason/status/confidence/evidence; zero policy "
        "is explicit.\n",
        encoding="utf-8",
    )
    paths["limitations"].write_text(
        "No coordinate rescue was justified: the 585-row F-GEO admin mapping has "
        "zero intersection with the 829 core missing rows, and the admin review "
        "explicitly does not verify pins.\n"
        "Current OSM snapshot is not historical commissioning evidence; "
        "planned/operational and relation/coverage limits remain.\n"
        "Six external source families remain unavailable and are only documented in "
        "external_source_plan.json.\n"
        "No EDA score, feature ablation, tuning, model selection, or test-target "
        "analysis was run.\n"
        "The existing test set has prior exposure; this candidate is not an "
        "independent generalization claim.\n",
        encoding="utf-8",
    )
    manifest_outputs = {
        name: {"path": str(path), "sha256": sha256(path)}
        for name, path in paths.items()
    }
    manifest = {
        "schema_version": "avm-geo34-candidate-manifest-v1",
        "status": "CANDIDATE_BUILT_FOR_REVIEW",
        "task_id": "TASK_02_geo",
        "run_id": output_dir.name,
        "code": {
            "path": "scripts/geo_candidate_overlay.py",
            "sha256": sha256(Path(__file__)),
        },
        "inputs": input_info,
        "outputs": manifest_outputs,
        "policies": {
            "target_included": False,
            "join_key": "observation_id",
            "strict_listing_geo_status": ["listing_valid"],
            "project_proxy_promoted": False,
            "admin_proposal_adopted": False,
            "model_changed": False,
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
