"""Leakage-safe GEO overlay for protocol v3 snapshot experiments."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Any

GEO_OVERLAY_SCHEMA = "avm-feature-geo-view-v1"
GEO_OVERLAY_MANIFEST_SCHEMA = "avm-feature-geo-manifest-v1"
GEO_ACCEPTED_COORDINATE_STATUS = "listing_valid"
GEO_SOURCE = "geo_v4_osm_snapshot_vietnam-260916"

LOCATION_FIELDS = (
    "distance_primary_center_m",
    "distance_major_road_m",
    "distance_airport_m",
    "distance_coast_m",
    "distance_lake_m",
    "distance_river_m",
)
POI_FIELDS = (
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
ALL_FIELDS = LOCATION_FIELDS + POI_FIELDS
GEO_FEATURE_SETS = ("F2-GEO-location", "F2-GEO-location-poi")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _accepted_coordinate(record: dict[str, Any]) -> bool:
    latitude = _finite_number(record.get("latitude"))
    longitude = _finite_number(record.get("longitude"))
    return bool(
        record.get("coordinate_quality") == "valid"
        and record.get("coordinate_resolution_status")
        == GEO_ACCEPTED_COORDINATE_STATUS
        and record.get("geo_coordinate_source") == GEO_ACCEPTED_COORDINATE_STATUS
        and -90 <= (latitude or 999) <= 90
        and -180 <= (longitude or 999) <= 180
        and isinstance(record.get("geo_provenance"), dict)
        and record["geo_provenance"].get("osm_snapshot") == "vietnam-260916"
        and record["geo_provenance"].get("geo_schema_version") == "geo-v4"
    )


def _evidence(
    record: dict[str, Any], *, geo_dataset_sha256: str, field: str
) -> dict[str, Any]:
    provenance = record.get("geo_provenance") or {}
    return {
        "source_observation_id": record.get("observation_id"),
        "source_listing_id": record.get("source_listing_id"),
        "geo_dataset_sha256": geo_dataset_sha256,
        "geo_point_id": record.get("geo_point_id"),
        "osm_snapshot": provenance.get("osm_snapshot"),
        "geo_schema_version": provenance.get("geo_schema_version"),
        "field": field,
    }


def _feature(
    record: dict[str, Any] | None,
    field: str,
    *,
    accepted_coordinate: bool,
    geo_dataset_sha256: str,
) -> dict[str, Any]:
    if record is None:
        return {
            "value": None,
            "source": GEO_SOURCE,
            "confidence": "none",
            "resolution_status": "geo_record_missing",
            "evidence": None,
        }
    if not accepted_coordinate:
        return {
            "value": None,
            "source": GEO_SOURCE,
            "confidence": "none",
            "resolution_status": "coordinate_not_accepted",
            "evidence": _evidence(
                record, geo_dataset_sha256=geo_dataset_sha256, field=field
            ),
        }
    status = (record.get("geo_feature_status") or {}).get(field)
    value = _finite_number(record.get(field)) if status == "available" else None
    if value is None:
        return {
            "value": None,
            "source": GEO_SOURCE,
            "confidence": "none",
            "resolution_status": "feature_unavailable",
            "evidence": _evidence(
                record, geo_dataset_sha256=geo_dataset_sha256, field=field
            ),
        }
    return {
        "value": value,
        "source": GEO_SOURCE,
        "confidence": "high",
        "resolution_status": GEO_ACCEPTED_COORDINATE_STATUS,
        "evidence": _evidence(
            record, geo_dataset_sha256=geo_dataset_sha256, field=field
        ),
    }


def build_geo_overlay(
    base_rows: list[dict[str, Any]],
    geo_rows: list[dict[str, Any]],
    *,
    geo_dataset_sha256: str,
    geo_report_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a target-free, one-to-one observation GEO overlay."""

    by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids: list[str] = []
    for record in geo_rows:
        observation_id = record.get("observation_id")
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError("GEO record needs observation_id")
        if observation_id in by_id:
            duplicate_ids.append(observation_id)
        by_id[observation_id] = record
    if duplicate_ids:
        raise ValueError(f"Duplicate GEO observation_id: {duplicate_ids[0]}")

    records: list[dict[str, Any]] = []
    counts = Counter()
    for base in base_rows:
        observation_id = str(base.get("observation_id"))
        geo = by_id.get(observation_id)
        accepted = geo is not None and _accepted_coordinate(geo)
        coord_status = (
            "listing_valid" if accepted else (
                str(geo.get("coordinate_resolution_status"))
                if geo is not None
                else "geo_record_missing"
            )
        )
        counts["coordinate_accepted" if accepted else "coordinate_rejected"] += 1
        if geo is not None:
            counts[f"coordinate_status:{coord_status}"] += 1
        feature_map = {
            field: _feature(
                geo,
                field,
                accepted_coordinate=accepted,
                geo_dataset_sha256=geo_dataset_sha256,
            )
            for field in ALL_FIELDS
        }
        records.append(
            {
                "observation_id": observation_id,
                "source_listing_id": base.get("source_listing_id"),
                "geo_values": {
                    field: feature_map[field]["value"] for field in ALL_FIELDS
                },
                "geo_features": feature_map,
                "geo_coordinate": {
                    "latitude": geo.get("latitude") if accepted and geo else None,
                    "longitude": geo.get("longitude") if accepted and geo else None,
                    "coordinate_resolution_status": coord_status,
                    "coordinate_quality": (
                        geo.get("coordinate_quality") if geo else None
                    ),
                    "geo_coordinate_source": (
                        geo.get("geo_coordinate_source") if geo else None
                    ),
                },
            }
        )
    audit = {
        "schema_version": GEO_OVERLAY_SCHEMA,
        "join_key": "observation_id",
        "base_row_count": len(base_rows),
        "overlay_row_count": len(records),
        "join_cardinality": "one_to_one",
        "base_ids_preserved": len(records) == len(base_rows),
        "target_included": False,
        "coordinate_policy": {
            "accepted_coordinate_resolution_status": [GEO_ACCEPTED_COORDINATE_STATUS],
            "rejected_project_proxy_statuses": [
                "project_map_proxy",
                "project_city_mismatch",
                "project_map_point_cross_city",
            ],
            "raw_coordinates_are_not_model_features": True,
        },
        "counts": dict(sorted(counts.items())),
        "geo_dataset_sha256": geo_dataset_sha256,
        "geo_report_sha256": geo_report_sha256,
    }
    payload = {
        "schema_version": GEO_OVERLAY_SCHEMA,
        "target_included": False,
        "feature_sets": {
            "F2-GEO-location": list(LOCATION_FIELDS),
            "F2-GEO-location-poi": list(LOCATION_FIELDS + POI_FIELDS),
        },
        "input_hashes": {
            "geo_dataset_sha256": geo_dataset_sha256,
            "geo_report_sha256": geo_report_sha256,
        },
        "contract": {
            "source": GEO_SOURCE,
            "confidence_policy": (
                "high only for listing_valid coordinate and available field"
            ),
            "missing_policy": "retain observation and encode missing value",
            "city_district_policy": "base modeling view remains authoritative",
        },
        "records": records,
    }
    return payload, audit


def join_geo_overlay(
    rows: list[dict[str, Any]], payload: dict[str, Any], *, overlay_sha256: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach GEO values while preserving every base field byte-for-value."""

    if payload.get("schema_version") != GEO_OVERLAY_SCHEMA:
        raise ValueError("Unsupported GEO overlay schema")
    if payload.get("target_included") is not False:
        raise ValueError("GEO overlay must not contain target values")
    overlay_rows = payload.get("records")
    if not isinstance(overlay_rows, list):
        raise ValueError("GEO overlay records are missing")
    by_id: dict[str, dict[str, Any]] = {}
    for item in overlay_rows:
        observation_id = item.get("observation_id") if isinstance(item, dict) else None
        if not isinstance(observation_id, str) or observation_id in by_id:
            raise ValueError("GEO overlay observation IDs must be unique")
        by_id[observation_id] = item
    joined: list[dict[str, Any]] = []
    missing = 0
    for base in rows:
        observation_id = str(base["observation_id"])
        item = by_id.get(observation_id)
        if item is None:
            missing += 1
            item = {
                "observation_id": observation_id,
                "source_listing_id": base.get("source_listing_id"),
                "geo_values": {field: None for field in ALL_FIELDS},
                "geo_features": {},
                "geo_coordinate": {},
            }
        if item.get("source_listing_id") != base.get("source_listing_id"):
            raise ValueError(f"GEO overlay listing ID mismatch: {observation_id}")
        merged = dict(base)
        merged["_geo_values"] = dict(item.get("geo_values") or {})
        merged["_geo_features"] = dict(item.get("geo_features") or {})
        merged["_geo_coordinate"] = dict(item.get("geo_coordinate") or {})
        merged["_geo_overlay_sha256"] = overlay_sha256
        joined.append(merged)
    audit = {
        "overlay_sha256": overlay_sha256,
        "join_key": "observation_id",
        "join_cardinality": "one_to_one",
        "joined_rows": len(joined),
        "overlay_rows": len(overlay_rows),
        "missing_overlay_rows": missing,
        "base_ids_preserved": len(joined) == len(rows),
        "target_preserved": all(
            joined_row.get("asking_price_vnd") == base_row.get("asking_price_vnd")
            for joined_row, base_row in zip(joined, rows, strict=True)
        ),
    }
    return joined, audit
