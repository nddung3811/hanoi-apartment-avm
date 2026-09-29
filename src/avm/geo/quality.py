"""Quality reports and reproducible manual audit samples."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .geometry import (
    distance_to_feature_m,
    haversine_m,
    polygon_parts,
    polygon_union_diagnostics,
    valid_coordinate,
)
from .models import GeoDataCatalog
from .pipeline import FEATURE_FIELDS

POI_COUNT_FIELDS = (
    "schools_1km",
    "universities_3km",
    "hospitals_2km",
    "malls_3km",
    "parks_1km",
    "urban_rail_stations_2km",
    "tourist_attractions_3km",
    "hotels_3km",
    "cultural_pois_3km",
)

AUDIT_DISTANCE_LAYERS = {
    "distance_school_m": "school",
    "distance_hospital_m": "hospital",
    "distance_mall_m": "mall",
    "distance_park_m": "park",
    "distance_lake_m": "lake",
    "distance_river_m": "river",
    "distance_industrial_zone_m": "industrial",
    "distance_tourist_attraction_m": "tourist_attraction",
    "distance_cultural_poi_m": "cultural_poi",
    "distance_railway_station_m": "railway_station",
    "distance_airport_m": "airport",
}

AUDIT_COUNT_LAYERS = {
    "parks_1km": ("park", 1_000.0),
}

RELATION_IMPACT_FIELDS = (
    "distance_park_m",
    "parks_1km",
    "distance_lake_m",
    "distance_river_m",
    "green_share_1km",
    "water_share_1km",
    "distance_industrial_zone_m",
    "industrial_land_share_3km",
    "commercial_land_share_3km",
)

AUDIT_SHARE_LAYERS = {
    "green_share_1km": ("green_land", 1_000.0),
    "water_share_1km": ("water", 1_000.0),
    "industrial_land_share_3km": ("industrial", 3_000.0),
    "commercial_land_share_3km": ("commercial", 3_000.0),
}


def build_quality_report(
    rows: Iterable[dict[str, Any]], catalog: GeoDataCatalog
) -> dict[str, Any]:
    rows = list(rows)
    valid = [row for row in rows if row.get("coordinate_valid")]
    availability = {
        field: {
            "available_count": sum(
                row.get("feature_status", {}).get(field) == "available" for row in rows
            ),
            "not_available_count": sum(
                row.get("feature_status", {}).get(field) == "not_available"
                for row in rows
            ),
            "invalid_coordinate_count": sum(
                row.get("feature_status", {}).get(field) == "invalid_coordinate"
                for row in rows
            ),
            "value_count": sum(row.get(field) is not None for row in rows),
        }
        for field in FEATURE_FIELDS
    }
    suspicious = []
    for row in rows:
        listing_id = row.get("listing_id")
        if not row.get("coordinate_valid"):
            suspicious.append(
                {
                    "listing_id": listing_id,
                    "reason": "invalid_coordinate",
                    "latitude": row.get("latitude"),
                    "longitude": row.get("longitude"),
                }
            )
        for field in FEATURE_FIELDS:
            value = row.get(field)
            if (
                isinstance(value, (int, float))
                and math.isfinite(value)
                and (
                    field.startswith("distance_")
                    or field
                    in {"distance_primary_center_m", "distance_secondary_center_m"}
                )
                and value < 0
            ):
                suspicious.append(
                    {
                        "listing_id": listing_id,
                        "field": field,
                        "reason": "negative_distance",
                        "value": value,
                    }
                )
            if (
                isinstance(value, (int, float))
                and math.isfinite(value)
                and field.startswith("distance_")
                and value > 20_000_000
            ):
                suspicious.append(
                    {
                        "listing_id": listing_id,
                        "field": field,
                        "reason": "distance_over_20_000_km",
                        "value": value,
                    }
                )
            if field == "distance_coast_m" and value is not None and value > 500_000:
                suspicious.append(
                    {
                        "listing_id": listing_id,
                        "field": field,
                        "reason": "coast_distance_over_500_km",
                        "value": value,
                    }
                )
            if field.endswith("share_1km") or field.endswith("share_3km"):
                if value is not None and not 0.0 <= value <= 1.0:
                    suspicious.append(
                        {
                            "listing_id": listing_id,
                            "field": field,
                            "reason": "share_outside_0_1",
                            "value": value,
                        }
                    )
    share_saturation = {
        field: {
            "exact_1_0": sum(
                isinstance(row.get(field), (int, float))
                and math.isclose(float(row[field]), 1.0, abs_tol=1e-12)
                for row in rows
            ),
            "at_least_0_8": sum(
                isinstance(row.get(field), (int, float))
                and float(row[field]) >= 0.8
                for row in rows
            ),
        }
        for field in AUDIT_SHARE_LAYERS
    }
    return {
        "schema_version": "geo-enrichment-quality-v1",
        "listings_processed": len(rows),
        "coordinate_validity": {
            "valid": len(valid),
            "invalid": len(rows) - len(valid),
            "rate": len(valid) / len(rows) if rows else 0.0,
        },
        "feature_availability": availability,
        "feature_distributions": {
            field: _distribution(
                row.get(field)
                for row in rows
                if isinstance(row.get(field), (int, float))
            )
            for field in FEATURE_FIELDS
        },
        "missing_feature_sources": catalog.unavailable_sources,
        "suspicious_values": suspicious,
        "nearest_distance_distributions": {
            field: _distribution(
                row.get(field) for row in rows if field.startswith("distance_")
            )
            for field in FEATURE_FIELDS
            if field.startswith("distance_")
        },
        "poi_count_distributions": {
            field: _distribution(
                row.get(field)
                for row in rows
                if isinstance(row.get(field), (int, float))
            )
            for field in POI_COUNT_FIELDS
        },
        "land_share_saturation": share_saturation,
        "data_source_coverage": catalog.source_coverage(),
    }


def build_manual_audit(
    rows: Iterable[dict[str, Any]],
    *,
    catalog: GeoDataCatalog | None = None,
    sample_size: int = 10,
    seed: int = 20260917,
) -> dict[str, Any]:
    rows = list(rows)
    rng = random.Random(seed)
    sample = rng.sample(rows, min(sample_size, len(rows)))
    fields = (
        "distance_school_m",
        "distance_hospital_m",
        "distance_mall_m",
        "distance_park_m",
        "distance_industrial_zone_m",
        "distance_tourist_attraction_m",
        "distance_cultural_poi_m",
        "distance_railway_station_m",
        "distance_airport_m",
    )
    cases = []
    for row in sample:
        case = {
            "listing_id": row.get("listing_id"),
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "audit_status": "questionable",
            "audit_reason": (
                "Human map inspection is required for OSM completeness and semantic "
                "correctness; automated checks only compare indexed candidates."
            ),
            "nearest": {
                field: row.get("nearest", {}).get(field) for field in fields
            },
            "distances_m": {field: row.get(field) for field in fields},
            "candidate_objects": (
                {
                    field: _audit_candidates(row, field, catalog)
                    for field in fields
                }
                if catalog is not None
                else {}
            ),
            "land_share_values": {
                field: row.get(field)
                for field in (
                    "green_share_1km",
                    "water_share_1km",
                    "industrial_land_share_3km",
                    "commercial_land_share_3km",
                )
            },
        }
        cases.append(case)
    return {
        "schema_version": "geo-manual-audit-v1",
        "seed": seed,
        "sample_size": len(sample),
        "note": (
            "Reproducible cases for human inspection; no correctness judgment "
            "is automated beyond geometry checks."
        ),
        "status_counts": {"pass": 0, "questionable": len(cases), "fail": 0},
        "cases": cases,
    }


def build_relation_impact_report(
    before: Iterable[dict[str, Any]] | None,
    after: Iterable[dict[str, Any]],
    *,
    relation_metadata: dict[str, Any],
    before_label: str | None = None,
) -> dict[str, Any]:
    """Compare relation-free and area-assembled feature values listing by listing."""

    after_rows = list(after)
    before_rows = list(before or [])
    before_by_id = {
        str(row.get("listing_id")): row for row in before_rows
    }
    feature_impact: dict[str, Any] = {}
    for field in RELATION_IMPACT_FIELDS:
        changes: list[float] = []
        largest: list[dict[str, Any]] = []
        changed_count = 0
        missing_to_value = 0
        value_to_missing = 0
        for row in after_rows:
            previous = before_by_id.get(str(row.get("listing_id")), {}).get(field)
            current = row.get(field)
            if previous == current:
                continue
            changed_count += 1
            if previous is None and current is not None:
                missing_to_value += 1
            elif previous is not None and current is None:
                value_to_missing += 1
            if isinstance(previous, (int, float)) and isinstance(current, (int, float)):
                difference = abs(float(current) - float(previous))
                changes.append(difference)
                largest.append(
                    {
                        "listing_id": row.get("listing_id"),
                        "before": previous,
                        "after": current,
                        "absolute_change": difference,
                    }
                )
        largest.sort(
            key=lambda item: (-item["absolute_change"], str(item["listing_id"]))
        )
        feature_impact[field] = {
            "changed_listings": changed_count,
            "changed_rate": changed_count / len(after_rows) if after_rows else 0.0,
            "numeric_changes": len(changes),
            "missing_to_value": missing_to_value,
            "value_to_missing": value_to_missing,
            "median_absolute_change": _median(changes),
            "max_absolute_change": max(changes) if changes else None,
            "largest_changes": largest[:10],
        }
    return {
        "schema_version": "osm-relation-impact-v1",
        "before_available": bool(before_rows),
        "before_schema": (
            before_label
            or before_rows[0].get("geo_schema_version")
            if before_rows
            else "relation-free-output"
        ),
        "after_schema": (
            after_rows[0].get("geo_schema_version") if after_rows else None
        ),
        "relation_metadata": relation_metadata,
        "feature_impact": feature_impact,
    }


def build_semantic_audit(
    rows: Iterable[dict[str, Any]],
    catalog: GeoDataCatalog,
    pipeline: Any,
    *,
    before: Iterable[dict[str, Any]] | None = None,
    target_size: int = 40,
) -> dict[str, Any]:
    """Build deterministic stratified evidence bundles for human review."""

    rows = list(rows)
    before_by_id = {
        str(row.get("listing_id")): row for row in (before or [])
    }
    pairs: list[tuple[int, str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(row: dict[str, Any], field: str, stratum: str, score: float) -> None:
        key = (str(row.get("listing_id")), field)
        if key not in seen:
            seen.add(key)
            pairs.append(
                (int(score * -1_000_000), stratum, field, str(row.get("listing_id")))
            )

    for row in rows:
        for field in AUDIT_SHARE_LAYERS:
            value = row.get(field)
            if isinstance(value, (int, float)) and value >= 0.8:
                add(row, field, "saturation_extreme", float(value))

    for field in RELATION_IMPACT_FIELDS:
        changes = []
        for row in rows:
            old = before_by_id.get(str(row.get("listing_id")), {}).get(field)
            new = row.get(field)
            if isinstance(old, (int, float)) and isinstance(new, (int, float)):
                changes.append((abs(float(new) - float(old)), row))
        for change, row in sorted(
            changes, key=lambda item: (-item[0], str(item[1].get("listing_id")))
        )[:3]:
            add(row, field, "relation_impact", change + 1.0)

    for row in rows:
        for field in AUDIT_SHARE_LAYERS:
            value = row.get(field)
            if isinstance(value, (int, float)) and value < 0.8:
                add(row, field, "control", 0.8 - float(value))

    pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    if len(pairs) < target_size:
        for row in rows:
            for field in (*AUDIT_SHARE_LAYERS, *RELATION_IMPACT_FIELDS):
                key = (str(row.get("listing_id")), field)
                if key not in seen:
                    seen.add(key)
                    pairs.append(
                        (0, "control", field, str(row.get("listing_id")))
                    )
                    if len(pairs) >= target_size:
                        break
            if len(pairs) >= target_size:
                break
    pairs = pairs[: max(30, min(50, target_size))]
    rows_by_id = {str(row.get("listing_id")): row for row in rows}
    cases = []
    for _, stratum, field, listing_id in pairs:
        row = rows_by_id[listing_id]
        case = {
            "listing_id": listing_id,
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "feature": field,
            "stratum": stratum,
            "final_feature_value": row.get(field),
            "projected_crs": "local_equirectangular_east_north_m",
            "evidence": _semantic_feature_evidence(row, field, catalog, pipeline),
            "review_status": "QUESTIONABLE",
            "review_reason": "Requires human semantic/map inspection; no auto-pass.",
        }
        cases.append(case)
    return {
        "schema_version": "geo-semantic-audit-v1",
        "baseline_schema": "geo-v1-relation-free-cache",
        "current_schema": "geo-v4",
        "case_count": len(cases),
        "status_counts": {"PASS": 0, "QUESTIONABLE": len(cases), "FAIL": 0},
        "cases": cases,
    }


def _semantic_feature_evidence(
    row: dict[str, Any], field: str, catalog: GeoDataCatalog, pipeline: Any
) -> dict[str, Any]:
    latitude, longitude = float(row["latitude"]), float(row["longitude"])
    if field in AUDIT_DISTANCE_LAYERS:
        layer = AUDIT_DISTANCE_LAYERS[field]
        candidates = []
        seen: set[str] = set()
        for feature in catalog.layers.get(layer, []):
            stable_id = str(feature.tags.get("osm_id") or feature.feature_id)
            if stable_id in seen:
                continue
            seen.add(stable_id)
            distance = distance_to_feature_m(latitude, longitude, feature)
            candidates.append(
                {
                    "osm_id": feature.tags.get("osm_id"),
                    "osm_type": feature.tags.get("osm_type"),
                    "feature_id": feature.feature_id,
                    "layer": layer,
                    "category": feature.category,
                    "name": feature.name,
                    "tags": dict(feature.tags),
                    "geometry_type": feature.geometry_type,
                    "geometry_valid": bool(
                        feature.geometry_type == "Point"
                        or polygon_parts(feature.geometry_type, feature.coordinates)
                    ),
                    "geometry_repaired": False,
                    "distance_m": distance,
                    "geometry_source": feature.source,
                }
            )
        candidates.sort(key=lambda item: (item["distance_m"], str(item["feature_id"])))
        for index, candidate in enumerate(candidates[:5]):
            candidate["selected_nearest"] = index == 0
        return {
            "kind": "distance",
            "buffer_radius_m": None,
            "buffer_area_m2": None,
            "candidates_top5": candidates[:5],
            "selected_nearest": candidates[0] if candidates else None,
        }

    if field in AUDIT_COUNT_LAYERS:
        layer, radius = AUDIT_COUNT_LAYERS[field]
        index = pipeline._indexes.get(layer)
        features = index.within(latitude, longitude, radius) if index else []
        objects = []
        seen: set[str] = set()
        for feature in features:
            stable_id = str(feature.tags.get("osm_id") or feature.feature_id)
            if stable_id in seen:
                continue
            seen.add(stable_id)
            objects.append(
                {
                    "osm_id": feature.tags.get("osm_id"),
                    "osm_type": feature.tags.get("osm_type"),
                    "feature_id": feature.feature_id,
                    "layer": layer,
                    "category": feature.category,
                    "name": feature.name,
                    "tags": dict(feature.tags),
                    "geometry_type": feature.geometry_type,
                    "geometry_valid": True,
                    "geometry_repaired": False,
                    "distance_m": distance_to_feature_m(latitude, longitude, feature),
                    "geometry_source": feature.source,
                }
            )
        objects.sort(key=lambda item: (item["distance_m"], str(item["feature_id"])))
        return {
            "kind": "buffer_count",
            "buffer_radius_m": radius,
            "buffer_area_m2": math.pi * radius * radius,
            "calculated_count": len(objects),
            "objects_top5": objects[:5],
        }

    layer, radius = AUDIT_SHARE_LAYERS[field]
    index = pipeline._indexes.get(layer)
    features = index.within(latitude, longitude, radius) if index else []
    diagnostics = polygon_union_diagnostics(
        latitude, longitude, features, radius
    )
    diagnostics["kind"] = "land_share"
    diagnostics["buffer_radius_m"] = radius
    diagnostics["projected_crs"] = "local_equirectangular_east_north_m"
    return diagnostics


def write_json(payload: dict[str, Any], path: Path | str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def _distribution(values: Iterable[Any]) -> dict[str, Any]:
    clean = sorted(
        float(value)
        for value in values
        if isinstance(value, (int, float)) and math.isfinite(value)
    )
    if not clean:
        return {
            "count": 0,
            "min": None,
            "p05": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": len(clean),
        "min": clean[0],
        "p05": _percentile(clean, 0.05),
        "p25": _percentile(clean, 0.25),
        "median": _percentile(clean, 0.50),
        "p75": _percentile(clean, 0.75),
        "p95": _percentile(clean, 0.95),
        "max": clean[-1],
    }


def _audit_candidates(
    row: dict[str, Any], field: str, catalog: GeoDataCatalog | None
) -> dict[str, Any]:
    if catalog is None or field not in AUDIT_DISTANCE_LAYERS:
        return {"objects": [], "nearer_object_omitted": None}
    if not valid_coordinate(row.get("latitude"), row.get("longitude")):
        return {"objects": [], "nearer_object_omitted": None}
    latitude, longitude = float(row["latitude"]), float(row["longitude"])
    selected = row.get("nearest", {}).get(field) or {}
    selected_id = selected.get("feature_id")
    unique: dict[str, Any] = {}
    for feature in catalog.layers.get(AUDIT_DISTANCE_LAYERS[field], []):
        if feature.latitude is None or feature.longitude is None:
            continue
        stable_id = str(feature.tags.get("osm_id") or feature.feature_id)
        unique.setdefault(stable_id, feature)
    objects = []
    for feature in unique.values():
        distance = haversine_m(
            latitude,
            longitude,
            float(feature.latitude),
            float(feature.longitude),
        )
        objects.append(
            {
                "feature_id": feature.feature_id,
                "osm_id": feature.tags.get("osm_id"),
                "osm_type": feature.tags.get("osm_type"),
                "name": feature.name,
                "category": feature.category,
                "distance_m": distance,
                "tags": dict(feature.tags),
            }
        )
    objects.sort(key=lambda item: (item["distance_m"], str(item["feature_id"])))
    nearer = bool(
        selected_id
        and objects
        and objects[0]["feature_id"] != selected_id
        and objects[0]["distance_m"] < float(selected.get("distance_m", math.inf))
    )
    return {"objects": objects[:5], "nearer_object_omitted": nearer}


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _percentile(values: list[float], fraction: float) -> float:
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)
