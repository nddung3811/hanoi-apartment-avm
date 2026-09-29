"""Build the frozen GEO v4 human-review package and QGIS GeoJSON evidence.

This script is intentionally an audit/export tool.  It does not change feature
definitions, geometry calculations, cache semantics, crawler state, or raw data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from avm.geo.geometry import distance_to_feature_m, polygon_parts
from avm.geo.loaders import load_geojsonl
from avm.geo.models import GeoDataCatalog, GeoFeature
from avm.geo.pipeline import load_listing_rows
from avm.geo.quality import AUDIT_DISTANCE_LAYERS, AUDIT_SHARE_LAYERS

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data/raw/batdongsan_pilot_100.json"
ENRICHED = ROOT / "data/processed/batdongsan_geo_enriched_86.json"
SEMANTIC = ROOT / "data/quality/geo_semantic_audit_40.json"
MANUAL = ROOT / "data/quality/geo_manual_audit_15.json"
RELATION_IMPACT = ROOT / "data/quality/osm_relation_impact_report.json"
V3_BASELINE = (
    ROOT / "data/quality/geo_v3_baseline_20260920"
    / "batdongsan_geo_enriched_86.json"
)
OSM_PROCESSED = ROOT / "data/external/osm/processed"
REVIEW_JSON = ROOT / "data/quality/geo_manual_review_18.json"
REVIEW_TEMPLATE = ROOT / "data/quality/geo_manual_review_template.json"
REVIEW_GEOJSON = ROOT / "data/quality/geo_manual_review_18.geojson"
REVIEW_MANIFEST = ROOT / "data/quality/geo_manual_review_18_manifest.json"
REVIEW_AGAIN_CASE_IDS = {
    "geo-v4-review-16-41924361",
    "geo-v4-review-17-42527084",
    "geo-v4-review-18-37484807",
}

NEAREST_FIELDS = {
    **AUDIT_DISTANCE_LAYERS,
    "distance_lake_m": "lake",
}
NEAREST_FIELDS = {
    "distance_school_m": "school",
    "distance_hospital_m": "hospital",
    "distance_mall_m": "mall",
    "distance_park_m": "park",
    "distance_lake_m": "lake",
    "distance_river_m": "river",
    "distance_industrial_zone_m": "industrial",
    "distance_railway_station_m": "railway_station",
    "distance_airport_m": "airport",
}
NEAREST_RADIUS_M = {
    "distance_school_m": 5_000.0,
    "distance_hospital_m": 5_000.0,
    "distance_mall_m": 10_000.0,
    "distance_park_m": 5_000.0,
    "distance_lake_m": 5_000.0,
    "distance_industrial_zone_m": 10_000.0,
    "distance_railway_station_m": 30_000.0,
    "distance_airport_m": 100_000.0,
}
LAND_FIELDS = {
    **AUDIT_SHARE_LAYERS,
}
BUFFER_COUNT_FIELDS = {
    "schools_1km": ("school", 1_000.0),
    "universities_3km": ("university", 3_000.0),
    "hospitals_2km": ("hospital", 2_000.0),
    "malls_3km": ("mall", 3_000.0),
    "parks_1km": ("park", 1_000.0),
    "urban_rail_stations_2km": ("urban_rail_operational", 2_000.0),
    "tourist_attractions_3km": ("tourist_attraction", 3_000.0),
    "hotels_3km": ("hotel", 3_000.0),
    "cultural_pois_3km": ("cultural_poi", 3_000.0),
}


def main() -> None:
    listings = {str(row["listing_id"]): row for row in load_listing_rows(FIXTURE)}
    enriched = _records(ENRICHED)
    enriched_by_id = {str(row["listing_id"]): row for row in enriched}
    semantic = json.loads(SEMANTIC.read_text(encoding="utf-8"))
    selected = _select_cases(semantic["cases"])
    catalog = _load_catalog(listings.values())
    existing_reviews = _existing_reviews()
    manual_by_id = {
        str(case["listing_id"]): case
        for case in json.loads(MANUAL.read_text(encoding="utf-8"))["cases"]
    }
    v3_by_id = {
        str(row["listing_id"]): row for row in _records(V3_BASELINE)
    }

    review_cases = []
    geojson_features = []
    for index, semantic_case in enumerate(selected, start=1):
        listing_id = str(semantic_case["listing_id"])
        row = enriched_by_id[listing_id]
        listing = listings.get(listing_id, {})
        case_id = f"geo-v4-review-{index:02d}-{listing_id}"
        primary = _primary_evidence(semantic_case, row, catalog)
        nearest_checks = {
            field: _nearest_check(row, field, catalog, manual_by_id.get(listing_id))
            for field in NEAREST_FIELDS
        }
        v3_value = v3_by_id.get(listing_id, {}).get(semantic_case["feature"])
        review_case = {
            "case_id": case_id,
            "selection_source": "geo_semantic_audit_40",
            "selection_stratum": semantic_case.get("stratum"),
            "selection_reason": _selection_reason(semantic_case),
            "listing_id": listing_id,
            "project": listing.get("project"),
            "location": {
                "full_location": listing.get("full_location"),
                "district": listing.get("district"),
                "ward": listing.get("ward"),
            },
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "feature": semantic_case["feature"],
            "predicted_value": row.get(semantic_case["feature"]),
            "v3_reference": {
                "value": v3_value,
                "previously_saturated": (
                    semantic_case["feature"] in LAND_FIELDS
                    and isinstance(v3_value, (int, float))
                    and v3_value >= 0.8
                ),
            },
            "primary_evidence": primary,
            "nearest_distance_checks": nearest_checks,
            "review": _preserve_review(existing_reviews, case_id),
        }
        review_cases.append(review_case)
        geojson_features.extend(
            _case_geojson(case_id, review_case, primary, nearest_checks, catalog)
        )

    status_counts = _status_counts(review_cases)
    review_payload = {
        "schema_version": "geo-v4-manual-review-package-v2",
        "candidate_schema": "geo-v4",
        "source_semantic_audit": str(SEMANTIC.relative_to(ROOT)),
        "case_count": len(review_cases),
        "status_counts": status_counts,
        "previous_review_preserved": True,
        "review_again_case_ids": sorted(REVIEW_AGAIN_CASE_IDS),
        "review_instructions": (
            "Open the GeoJSON in QGIS or a map viewer. Review each case against "
            "the listed OSM object geometry and alternatives. Do not change status "
            "without a human map check."
        ),
        "cases": review_cases,
    }
    _write_json(review_payload, REVIEW_JSON)
    _write_json(
        {
            "schema_version": "geo-v4-manual-review-template-v1",
            "instructions": (
                "Copy one case and fill map_review/reason after human inspection."
            ),
            "allowed_map_review": ["PASS", "QUESTIONABLE", "FAIL"],
            "case_template": {
                "case_id": "",
                "feature": "",
                "expected": None,
                "computed": None,
                "map_review": "QUESTIONABLE",
                "reason": "",
            },
        },
        REVIEW_TEMPLATE,
    )
    _write_json(
        {
            "schema_version": "geo-v4-manual-review-manifest-v2",
            "candidate_schema": "geo-v4",
            "generated_from": {
                "semantic_audit": str(SEMANTIC.relative_to(ROOT)),
                "enriched_fixture": str(ENRICHED.relative_to(ROOT)),
                "osm_processed_dir": str(OSM_PROCESSED.relative_to(ROOT)),
            },
            "artifacts": [
                {
                    "path": str(REVIEW_JSON.relative_to(ROOT)),
                    "purpose": "18 cases and complete review evidence",
                },
                {
                    "path": str(REVIEW_GEOJSON.relative_to(ROOT)),
                    "purpose": "QGIS/map-viewer geometry evidence",
                },
                {
                    "path": str(REVIEW_TEMPLATE.relative_to(ROOT)),
                    "purpose": "human review form",
                },
                {
                    "path": "data/quality/geo_manual_review_18_README.md",
                    "purpose": "review instructions and status preservation",
                },
                {
                    "path": "docs/architecture/geo_v1_contract.md",
                    "purpose": "frozen GEO V1 contract",
                },
            ],
            "case_count": len(review_cases),
            "status_counts": status_counts,
            "review_again_case_ids": sorted(REVIEW_AGAIN_CASE_IDS),
            "auto_pass": False,
            "feature_values_changed": False,
            "network_requests": 0,
            "crawler_modified": False,
        },
        REVIEW_MANIFEST,
    )
    _write_json(
        {"type": "FeatureCollection", "features": geojson_features},
        REVIEW_GEOJSON,
    )
    print(
        json.dumps(
            {"cases": len(review_cases), "geojson_features": len(geojson_features)}
        )
    )


def _select_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 18 deterministic, stratified cases without auto-passing them."""

    priority_fields = [
        "green_share_1km",
        "water_share_1km",
        "industrial_land_share_3km",
        "commercial_land_share_3km",
        "distance_lake_m",
        "distance_industrial_zone_m",
        "distance_park_m",
        "parks_1km",
        "distance_river_m",
    ]
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for field in priority_fields:
        pool = [case for case in cases if case.get("feature") == field]
        pool.sort(
            key=lambda case: (
                -float(case.get("final_feature_value") or 0.0)
                if "share" in field
                else float(case.get("final_feature_value") or 0.0),
                str(case.get("listing_id")),
            )
        )
        for case in pool[:2]:
            key = (str(case["listing_id"]), str(case["feature"]))
            if key not in seen:
                selected.append(case)
                seen.add(key)
    controls = [case for case in cases if case.get("stratum") == "control"]
    controls.sort(
        key=lambda case: (
            float(case.get("final_feature_value") or 0.0),
            str(case["listing_id"]),
        )
    )
    for case in controls:
        key = (str(case["listing_id"]), str(case["feature"]))
        if key not in seen:
            selected.append(case)
            seen.add(key)
        if len(selected) >= 18:
            break
    if len(selected) < 18:
        for case in cases:
            key = (str(case["listing_id"]), str(case["feature"]))
            if key not in seen:
                selected.append(case)
                seen.add(key)
            if len(selected) >= 18:
                break
    return selected[:18]


def _selection_reason(case: dict[str, Any]) -> str:
    feature = str(case["feature"])
    if "share" in feature:
        return "Land-share extreme/control and previous-v3 saturation comparison."
    if feature in {"distance_lake_m", "distance_industrial_zone_m", "distance_park_m"}:
        return "Relation-impact distance example."
    if feature in {"parks_1km", "water_share_1km"}:
        return "Relation-impact count/share example."
    return "Stratified control example."


def _primary_evidence(
    semantic_case: dict[str, Any], row: dict[str, Any], catalog: GeoDataCatalog
) -> dict[str, Any]:
    evidence = dict(semantic_case.get("evidence") or {})
    feature = str(semantic_case["feature"])
    if feature in LAND_FIELDS:
        polygons = [
            _normalize_object_payload(contribution, catalog)
            for contribution in evidence.get("contributions", [])
        ]
        for polygon in polygons:
            polygon["intersects_buffer"] = bool(
                float(polygon.get("intersection_area_m2") or 0.0) > 0.0
            )
            polygon["counted"] = polygon["intersects_buffer"]
            if not polygon["intersects_buffer"]:
                polygon["not_counted_reason"] = "zero intersection with metric buffer"
        return {
            "kind": "land_share",
            "buffer_radius_m": evidence.get("buffer_radius_m"),
            "share": row.get(feature),
            "buffer_area_m2": evidence.get("buffer_area_m2"),
            "union_intersection_area_m2": evidence.get("union_intersection_area_m2"),
            "polygons": polygons,
        }
    if feature in BUFFER_COUNT_FIELDS:
        layer, radius = BUFFER_COUNT_FIELDS[feature]
        objects = _buffer_objects(
            row, field=feature, layer=layer, radius=radius, catalog=catalog
        )
        return {
            "kind": "buffer_count",
            "buffer_radius_m": radius,
            "computed_count": row.get(feature),
            "objects": objects,
            "contributor_count": sum(bool(item["counted"]) for item in objects),
        }
    if feature in NEAREST_FIELDS:
        selected = _normalize_object_payload(
            evidence.get("selected_nearest") or {}, catalog
        )
        alternatives = [
            _normalize_object_payload(candidate, catalog)
            for candidate in evidence.get("candidates_top5", [])
        ]
        return {
            "kind": "nearest_distance",
            "computed_distance_m": row.get(feature),
            "selected": selected,
            "alternatives_top5": alternatives,
        }
    return {
        "kind": evidence.get("kind", "feature"),
        "computed_value": row.get(feature),
        "evidence": evidence,
    }


def _nearest_check(
    row: dict[str, Any],
    field: str,
    catalog: GeoDataCatalog,
    manual_case: dict[str, Any] | None,
) -> dict[str, Any]:
    layer = NEAREST_FIELDS[field]
    features = catalog.layers.get(layer, [])
    unique: dict[str, GeoFeature] = {}
    for feature in features:
        unique.setdefault(feature.feature_id, feature)
    latitude, longitude = float(row["latitude"]), float(row["longitude"])
    candidates = sorted(
        (
            _object_payload(
                feature, distance_to_feature_m(latitude, longitude, feature)
            )
            for feature in unique.values()
        ),
        key=lambda item: (item["distance_m"], item["feature_id"]),
    )
    predicted = row.get(field)
    if manual_case:
        cached = manual_case.get("candidate_objects", {}).get(field, {}).get("objects")
        if cached:
            candidates = [
                _normalize_object_payload(candidate, catalog) for candidate in cached
            ]
    return {
        "layer": layer,
        "computed_distance_m": predicted,
        "selected": candidates[0] if candidates else None,
        "alternatives_top5": candidates[:5],
    }


def _buffer_objects(
    row: dict[str, Any],
    *,
    field: str,
    layer: str,
    radius: float,
    catalog: GeoDataCatalog,
) -> list[dict[str, Any]]:
    """Export the same within-radius object set used by the count index."""

    latitude, longitude = float(row["latitude"]), float(row["longitude"])
    unique: dict[str, GeoFeature] = {}
    for feature in catalog.layers.get(layer, []):
        unique.setdefault(feature.feature_id, feature)
    objects = []
    for feature in unique.values():
        distance = distance_to_feature_m(latitude, longitude, feature)
        if distance > radius:
            continue
        payload = _object_payload(feature, distance)
        payload.update(
            {
                "field": field,
                "intersects_buffer": True,
                "counted": True,
                "reason": "within metric radius; included by SpatialIndex count",
            }
        )
        objects.append(payload)
    return sorted(objects, key=lambda item: (item["distance_m"], item["feature_id"]))


def _case_geojson(
    case_id: str,
    review_case: dict[str, Any],
    primary: dict[str, Any],
    nearest_checks: dict[str, dict[str, Any]],
    catalog: GeoDataCatalog,
) -> list[dict[str, Any]]:
    lat, lon = float(review_case["latitude"]), float(review_case["longitude"])
    output = [
        _geo_feature(
            {"type": "Point", "coordinates": [lon, lat]},
            {
                "case_id": case_id,
                "feature": review_case["feature"],
                "role": "listing_point",
            },
        )
    ]
    if primary.get("kind") == "land_share":
        radius = float(primary.get("buffer_radius_m") or 0.0)
        if radius:
            output.append(_geo_feature(
                _buffer_geometry(lat, lon, radius),
                {
                    "case_id": case_id,
                    "feature": review_case["feature"],
                    "role": "metric_buffer",
                    "buffer_radius_m": radius,
                },
            ))
        for contribution in primary.get("polygons", []):
            feature = _find_feature(
                catalog, contribution.get("feature_id"), contribution
            )
            if feature is not None:
                output.append(_geo_feature(
                    _feature_geometry(feature),
                    _audit_properties(case_id, review_case["feature"], feature, {
                        "role": "land_share_contributor",
                        "selected": True,
                        "intersection_area_m2": contribution.get(
                            "intersection_area_m2"
                        ),
                        "union_assigned_area_m2": contribution.get(
                            "union_assigned_area_m2"
                        ),
                        "share": primary.get("share"),
                    }),
                ))
    if primary.get("kind") == "buffer_count":
        for position, contributor in enumerate(primary.get("objects", []), start=1):
            feature = _find_feature(catalog, contributor.get("feature_id"), contributor)
            if feature is None:
                continue
            output.append(_geo_feature(
                _feature_geometry(feature),
                _audit_properties(case_id, review_case["feature"], feature, {
                    "role": "buffer_count_contributor",
                    "selected": True,
                    "counted": contributor.get("counted"),
                    "intersects_buffer": contributor.get("intersects_buffer"),
                    "computed_distance_m": contributor.get("distance_m"),
                    "candidate_rank": position,
                    "reason": contributor.get("reason"),
                }),
            ))
    for field, check in nearest_checks.items():
        for position, candidate in enumerate(check.get("alternatives_top5", [])):
            feature = _find_feature(catalog, candidate.get("feature_id"), candidate)
            if feature is None:
                continue
            output.append(_geo_feature(
                _feature_geometry(feature),
                _audit_properties(case_id, field, feature, {
                    "role": "nearest_candidate",
                    "selected": position == 0,
                    "computed_distance_m": candidate.get("distance_m"),
                    "candidate_rank": position + 1,
                }),
            ))
    return output


def _load_catalog(rows: Any) -> GeoDataCatalog:
    bbox = _fixture_bbox(rows)
    catalog = GeoDataCatalog()
    for path in sorted(OSM_PROCESSED.glob("*.geojsonl")):
        layer = path.stem
        catalog.add_features(layer, load_geojsonl(path, layer=layer, bbox=bbox))
    return catalog


def _fixture_bbox(rows: Any) -> tuple[float, float, float, float] | None:
    coordinates = [
        (float(row["latitude"]), float(row["longitude"]))
        for row in rows
        if row.get("latitude") is not None and row.get("longitude") is not None
    ]
    if not coordinates:
        return None
    lats, lons = zip(*coordinates, strict=True)
    return min(lats) - 0.5, max(lats) + 0.5, min(lons) - 0.5, max(lons) + 0.5


def _object_id(feature: GeoFeature) -> str:
    return str(feature.tags.get("osm_id") or feature.feature_id)


def _object_payload(feature: GeoFeature, distance: float) -> dict[str, Any]:
    object_id = _object_id(feature)
    object_type = str(feature.tags.get("osm_type") or object_id.split("/", 1)[0])
    return {
        "feature_id": feature.feature_id,
        "osm_id": object_id,
        "osm_type": object_type,
        "name": feature.name,
        "category": feature.category,
        "layer": feature.layer,
        "tags": dict(feature.tags),
        "geometry_type": feature.geometry_type,
        "geometry_valid": _geometry_is_valid(feature),
        "geometry_repaired": False,
        "distance_m": distance,
        "source": feature.source,
    }


def _find_feature(
    catalog: GeoDataCatalog, feature_id: str | None, payload: dict[str, Any]
) -> GeoFeature | None:
    for features in catalog.layers.values():
        for feature in features:
            if feature.feature_id == feature_id:
                return feature
    object_id = payload.get("osm_id")
    for features in catalog.layers.values():
        for feature in features:
            if _object_id(feature) == object_id:
                return feature
    return None


def _normalize_object_payload(
    payload: dict[str, Any], catalog: GeoDataCatalog
) -> dict[str, Any]:
    result = dict(payload)
    feature = _find_feature(catalog, result.get("feature_id"), result)
    if feature is None:
        return result
    object_id = _object_id(feature)
    result["osm_id"] = object_id
    result["osm_type"] = str(
        feature.tags.get("osm_type") or object_id.split("/", 1)[0]
    )
    result.setdefault("layer", feature.layer)
    result.setdefault("name", feature.name)
    result.setdefault("tags", dict(feature.tags))
    result.setdefault("source", feature.source)
    return result


def _feature_geometry(feature: GeoFeature) -> dict[str, Any]:
    return {"type": feature.geometry_type, "coordinates": feature.coordinates}


def _geometry_is_valid(feature: GeoFeature) -> bool:
    if feature.geometry_type in {"Point", "LineString", "MultiLineString"}:
        return bool(feature.coordinates)
    return bool(
        feature.geometry_type in {"Polygon", "MultiPolygon"}
        and polygon_parts(feature.geometry_type, feature.coordinates)
    )


def _audit_properties(
    case_id: str, field: str, feature: GeoFeature, extra: dict[str, Any]
) -> dict[str, Any]:
    payload = _object_payload(feature, float(extra.get("computed_distance_m") or 0.0))
    return {
        "case_id": case_id,
        "feature": field,
        "role": extra.get("role"),
        "osm_id": payload["osm_id"],
        "osm_type": payload["osm_type"],
        "layer": feature.layer,
        "name": feature.name,
        "tags_json": json.dumps(dict(feature.tags), ensure_ascii=False, sort_keys=True),
        **{key: value for key, value in extra.items() if key != "role"},
    }


def _geo_feature(
    geometry: dict[str, Any], properties: dict[str, Any]
) -> dict[str, Any]:
    return {"type": "Feature", "geometry": geometry, "properties": properties}


def _buffer_geometry(
    latitude: float, longitude: float, radius_m: float
) -> dict[str, Any]:
    earth_radius_m = 6_371_008.8
    lat_delta = radius_m / earth_radius_m * 180.0 / math.pi
    lon_delta = (
        radius_m
        / (earth_radius_m * math.cos(math.radians(latitude)))
        * 180.0
        / math.pi
    )
    ring = [
        [
            longitude + lon_delta * math.cos(angle),
            latitude + lat_delta * math.sin(angle),
        ]
        for angle in [2.0 * math.pi * index / 64.0 for index in range(65)]
    ]
    return {"type": "Polygon", "coordinates": [ring]}


def _records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else payload
    return [dict(row) for row in records if isinstance(row, dict)]


def _existing_reviews() -> dict[str, dict[str, Any]]:
    if not REVIEW_JSON.exists():
        return {}
    payload = json.loads(REVIEW_JSON.read_text(encoding="utf-8"))
    return {
        str(case.get("case_id")): dict(case.get("review") or {})
        for case in payload.get("cases", [])
        if case.get("case_id")
    }


def _preserve_review(
    existing: dict[str, dict[str, Any]], case_id: str
) -> dict[str, Any]:
    previous = dict(existing.get(case_id) or {})
    old_status = previous.get("map_review") or "QUESTIONABLE"
    if case_id in REVIEW_AGAIN_CASE_IDS:
        return {
            "map_review": "REVIEW_AGAIN",
            "previous_map_review": old_status,
            "reason": "Exporter evidence was corrected; human review must be repeated.",
        }
    if old_status in {"PASS", "QUESTIONABLE", "FAIL"}:
        return previous
    return {
        "map_review": "QUESTIONABLE",
        "reason": "Human map/QGIS review required; no automated pass.",
    }


def _status_counts(cases: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        status = str(case.get("review", {}).get("map_review", "QUESTIONABLE"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
