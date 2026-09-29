"""Build the offline national geo-enrichment fixture artifacts.

This script reads existing local listing JSON only.  It never performs network
requests and never invokes the Batdongsan crawler.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path

from avm.geo import GeoDataCatalog, GeoEnrichmentPipeline
from avm.geo.cache import (
    GEO_FEATURE_SCHEMA_VERSION,
    PersistentGeoCache,
    compare_geo_features,
    group_coordinate_rows,
    grouping_report,
    normalize_coordinate,
)
from avm.geo.loaders import load_geojsonl
from avm.geo.pipeline import load_listing_rows
from avm.geo.quality import (
    build_manual_audit,
    build_quality_report,
    build_relation_impact_report,
    build_semantic_audit,
    write_json,
)
from avm.geo.storage import write_enriched_json, write_enriched_parquet

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data/raw/batdongsan_pilot_100.json"
OSM_PROCESSED = ROOT / "data/external/osm/processed"
OSM_METADATA = ROOT / "data/external/osm/vietnam-260916.metadata.json"
GEO_CACHE_PATH = ROOT / "data/processed/geo_cache/geo_point_cache.sqlite"
GLOBAL_SPARSE_LAYERS = {
    "airport",
    "coast",
    "railway_station",
    "urban_rail_operational",
    "urban_rail_planned",
}


def main() -> None:
    rows = load_listing_rows(FIXTURE)
    previous_enriched = _load_relation_baseline(rows)
    v3_enriched = _load_frozen_v3(rows)
    catalog = GeoDataCatalog()
    bbox = _fixture_bbox(rows, margin_degrees=0.5)
    for layer_path in sorted(OSM_PROCESSED.glob("*.geojsonl")):
        layer = layer_path.stem
        catalog.add_features(
            layer,
            load_geojsonl(
                layer_path,
                layer=layer,
                bbox=None if layer in GLOBAL_SPARSE_LAYERS else bbox,
            ),
        )
    _register_expected_missing_sources(catalog, osm_layers_loaded=bool(catalog.layers))
    pipeline = GeoEnrichmentPipeline(catalog)
    baseline = pipeline.enrich_many(rows)
    osm_snapshot = _osm_snapshot()
    with PersistentGeoCache(
        GEO_CACHE_PATH,
        osm_snapshot=osm_snapshot,
        geo_schema_version=GEO_FEATURE_SCHEMA_VERSION,
    ) as cache:
        cached_result = pipeline.enrich_many_cached(rows, cache)
        enriched = cached_result.rows

    evaluation = _run_cache_evaluation(pipeline, rows, osm_snapshot)
    comparison = compare_geo_features(baseline, enriched)
    grouping = group_coordinate_rows(rows)
    cache_report = {
        "cache_path": str(GEO_CACHE_PATH.relative_to(ROOT)),
        "osm_snapshot": osm_snapshot,
        "geo_schema_version": GEO_FEATURE_SCHEMA_VERSION,
        "coordinate_duplication": grouping_report(grouping),
        "production_run": cached_result.stats,
        "evaluation_runs": evaluation["runs"],
        "baseline_vs_cached": comparison,
        "version_invalidation": evaluation["version_invalidation"],
        "estimated_computation_reduction": {
            "before_computations": grouping.valid_listings,
            "after_computations": evaluation["runs"]["run_1"]["computations"],
            "reduction_rate": (
                1.0
                - evaluation["runs"]["run_1"]["computations"]
                / grouping.valid_listings
                if grouping.valid_listings
                else 0.0
            ),
        },
    }
    write_enriched_json(
        enriched, ROOT / "data/processed/batdongsan_geo_enriched_86.json"
    )
    write_enriched_parquet(
        enriched, ROOT / "data/processed/batdongsan_geo_enriched_86.parquet"
    )
    write_json(
        build_quality_report(enriched, catalog),
        ROOT / "data/quality/geo_enrichment_86_report.json",
    )
    relation_report = build_relation_impact_report(
        previous_enriched,
        v3_enriched,
        relation_metadata=_relation_metadata(),
        before_label="geo-v1-relation-free-cache",
    )
    relation_report["geo_v3_to_v4_semantic_impact"] = build_relation_impact_report(
        v3_enriched,
        enriched,
        relation_metadata=_relation_metadata(),
        before_label="geo-v3-frozen-baseline",
    )
    write_json(
        relation_report,
        ROOT / "data/quality/osm_relation_impact_report.json",
    )
    write_json(cache_report, ROOT / "data/quality/geo_cache_86_report.json")
    write_json(
        build_manual_audit(enriched, catalog=catalog, sample_size=15),
        ROOT / "data/quality/geo_manual_audit_15.json",
    )
    write_json(
        build_semantic_audit(
            enriched,
            catalog,
            pipeline,
            before=v3_enriched,
            target_size=40,
        ),
        ROOT / "data/quality/geo_semantic_audit_40.json",
    )
    _write_osm_semantic_support_reports()
    print(
        json.dumps(
            {
                "processed": len(enriched),
                "valid_coordinates": sum(row["coordinate_valid"] for row in enriched),
            },
            ensure_ascii=False,
        )
    )


def _osm_snapshot() -> str:
    if OSM_METADATA.exists():
        metadata = json.loads(OSM_METADATA.read_text(encoding="utf-8"))
        if metadata.get("snapshot"):
            return str(metadata["snapshot"])
    return "unknown"


def _load_existing_enriched() -> list[dict[str, object]]:
    path = ROOT / "data/processed/batdongsan_geo_enriched_86.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        return []
    rows = [dict(record) for record in records if isinstance(record, dict)]
    # The existing artifact is the relation-free geo-v1 baseline. Once a
    # geo-v2 artifact exists, avoid falsely presenting a same-version rerun as
    # a relation impact comparison.
    if rows and rows[0].get("geo_schema_version") == GEO_FEATURE_SCHEMA_VERSION:
        return []
    return rows


def _load_relation_baseline(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Reconstruct the pre-relation baseline from the retained geo-v1 cache."""

    normalized_points = [
        normalize_coordinate(row.get("latitude"), row.get("longitude"))
        for row in rows
    ]
    point_ids = [point.geo_point_id for point in normalized_points if point]
    if not point_ids or not GEO_CACHE_PATH.exists():
        return _load_existing_enriched()
    try:
        with PersistentGeoCache(
            GEO_CACHE_PATH,
            osm_snapshot=_osm_snapshot(),
            geo_schema_version="geo-v1",
        ) as cache:
            cached = cache.get_many([str(point_id) for point_id in point_ids])
    except (OSError, ValueError):
        return _load_existing_enriched()
    if len(cached) != len(set(str(point_id) for point_id in point_ids)):
        return _load_existing_enriched()
    baseline = []
    for row, point in zip(rows, normalized_points, strict=True):
        if point is None:
            return _load_existing_enriched()
        point_id = point.geo_point_id
        cache_row = cached.get(point_id)
        if cache_row is None:
            return _load_existing_enriched()
        restored = dict(row)
        restored.update(cache_row["feature_values"])
        restored["feature_status"] = cache_row["feature_status"]
        restored["nearest"] = cache_row["nearest"]
        restored["geo_schema_version"] = "geo-v1"
        baseline.append(restored)
    return baseline


def _load_frozen_v3(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Load the immutable pre-v4 pilot output for semantic-change comparison."""

    path = (
        ROOT
        / "data/quality/geo_v3_baseline_20260920/batdongsan_geo_enriched_86.json"
    )
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        return []
    by_id = {
        str(record.get("listing_id")): dict(record)
        for record in records
        if isinstance(record, dict)
    }
    restored = []
    for row in rows:
        record = by_id.get(str(row.get("listing_id")))
        if record is None:
            return []
        restored.append(record)
    return restored


def _relation_metadata() -> dict[str, object]:
    path = OSM_PROCESSED / "extraction_metadata.json"
    if not path.exists():
        return {"available": False}
    metadata = json.loads(path.read_text(encoding="utf-8"))
    stats = metadata.get("stats", {})
    relation_layers = {
        key.removeprefix("relation_candidate_"): value
        for key, value in stats.items()
        if key.startswith("relation_candidate_")
    }
    return {
        "available": True,
        "total_relations": stats.get("relations_seen", 0),
        "v1_relevant_relations": stats.get("relations_v1_relevant", 0),
        "non_relevant_relations": stats.get("relations_non_relevant", 0),
        "resolved_relations": stats.get("relations_resolved", 0),
        "still_unresolved_relations": stats.get("relations_geometry_unavailable", 0),
        "invalid_quarantine_relations": stats.get("relations_invalid_quarantine", 0),
        "candidate_layers": relation_layers,
        "processed_layer_counts": {
            key.removeprefix("written_"): value
            for key, value in stats.items()
            if key.startswith("written_")
        },
        "quarantine_path": stats.get("relation_quarantine_path"),
    }


def _run_cache_evaluation(
    pipeline: GeoEnrichmentPipeline,
    rows: list[dict[str, object]],
    osm_snapshot: str,
) -> dict[str, object]:
    """Measure deterministic first/second runs and version invalidation."""

    with tempfile.TemporaryDirectory(prefix="geo-cache-eval-") as temp_dir:
        cache_path = Path(temp_dir) / "geo_point_cache.sqlite"
        with PersistentGeoCache(
            cache_path,
            osm_snapshot=osm_snapshot,
            geo_schema_version=GEO_FEATURE_SCHEMA_VERSION,
        ) as cache:
            run_1 = pipeline.enrich_many_cached(rows, cache)
            run_2 = pipeline.enrich_many_cached(rows, cache)

        # Version invalidation is a point-level contract; one valid point is
        # sufficient and avoids repeating 73 expensive spatial computations.
        invalidation_rows = rows[:1]
        with PersistentGeoCache(
            cache_path,
            osm_snapshot=osm_snapshot,
            geo_schema_version="geo-v-test-schema",
        ) as schema_cache:
            schema_run = pipeline.enrich_many_cached(invalidation_rows, schema_cache)
        with PersistentGeoCache(
            cache_path,
            osm_snapshot="different-osm-snapshot",
            geo_schema_version=GEO_FEATURE_SCHEMA_VERSION,
        ) as snapshot_cache:
            snapshot_run = pipeline.enrich_many_cached(
                invalidation_rows, snapshot_cache
            )

    unique_points = run_1.stats["unique_geo_points"]
    invalidation_points = schema_run.stats["unique_geo_points"]
    return {
        "runs": {"run_1": run_1.stats, "run_2": run_2.stats},
        "version_invalidation": {
            "same_snapshot_same_schema_hit": run_2.stats["cache_hits"]
            == unique_points,
            "different_schema_miss": schema_run.stats["cache_misses"]
            == invalidation_points,
            "different_snapshot_miss": snapshot_run.stats["cache_misses"]
            == invalidation_points,
            "schema_run": schema_run.stats,
            "snapshot_run": snapshot_run.stats,
        },
    }


def _register_expected_missing_sources(
    catalog: GeoDataCatalog, *, osm_layers_loaded: bool
) -> None:
    sources = (
        (
            "osm_vietnam",
            "https://download.geofabrik.de/asia/vietnam.html",
            "National OSM points, roads and landuse",
            "vietnam-latest.osm.pbf",
            "approximately 1-2 GB; release dependent",
            True,
        ),
        (
            "population",
            "WorldPop Vietnam population density raster",
            "population_density_1km",
            "Vietnam population GeoTIFF",
            "typically >50 MB for national raster",
            True,
        ),
        (
            "nightlight",
            "NOAA/EOG VIIRS nighttime lights",
            "nightlight_mean_1km",
            "Vietnam nighttime-lights GeoTIFF",
            "typically >50 MB for national raster",
            False,
        ),
        (
            "elevation",
            "Copernicus DEM GLO-30 or equivalent",
            "elevation_m",
            "Vietnam DEM GeoTIFF",
            "typically >50 MB for national mosaic",
            False,
        ),
        (
            "flood_risk",
            "National flood-risk or World Bank/GFDRR hazard raster",
            "flood_risk_score",
            "Vietnam flood-risk GeoTIFF",
            "typically >50 MB; product dependent",
            False,
        ),
        (
            "urban_rail_registry",
            "Curated national urban rail registry",
            "operational/planned rail separation",
            "CSV or GeoJSON",
            "small; source not local",
            False,
        ),
    )
    for name, source, purpose, expected_file, size, required in sources:
        if name == "osm_vietnam" and osm_layers_loaded:
            continue
        catalog.register_unavailable(
            name,
            source=source,
            purpose=purpose,
            expected_file=expected_file,
            approximate_size=size,
            required=required,
        )


def _fixture_bbox(
    rows: list[dict[str, object]], margin_degrees: float
) -> tuple[float, float, float, float] | None:
    coordinates = [
        (float(row["latitude"]), float(row["longitude"]))
        for row in rows
        if row.get("latitude") is not None and row.get("longitude") is not None
    ]
    if not coordinates:
        return None
    latitudes, longitudes = zip(*coordinates, strict=True)
    return (
        min(latitudes) - margin_degrees,
        max(latitudes) + margin_degrees,
        min(longitudes) - margin_degrees,
        max(longitudes) + margin_degrees,
    )


def _write_osm_semantic_support_reports() -> None:
    """Persist bounded relation/area and way-vs-relation evidence reports."""

    quarantine_path = OSM_PROCESSED / "relation_quarantine.json"
    quarantine = (
        json.loads(quarantine_path.read_text(encoding="utf-8"))
        if quarantine_path.exists()
        else []
    )
    relation_cases = []
    for relation in quarantine:
        tags = relation.get("tags", {})
        layers = relation.get("candidate_layers", [])
        reason = relation.get("reason", "unknown")
        if "malformed" in reason:
            classification = "MALFORMED"
        elif set(layers) & {
            "green_land",
            "park",
            "lake",
            "water",
            "industrial",
            "commercial",
        }:
            classification = "NEEDS_SUPPORT"
        else:
            classification = "LOW_IMPACT"
        relation_cases.append(
            {
                "osm_id": relation.get("osm_id"),
                "osm_type": relation.get("osm_type"),
                "candidate_layers": layers,
                "reason": reason,
                "name": tags.get("name") or tags.get("name:en"),
                "tags": tags,
                "classification": classification,
                "fixture_proximity_evaluable": False,
                "impact_note": (
                    "No assembled geometry is available for point-distance testing; "
                    "classification is conservative and must not be read as a map pass."
                ),
            }
        )
    write_json(
        {
            "schema_version": "osm-unresolved-relation-audit-v1",
            "total_unresolved_relations": len(relation_cases),
            "status_counts": dict(
                Counter(case["classification"] for case in relation_cases)
            ),
            "cases": relation_cases,
        },
        ROOT / "data/quality/osm_unresolved_relation_audit.json",
    )

    metadata = json.loads(
        (OSM_PROCESSED / "extraction_metadata.json").read_text(encoding="utf-8")
    )
    stats = metadata.get("stats", {})
    invalid_count = int(stats.get("areas_geometry_invalid", 0) or 0)
    write_json(
        {
            "schema_version": "osm-invalid-area-audit-v1",
            "invalid_area_count": invalid_count,
            "breakdown_available": False,
            "cases": [],
            "handling": "dropped",
            "geometry_repaired_count": 0,
            "used_in_final_calculation_count": 0,
            "limitation": (
                "The completed extraction retained only the aggregate invalid-area "
                "counter. Invalid objects were excluded; per-object tags/layers were "
                "not persisted in that extraction snapshot. A future extraction can "
                "enable quarantine detail without changing the cache contract."
            ),
        },
        ROOT / "data/quality/osm_invalid_area_audit.json",
    )

    counts: dict[str, Counter[str]] = {}
    unique_ids: dict[str, set[tuple[str, str]]] = {}
    for layer_path in sorted(OSM_PROCESSED.glob("*.geojsonl")):
        layer = layer_path.stem
        layer_counts = counts.setdefault(layer, Counter())
        layer_ids = unique_ids.setdefault(layer, set())
        for line in layer_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            feature = json.loads(line)
            properties = feature.get("properties", {})
            osm_type = str(properties.get("osm_type") or "unknown")
            osm_id = str(properties.get("osm_id") or properties.get("feature_id"))
            layer_counts[osm_type] += 1
            layer_ids.add((osm_type, osm_id))
    write_json(
        {
            "schema_version": "osm-way-relation-contribution-v1",
            "layers": {
                layer: {
                    "stored_feature_count": sum(counts[layer].values()),
                    "unique_osm_object_count": len(unique_ids[layer]),
                    "by_osm_type": dict(counts[layer]),
                    "duplicate_object_rows": sum(counts[layer].values())
                    - len(unique_ids[layer]),
                }
                for layer in sorted(counts)
            },
            "note": (
                "Counts are extracted-layer provenance evidence. The enrichment "
                "pipeline deduplicates POI ids for count/diversity metrics; polygon "
                "land-share uses union occupancy to avoid overlap inflation."
            ),
        },
        ROOT / "data/quality/osm_way_relation_contribution.json",
    )


if __name__ == "__main__":
    main()
