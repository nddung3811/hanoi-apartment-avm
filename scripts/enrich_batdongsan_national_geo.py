"""Compute missing GEO v4 features for a frozen national AVM dataset offline."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from avm.geo import GeoDataCatalog, GeoEnrichmentPipeline
from avm.geo.cache import GEO_FEATURE_SCHEMA_VERSION, PersistentGeoCache
from avm.geo.loaders import load_geojsonl
from avm.geo.pipeline import FEATURE_FIELDS

ROOT = Path(__file__).resolve().parents[1]
OSM_LAYERS = ROOT / "data/external/osm/processed"
OSM_METADATA = ROOT / "data/external/osm/vietnam-260916.metadata.json"
GEO_CACHE = ROOT / "data/processed/geo_cache/geo_point_cache.sqlite"
GLOBAL_LAYERS = {
    "airport",
    "coast",
    "railway_station",
    "urban_rail_operational",
    "urban_rail_planned",
}


def _geo_eligible(row: dict) -> bool:
    return bool(row.get("geo_point_id")) and (
        row.get("coordinate_quality") == "valid"
        or row.get("coordinate_resolution_status") == "project_map_proxy"
    )


def _bbox(rows: list[dict]) -> tuple[float, float, float, float]:
    latitudes = [float(row["latitude"]) for row in rows]
    longitudes = [float(row["longitude"]) for row in rows]
    return (
        min(latitudes) - 0.5,
        max(latitudes) + 0.5,
        min(longitudes) - 0.5,
        max(longitudes) + 0.5,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/processed/national_geo"
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=0,
        help="0 means all eligible points; positive for a bounded test.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50,
        help="Commit computed points to the GEO cache after each chunk.",
    )
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows = payload["records"]
    if not isinstance(rows, list):
        raise ValueError("Input must contain records")
    osm = json.loads(OSM_METADATA.read_text(encoding="utf-8"))
    osm_snapshot = str(osm["snapshot"])
    by_city: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if _geo_eligible(row):
            by_city[str(row.get("city") or "UNKNOWN")].append(row)
    computed = 0
    city_stats: dict[str, dict] = {}
    with PersistentGeoCache(
        GEO_CACHE,
        osm_snapshot=osm_snapshot,
        geo_schema_version=GEO_FEATURE_SCHEMA_VERSION,
    ) as cache:
        for city, city_rows in sorted(by_city.items()):
            keys = list(dict.fromkeys(row["geo_point_id"] for row in city_rows))
            missing = set(keys) - cache.get_many(keys).keys()
            if args.max_points:
                budget = max(0, args.max_points - computed)
                missing = set(sorted(missing)[:budget])
            selected = [row for row in city_rows if row["geo_point_id"] in missing]
            if not selected:
                city_stats[city] = {"eligible": len(city_rows), "computed": 0}
                continue
            catalog = GeoDataCatalog()
            bbox = _bbox(selected)
            for layer_path in sorted(OSM_LAYERS.glob("*.geojsonl")):
                layer = layer_path.stem
                catalog.add_features(
                    layer,
                    load_geojsonl(
                        layer_path,
                        layer=layer,
                        bbox=None if layer in GLOBAL_LAYERS else bbox,
                    ),
                )
            pipeline = GeoEnrichmentPipeline(catalog)
            inputs = [
                {
                    "listing_id": row["observation_id"],
                    "latitude": row["latitude"],
                    "longitude": row["longitude"],
                    "city": row["city"],
                    "district": row["district"],
                }
                for row in selected
            ]
            city_computed = 0
            for start in range(0, len(inputs), args.chunk_size):
                result = pipeline.enrich_many_cached(
                    inputs[start : start + args.chunk_size], cache
                )
                city_computed += result.stats["computations"]
                computed += result.stats["computations"]
                print(
                    f"city={city} computed={city_computed}/{len(inputs)}",
                    flush=True,
                )
            city_stats[city] = {
                "eligible": len(city_rows),
                "computed": city_computed,
            }
        cached = cache.get_many(
            list({row["geo_point_id"] for group in by_city.values() for row in group})
        )
    enriched = []
    for row in rows:
        result = dict(row)
        geo = cached.get(row.get("geo_point_id"))
        if geo and _geo_eligible(row):
            result.update(
                {field: geo["feature_values"].get(field) for field in FEATURE_FIELDS}
            )
            result["geo_status"] = "geo_v4_current_map_only"
            result["geo_feature_status"] = geo["feature_status"]
            result["geo_provenance"] = {
                "osm_snapshot": osm_snapshot,
                "geo_schema_version": GEO_FEATURE_SCHEMA_VERSION,
                "generated_at": geo["generated_at"],
            }
        enriched.append(result)
    source_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()
    output = (
        args.output_dir
        / f"{source_hash[:12]}-{osm_snapshot}-{GEO_FEATURE_SCHEMA_VERSION}"
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "modeling_dataset.json").write_text(
        json.dumps({"records": enriched}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = {
        "schema_version": "batdongsan-national-geo-v1",
        "source_dataset": str(args.input),
        "source_sha256": source_hash,
        "osm_snapshot": osm_snapshot,
        "geo_schema_version": GEO_FEATURE_SCHEMA_VERSION,
        "eligible_rows": sum(len(group) for group in by_city.values()),
        "enriched_rows": sum(
            row["geo_status"] == "geo_v4_current_map_only" for row in enriched
        ),
        "computed_points_this_run": computed,
        "city_stats": city_stats,
        "current_map_only": True,
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), **report}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
