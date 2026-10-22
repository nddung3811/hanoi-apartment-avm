# National geospatial enrichment

**Loại:** hợp đồng module GEO cập nhật tại chỗ. Phạm vi enrichment/coordinate hiện hành ở [CURRENT_STATUS.md](../CURRENT_STATUS.md); công việc review ở [PLAN.md](../PLAN.md). Số đo fixture/extract bên dưới chỉ mô tả artifact tương ứng.

`avm.geo` is an offline-first batch enrichment module. It accepts rows with
`latitude`, `longitude`, optional `province`/`city`, and optional
`listing_date`, then returns flat normalized features plus feature status and
nearest-source details.

## Architecture

1. `osm_extract.py` performs a one-pass streaming extraction from the local
   Vietnam PBF into only the V1 GeoJSONL layers. It retains OSM IDs, names,
   subcategories, geometry and raw tags. `loaders.py` reads local
   GeoJSON/GeoJSONL/CSV and optionally local OSM PBF/raster files. No loader
   downloads data.
2. `GeoDataCatalog` owns layer availability and missing-source metadata.
3. `GeoEnrichmentPipeline` builds one grid index per layer, then processes a
   batch without any per-listing network call. The index is suitable for
   thousands of listings and can be rebuilt after a dataset refresh.
4. `geometry.py` validates CRS-like coordinate inputs, uses Haversine for
   geodesic distance, and projects each local buffer to metric east/north
   coordinates. It never treats degree differences as meters.
5. `quality.py` writes coverage, distributions, suspicious-value checks, and a
   deterministic manual audit sample.

## Point-level geo cache

`cache.py` normalizes valid coordinates to six decimal places and creates a
stable `geo_point_id` such as `21.012345,105.812345`. The cached flow groups
listings by this key, looks up all unique points in one batch, computes only
cache misses, persists point-level feature values, and joins them back to the
listing rows. The cache never uses project name as its identity and contains no
price, unit, or other listing-specific fields. Original listing coordinates
remain in the enriched output alongside `normalized_lat`, `normalized_lon`,
and `geo_point_id`.

The portable SQLite artifact is
`data/processed/geo_cache/geo_point_cache.sqlite`. Rows are versioned by
`geo_point_id`, the OSM snapshot, and `GEO_FEATURE_SCHEMA_VERSION`. Changing
OSM data, relation/multipolygon handling, or a feature definition requires a
new snapshot or schema version; old rows remain auditable but cannot be
silently reused. The 86-fixture evaluation is written to
`data/quality/geo_cache_86_report.json`.

The default center registry contains several Vietnamese urban areas and is a
replaceable input. It is not a Hanoi CBD constant. Add secondary centers by
passing `UrbanCenter(role="secondary")` records.

## OSM mapping

All tag rules are in `src/avm/geo/config.py` under `OSM_TAG_RULES`. V1 includes
`amenity=school|university|hospital|clinic`, `shop=mall`,
`leisure=park|garden|nature_reserve`, `landuse=industrial|commercial`, major
`highway` classes, railway stations, airports, tourist tags, culture tags,
water tags, and green-land tags. A feature keeps both its high-level category
and raw tags so categories can be split later.

Urban rail is intentionally split into `urban_rail_operational` and
`urban_rail_planned`; explicit `construction`/`proposed`/planned status tags
are routed to planned. Only the former contributes to availability, station
counts, and distances. OSM-only operational status is a current-map candidate,
not historical commissioning evidence; a curated registry remains a future
input for historical features. The pipeline does not convert a planned station
to an operational one.

`poi_diversity_1km` is normalized Shannon entropy over stable categories:
`H = -sum(p_i * log(p_i))`, divided by `log(number_of_categories)`. Empty
nearby POIs return `null` when the POI source is missing and `0.0` when the
source is available but the buffer is empty. Duplicate OSM representations are
deduplicated by `osm_id` where available.

## Project metadata

`ProjectMetadata` is the GEO interface for supplied project facts. Project
ingestion is a separate stream described in [project ingestion](batdongsan_project_ingestion.md), not a network operation of this GEO module. `project_age_at_listing` is an integer day
delta from the listing date to handover date/year; it never uses the current
year.

## Missing data behavior

Population, nightlight, elevation, and flood-risk values are not fabricated.
They stay `null` with `feature_status="not_available"` until a local raster is
registered. The generated `data/external/DOWNLOAD_MANIFEST.md` records sources,
expected files, approximate sizes and purpose. No file larger than 50 MB is
downloaded automatically.

The current Vietnam extract was streamed with `osmium`; 24,890 relation
objects did not expose usable geometry through the lightweight handler. The
processed layers therefore preserve all matched point/way coverage and record
this relation-geometry limitation in
`data/external/osm/processed/extraction_metadata.json`.
