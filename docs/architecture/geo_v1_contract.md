# GEO V1 contract

This document freezes the GEO v4 candidate contract used for the 86-listing
pilot.  It describes the output semantics; it does not authorize new feature
definitions or a live crawler integration.

## Version and provenance

- Candidate schema: `geo-v4`
- OSM snapshot: `vietnam-260916`
- OSM source: local Vietnam `.osm.pbf` extract and processed GeoJSONL layers
- Cache: `data/processed/geo_cache/geo_point_cache.sqlite`
- Cache key: `(geo_point_id, osm_snapshot, geo_schema_version)`
- Coordinate key: latitude/longitude rounded to 6 decimal places
- Distances and buffers use meter-based local equirectangular calculations
  around each listing point; global point distances use Haversine geometry.
- Missing external sources return `null` with `feature_status=not_available`.
- Invalid listing coordinates return `null` with
  `feature_status=invalid_coordinate`.

## Feature contract

| Feature(s) | Unit / value | Source layer | Radius / semantics |
|---|---|---|---|
| `distance_primary_center_m`, `distance_secondary_center_m` | metres | center registry | nearest registered urban center; center availability is explicit |
| `population_density_1km` | population/km² | population raster | 1 km raster mean; currently unavailable |
| `nightlight_mean_1km` | raster units | nightlight raster | 1 km mean; currently unavailable |
| `poi_density_1km` | POI/km² | `poi` | unique high-level POIs within 1 km |
| `poi_diversity_1km` | 0–1 | `poi` | normalized Shannon entropy over stable POI categories |
| `road_density_1km` | km road/km² | `major_road` | total clipped road length within 1 km divided by buffer area |
| `distance_major_road_m` | metres | `major_road` | nearest explicit major-road class |
| `urban_rail_available` | boolean/null | operational rail layer | operational only; planned rail is separate |
| `distance_operational_urban_rail_m` | metres | `urban_rail_operational` | nearest operational station/entrance |
| `urban_rail_stations_2km` | count | `urban_rail_operational` | unique operational objects within 2 km |
| `distance_railway_station_m` | metres | `railway_station` | nearest railway station |
| `distance_airport_m` | metres | `airport` | nearest airport geometry |
| `distance_school_m`, `schools_1km` | metres / count | `school` | nearest / unique schools within 1 km |
| `distance_university_m`, `universities_3km` | metres / count | `university` | nearest / unique universities within 3 km |
| `distance_hospital_m`, `hospitals_2km` | metres / count | `hospital` | nearest / unique hospitals within 2 km |
| `distance_mall_m`, `malls_3km` | metres / count | `mall` | nearest / unique malls within 3 km |
| `distance_park_m`, `parks_1km` | metres / count | `park` | nearest / unique parks within 1 km |
| `distance_lake_m` | metres | `lake` | nearest lake/reservoir geometry |
| `distance_river_m` | metres | `river` | nearest river/waterway geometry |
| `distance_coast_m` | metres | `coast` | nearest coastline geometry |
| `green_share_1km` | 0–1 | `green_land` | union area share within 1 km metric buffer |
| `water_share_1km` | 0–1 | `water` | union area share within 1 km metric buffer |
| `distance_industrial_zone_m` | metres | `industrial` | nearest industrial geometry |
| `industrial_land_share_3km` | 0–1 | `industrial` | union area share within 3 km metric buffer |
| `distance_employment_cluster_m` | metres | curated employment layer | currently unavailable; no subjective employer proxy |
| `employment_poi_density_3km` | POI/km² | `employment_poi` | unique employment POIs within 3 km |
| `commercial_land_share_3km` | 0–1 | `commercial` | union area share within 3 km metric buffer |
| `distance_tourist_attraction_m`, `tourist_attractions_3km` | metres / count | `tourist_attraction` | nearest / unique attractions within 3 km |
| `hotels_3km` | count | `hotel` | unique hotels within 3 km |
| `distance_cultural_poi_m`, `cultural_pois_3km` | metres / count | `cultural_poi` | nearest / unique culture/history POIs within 3 km |
| `elevation_m` | metres | elevation raster | currently unavailable; never fabricated |
| `flood_risk_score` | source-defined score | flood raster | currently unavailable; never fabricated |

## Polygon and duplicate rules

For every land-share feature:

```text
land_share = area(union(relevant polygons) ∩ metric_buffer)
             / area(metric_buffer)
```

Individual polygon areas are not summed.  Polygon holes and MultiPolygon
parts are retained.  OSM object identity is preserved through `feature_id`,
`osm_id` where supplied, `osm_type`, source layer, source path, name and raw
tags.  Count/diversity metrics deduplicate stable OSM object identifiers.

## Manual review status

Generated review cases remain `QUESTIONABLE` until a human checks them in a
map viewer.  The export contains the selected object, alternatives, geometry
validity/provenance, buffer evidence, and the review template.  No automated
status is converted to `PASS`.

## Known limitations

- Fourteen relevant relations remain unresolved: 11 `NEEDS_SUPPORT`, 2
  `MALFORMED`, and 1 `LOW_IMPACT`.
- Seventy-six invalid area geometries were excluded from computation; detailed
  historical per-object invalidity reasons were not retained in the earlier
  extraction artifact.
- Population, nightlight, elevation, flood risk, secondary-center coverage,
  and curated employment-cluster data are unavailable for this pilot.
- The contract is frozen for audit; nationwide enrichment requires human
  review sign-off first.
