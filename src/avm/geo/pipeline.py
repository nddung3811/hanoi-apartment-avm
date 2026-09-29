"""Batch national geospatial enrichment pipeline."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import DEFAULT_CENTER_REGISTRY, UrbanCenter
from .geometry import (
    haversine_m,
    line_length_m_within_radius,
    polygon_union_share_within_radius,
    valid_coordinate,
)
from .index import SpatialIndex
from .models import GeoDataCatalog, GeoFeature, ProjectMetadata
from .project import enrich_project_metadata

FEATURE_FIELDS = (
    "distance_primary_center_m",
    "distance_secondary_center_m",
    "population_density_1km",
    "nightlight_mean_1km",
    "poi_density_1km",
    "poi_diversity_1km",
    "road_density_1km",
    "distance_major_road_m",
    "urban_rail_available",
    "distance_operational_urban_rail_m",
    "urban_rail_stations_2km",
    "distance_railway_station_m",
    "distance_airport_m",
    "distance_school_m",
    "schools_1km",
    "distance_university_m",
    "universities_3km",
    "distance_hospital_m",
    "hospitals_2km",
    "distance_mall_m",
    "malls_3km",
    "distance_park_m",
    "parks_1km",
    "distance_lake_m",
    "distance_river_m",
    "distance_coast_m",
    "green_share_1km",
    "water_share_1km",
    "distance_industrial_zone_m",
    "industrial_land_share_3km",
    "distance_employment_cluster_m",
    "employment_poi_density_3km",
    "commercial_land_share_3km",
    "distance_tourist_attraction_m",
    "tourist_attractions_3km",
    "hotels_3km",
    "distance_cultural_poi_m",
    "cultural_pois_3km",
    "elevation_m",
    "flood_risk_score",
)

RADIUS_BY_FIELD = {
    "population_density_1km": 1_000.0,
    "nightlight_mean_1km": 1_000.0,
    "poi_density_1km": 1_000.0,
    "poi_diversity_1km": 1_000.0,
    "road_density_1km": 1_000.0,
    "urban_rail_stations_2km": 2_000.0,
    "schools_1km": 1_000.0,
    "universities_3km": 3_000.0,
    "hospitals_2km": 2_000.0,
    "malls_3km": 3_000.0,
    "parks_1km": 1_000.0,
    "green_share_1km": 1_000.0,
    "water_share_1km": 1_000.0,
    "industrial_land_share_3km": 3_000.0,
    "employment_poi_density_3km": 3_000.0,
    "commercial_land_share_3km": 3_000.0,
    "tourist_attractions_3km": 3_000.0,
    "hotels_3km": 3_000.0,
    "cultural_pois_3km": 3_000.0,
}

LAYER_BY_FIELD = {
    "distance_major_road_m": "major_road",
    "urban_rail_available": "urban_rail_operational",
    "distance_operational_urban_rail_m": "urban_rail_operational",
    "urban_rail_stations_2km": "urban_rail_operational",
    "distance_railway_station_m": "railway_station",
    "distance_airport_m": "airport",
    "distance_school_m": "school",
    "schools_1km": "school",
    "distance_university_m": "university",
    "universities_3km": "university",
    "distance_hospital_m": "hospital",
    "hospitals_2km": "hospital",
    "distance_mall_m": "mall",
    "malls_3km": "mall",
    "distance_park_m": "park",
    "parks_1km": "park",
    "distance_lake_m": "lake",
    "distance_river_m": "river",
    "distance_coast_m": "coast",
    "green_share_1km": "green_land",
    "water_share_1km": "water",
    "distance_industrial_zone_m": "industrial",
    "industrial_land_share_3km": "industrial",
    "distance_employment_cluster_m": "employment_cluster",
    "employment_poi_density_3km": "employment_poi",
    "commercial_land_share_3km": "commercial",
    "distance_tourist_attraction_m": "tourist_attraction",
    "tourist_attractions_3km": "tourist_attraction",
    "hotels_3km": "hotel",
    "distance_cultural_poi_m": "cultural_poi",
    "cultural_pois_3km": "cultural_poi",
    "elevation_m": "elevation",
    "flood_risk_score": "flood_risk",
}


class GeoEnrichmentPipeline:
    """Enrich many listings using only preloaded local layers."""

    def __init__(
        self,
        catalog: GeoDataCatalog | None = None,
        *,
        centers: Sequence[UrbanCenter] = DEFAULT_CENTER_REGISTRY,
        project_registry: Mapping[str, ProjectMetadata] | None = None,
    ) -> None:
        self.catalog = catalog or GeoDataCatalog()
        self.centers = tuple(centers)
        self.project_registry = dict(project_registry or {})
        self._indexes: dict[str, SpatialIndex] = {}
        self._build_indexes()

    def _build_indexes(self) -> None:
        for layer, features in self.catalog.layers.items():
            self._indexes[layer] = SpatialIndex(_deduplicate_features(features))
        poi_source_layers = {
            "poi",
            "school",
            "university",
            "hospital",
            "mall",
            "park",
            "tourist_attraction",
            "cultural_poi",
            "hotel",
            "employment_poi",
        }
        if any(layer in self.catalog.layers for layer in poi_source_layers):
            self._indexes["poi"] = SpatialIndex(self._poi_features())

    def _poi_features(self) -> list[GeoFeature]:
        if self.catalog.layers.get("poi"):
            return _deduplicate_features(self.catalog.layers["poi"])
        candidates = []
        for layer in (
            "school",
            "university",
            "hospital",
            "mall",
            "park",
            "tourist_attraction",
            "cultural_poi",
            "hotel",
            "employment_poi",
        ):
            candidates.extend(self.catalog.layers.get(layer, ()))
        return _deduplicate_features(candidates)

    def enrich_many(self, rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Enrich a batch without any per-listing network call."""

        return [self.enrich_one(row) for row in rows]

    def enrich_one(self, row: Mapping[str, Any]) -> dict[str, Any]:
        output = self._listing_shell(row)
        if not output["coordinate_valid"]:
            self._mark_invalid(output)
            return output

        self._compute_geo_features(
            output, float(output["latitude"]), float(output["longitude"])
        )
        return output

    def enrich_many_cached(
        self,
        rows: Iterable[Mapping[str, Any]],
        cache: Any,
    ) -> Any:
        """Run the point-cache flow; ``cache`` is a PersistentGeoCache instance."""

        from .cache import GeoCacheRunner

        return GeoCacheRunner(self, cache).enrich_many([dict(row) for row in rows])

    def _listing_shell(self, row: Mapping[str, Any]) -> dict[str, Any]:
        latitude, longitude = _coordinates(row)
        output: dict[str, Any] = {
            "listing_id": _listing_id(row),
            "latitude": latitude,
            "longitude": longitude,
            "province": row.get("province"),
            "city": row.get("city"),
            "district": row.get("district"),
            "listing_date": row.get("listing_date") or row.get("posting_date"),
            "coordinate_valid": valid_coordinate(latitude, longitude),
            "feature_status": {},
            "nearest": {},
        }
        from .cache import normalize_coordinate

        point = normalize_coordinate(latitude, longitude)
        output["geo_point_id"] = point.geo_point_id if point else None
        output["normalized_lat"] = point.normalized_lat if point else None
        output["normalized_lon"] = point.normalized_lon if point else None
        project_key = row.get("project_id") or row.get("project_id_raw")
        if project_key is None:
            project_key = output["listing_id"]
        output.update(
            enrich_project_metadata(row, self.project_registry.get(str(project_key)))
        )
        # Project metadata has optional centroid fields named latitude/longitude;
        # listing output must retain the listing's original coordinates.
        output["latitude"] = latitude
        output["longitude"] = longitude
        output.update({field: None for field in FEATURE_FIELDS})
        return output

    def _mark_invalid(self, output: dict[str, Any]) -> None:
        if not output["coordinate_valid"]:
            for field in FEATURE_FIELDS:
                output["feature_status"][field] = "invalid_coordinate"

    def _compute_geo_features(
        self, output: dict[str, Any], lat: float, lon: float
    ) -> None:

        primary, secondary = self._center_distances(lat, lon)
        output["distance_primary_center_m"] = primary
        output["distance_secondary_center_m"] = secondary
        output["feature_status"]["distance_primary_center_m"] = (
            "available" if primary is not None else "not_available"
        )
        output["feature_status"]["distance_secondary_center_m"] = (
            "available" if secondary is not None else "not_available"
        )

        self._raster_value(
            output, "population_density_1km", "population", lat, lon, 1_000.0
        )
        self._raster_value(
            output, "nightlight_mean_1km", "nightlight", lat, lon, 1_000.0
        )
        self._raster_value(output, "elevation_m", "elevation", lat, lon, 0.0)
        self._raster_value(output, "flood_risk_score", "flood_risk", lat, lon, 0.0)

        self._distance(output, "distance_major_road_m", lat, lon)
        self._distance(output, "distance_railway_station_m", lat, lon)
        self._distance(output, "distance_airport_m", lat, lon)
        self._distance(output, "distance_school_m", lat, lon)
        self._distance(output, "distance_university_m", lat, lon)
        self._distance(output, "distance_hospital_m", lat, lon)
        self._distance(output, "distance_mall_m", lat, lon)
        self._distance(output, "distance_park_m", lat, lon)
        self._distance(output, "distance_lake_m", lat, lon)
        self._distance(output, "distance_river_m", lat, lon)
        self._distance(output, "distance_coast_m", lat, lon)
        self._distance(output, "distance_industrial_zone_m", lat, lon)
        self._distance(output, "distance_employment_cluster_m", lat, lon)
        self._distance(output, "distance_tourist_attraction_m", lat, lon)
        self._distance(output, "distance_cultural_poi_m", lat, lon)
        self._distance(output, "distance_operational_urban_rail_m", lat, lon)

        self._count(output, "schools_1km", lat, lon, 1_000.0)
        self._count(output, "universities_3km", lat, lon, 3_000.0)
        self._count(output, "hospitals_2km", lat, lon, 2_000.0)
        self._count(output, "malls_3km", lat, lon, 3_000.0)
        self._count(output, "parks_1km", lat, lon, 1_000.0)
        self._count(output, "urban_rail_stations_2km", lat, lon, 2_000.0)
        self._count(output, "tourist_attractions_3km", lat, lon, 3_000.0)
        self._count(output, "hotels_3km", lat, lon, 3_000.0)
        self._count(output, "cultural_pois_3km", lat, lon, 3_000.0)

        self._poi_metrics(output, lat, lon)
        self._line_density(output, "road_density_1km", "major_road", lat, lon, 1_000.0)
        self._land_share(output, "green_share_1km", "green_land", lat, lon, 1_000.0)
        self._land_share(output, "water_share_1km", "water", lat, lon, 1_000.0)
        self._land_share(
            output, "industrial_land_share_3km", "industrial", lat, lon, 3_000.0
        )
        self._land_share(
            output, "commercial_land_share_3km", "commercial", lat, lon, 3_000.0
        )
        self._density(
            output, "employment_poi_density_3km", "employment_poi", lat, lon, 3_000.0
        )
        rail_features = self.catalog.layers.get("urban_rail_operational")
        if rail_features is not None:
            output["urban_rail_available"] = bool(
                [f for f in rail_features if f.operational is not False]
            )
            output["feature_status"]["urban_rail_available"] = "available"
        else:
            output["feature_status"]["urban_rail_available"] = "not_available"

    def _center_distances(
        self, latitude: float, longitude: float
    ) -> tuple[float | None, float | None]:
        primary = sorted(
            haversine_m(latitude, longitude, c.latitude, c.longitude)
            for c in self.centers
            if c.role == "primary"
        )
        secondary = sorted(
            haversine_m(latitude, longitude, c.latitude, c.longitude)
            for c in self.centers
            if c.role == "secondary"
        )
        return (primary[0] if primary else None, secondary[0] if secondary else None)

    def _raster_value(
        self,
        output: dict[str, Any],
        field: str,
        raster_name: str,
        lat: float,
        lon: float,
        radius: float,
    ) -> None:
        raster = self.catalog.rasters.get(raster_name)
        output[field] = raster.mean_within(lat, lon, radius) if raster else None
        output["feature_status"][field] = (
            "available" if raster and raster.available else "not_available"
        )

    def _index_for_field(self, field: str) -> SpatialIndex | None:
        return self._indexes.get(LAYER_BY_FIELD[field])

    def _distance(
        self, output: dict[str, Any], field: str, lat: float, lon: float
    ) -> None:
        index = self._index_for_field(field)
        feature, distance = index.nearest(lat, lon) if index else (None, None)
        output[field] = distance
        output["feature_status"][field] = "available" if index else "not_available"
        output["nearest"][field] = _feature_detail(feature, distance)

    def _count(
        self, output: dict[str, Any], field: str, lat: float, lon: float, radius: float
    ) -> None:
        index = self._index_for_field(field)
        output[field] = index.deduplicated_count(lat, lon, radius) if index else None
        output["feature_status"][field] = "available" if index else "not_available"

    def _density(
        self,
        output: dict[str, Any],
        field: str,
        layer: str,
        lat: float,
        lon: float,
        radius: float,
    ) -> None:
        index = self._indexes.get(layer)
        output[field] = (
            _count_density(index.within(lat, lon, radius), radius) if index else None
        )
        output["feature_status"][field] = "available" if index else "not_available"

    def _line_density(
        self,
        output: dict[str, Any],
        field: str,
        layer: str,
        lat: float,
        lon: float,
        radius: float,
    ) -> None:
        index = self._indexes.get(layer)
        if not index:
            output[field] = None
            output["feature_status"][field] = "not_available"
            return
        length_m = sum(
            line_length_m_within_radius(lat, lon, feature, radius)
            for feature in index.within(lat, lon, radius)
        )
        output[field] = length_m / (math.pi * (radius / 1_000.0) ** 2)
        output["feature_status"][field] = "available"

    def _land_share(
        self,
        output: dict[str, Any],
        field: str,
        layer: str,
        lat: float,
        lon: float,
        radius: float,
    ) -> None:
        index = self._indexes.get(layer)
        if not index:
            output[field] = None
            output["feature_status"][field] = "not_available"
            return
        features = index.within(lat, lon, radius)
        output[field] = polygon_union_share_within_radius(
            lat, lon, features, radius
        )
        output["feature_status"][field] = "available"

    def _poi_metrics(self, output: dict[str, Any], lat: float, lon: float) -> None:
        index = self._indexes.get("poi")
        if not index:
            output["feature_status"]["poi_density_1km"] = "not_available"
            output["feature_status"]["poi_diversity_1km"] = "not_available"
            return
        nearby = index.within(lat, lon, 1_000.0)
        output["poi_density_1km"] = _count_density(nearby, 1_000.0)
        counts = Counter(_poi_category(feature) for feature in nearby)
        if not counts:
            output["poi_diversity_1km"] = 0.0
        else:
            total = sum(counts.values())
            entropy = -sum(
                (count / total) * math.log(count / total) for count in counts.values()
            )
            output["poi_diversity_1km"] = (
                entropy / math.log(len(counts)) if len(counts) > 1 else 0.0
            )
        output["feature_status"]["poi_density_1km"] = "available"
        output["feature_status"]["poi_diversity_1km"] = "available"


def _coordinates(row: Mapping[str, Any]) -> tuple[float | None, float | None]:
    try:
        return float(row.get("latitude")), float(row.get("longitude"))
    except (TypeError, ValueError):
        return None, None


def _listing_id(row: Mapping[str, Any]) -> str | None:
    value = row.get("listing_id") or row.get("source_listing_id") or row.get("id")
    return str(value) if value is not None else None


def _deduplicate_features(features: Iterable[GeoFeature]) -> list[GeoFeature]:
    result: dict[str, GeoFeature] = {}
    for feature in features:
        stable_id = str(feature.tags.get("osm_id") or feature.feature_id)
        result.setdefault(stable_id, feature)
    return list(result.values())


def _count_density(features: Iterable[GeoFeature], radius_m: float) -> float:
    return len(list(features)) / (math.pi * (radius_m / 1_000.0) ** 2)


def _poi_category(feature: GeoFeature) -> str:
    tags = feature.tags
    if tags.get("amenity") in {"school", "university"}:
        return "education"
    if tags.get("amenity") in {"hospital", "clinic"}:
        return "healthcare"
    if tags.get("shop") == "mall":
        return "retail"
    if tags.get("leisure") in {"park", "garden", "nature_reserve"}:
        return "green"
    if tags.get("tourism") in {"museum", "gallery"} or tags.get("historic") in {
        "monument",
        "memorial",
        "heritage",
    }:
        return "culture"
    if tags.get("tourism") in {"attraction", "viewpoint", "theme_park", "zoo"}:
        return "tourism"
    return feature.category or "other"


def _feature_detail(
    feature: GeoFeature | None, distance: float | None
) -> dict[str, Any] | None:
    if feature is None:
        return None
    return {
        "feature_id": feature.feature_id,
        "name": feature.name,
        "type": feature.category,
        "distance_m": distance,
        "source": feature.source,
        "tags": dict(feature.tags),
    }


def load_listing_rows(path: Path | str) -> list[dict[str, Any]]:
    """Load an existing local JSON fixture; this function does not crawl."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError(f"Expected JSON list or records list: {path}")
    return [dict(record) for record in records]
