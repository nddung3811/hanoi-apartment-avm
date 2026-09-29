"""Local vector/raster loaders for the enrichment catalog.

No loader performs network I/O.  Optional OSM PBF and raster readers are
explicitly dependency-gated so a missing package becomes a recorded source
gap instead of fabricated values.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .config import OSM_TAG_RULES
from .models import GeoFeature, RasterLayer


class DataUnavailableError(RuntimeError):
    """Raised when a requested local format needs an unavailable optional reader."""


def classify_osm_tags(tags: dict[str, Any]) -> set[str]:
    """Return all stable high-level categories matching the raw OSM tags."""

    categories: set[str] = set()
    for rules in OSM_TAG_RULES.values():
        for rule in rules:
            value = str(tags.get(rule.key, ""))
            if value in rule.values or ("*" in rule.values and value):
                categories.add(rule.category)
    return categories


def operational_status(tags: dict[str, Any]) -> bool | None:
    values = " ".join(
        str(tags.get(key, "")).lower()
        for key in ("railway", "construction", "proposed", "status")
    )
    if any(
        token in values
        for token in ("construction", "proposed", "planned", "abandoned")
    ):
        return False
    if tags.get("railway") in {"station", "halt", "subway_entrance"}:
        return True
    return None


def load_geojson(
    path: Path | str, *, layer: str | None = None, category: str | None = None
) -> list[GeoFeature]:
    """Load GeoJSON FeatureCollection or a single Feature without reprojecting it."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    raw_features = (
        payload.get("features", [])
        if payload.get("type") == "FeatureCollection"
        else [payload]
    )
    result: list[GeoFeature] = []
    for position, item in enumerate(raw_features):
        geometry = item.get("geometry") or {}
        properties = dict(item.get("properties") or {})
        geometry_type = geometry.get("type", "Point")
        coordinates = geometry.get("coordinates")
        tags = dict(properties.get("tags") or properties)
        categories = {category} if category else classify_osm_tags(tags)
        if not categories:
            categories = {str(properties.get("category", "raw"))}
        feature_id = str(
            item.get("id") or properties.get("osm_id") or f"{source.stem}:{position}"
        )
        for matched_category in sorted(categories):
            point = _representative_point(geometry_type, coordinates)
            result.append(
                GeoFeature(
                    feature_id=f"{feature_id}:{matched_category}",
                    layer=layer or matched_category,
                    category=matched_category,
                    name=_name(properties),
                    latitude=point[0] if point else None,
                    longitude=point[1] if point else None,
                    geometry_type=geometry_type,
                    coordinates=coordinates,
                    tags=tags,
                    operational=operational_status(tags),
                    source=str(source),
                )
            )
    return result


def load_geojsonl(
    path: Path | str,
    *,
    layer: str | None = None,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[GeoFeature]:
    """Load newline-delimited GeoJSON features produced by the OSM extractor."""

    source = Path(path)
    result: list[GeoFeature] = []
    with source.open(encoding="utf-8") as handle:
        for position, line in enumerate(handle):
            if not line.strip():
                continue
            item = json.loads(line)
            geometry = item.get("geometry") or {}
            if bbox is not None and not _geometry_intersects_bbox(geometry, bbox):
                continue
            properties = dict(item.get("properties") or {})
            tags = dict(properties.get("tags") or {})
            matched_category = str(properties.get("category") or layer or source.stem)
            point = _representative_point(
                geometry.get("type", "Point"), geometry.get("coordinates")
            )
            result.append(
                GeoFeature(
                    feature_id=str(item.get("id") or f"{source.stem}:{position}"),
                    layer=layer or str(properties.get("layer") or matched_category),
                    category=matched_category,
                    name=_name(properties),
                    latitude=point[0] if point else None,
                    longitude=point[1] if point else None,
                    geometry_type=geometry.get("type", "Point"),
                    coordinates=geometry.get("coordinates"),
                    tags=tags,
                    operational=properties.get("operational"),
                    source=str(source),
                )
            )
    return result


def _geometry_intersects_bbox(
    geometry: dict[str, Any], bbox: tuple[float, float, float, float]
) -> bool:
    """Check GeoJSON geometry against ``(min_lat, max_lat, min_lon, max_lon)``."""

    min_lat, max_lat, min_lon, max_lon = bbox
    points = list(_iter_geojson_points(geometry.get("coordinates")))
    if not points:
        return False
    lons, lats = zip(*points, strict=True)
    return not (
        max(lats) < min_lat
        or min(lats) > max_lat
        or max(lons) < min_lon
        or min(lons) > max_lon
    )


def load_point_csv(path: Path | str, *, layer: str, category: str) -> list[GeoFeature]:
    """Load a simple local point layer with latitude/longitude columns."""

    source = Path(path)
    result = []
    with source.open(newline="", encoding="utf-8-sig") as handle:
        for position, row in enumerate(csv.DictReader(handle)):
            try:
                lat, lon = float(row["latitude"]), float(row["longitude"])
            except (KeyError, TypeError, ValueError):
                continue
            result.append(
                GeoFeature(
                    feature_id=str(
                        row.get("id")
                        or row.get("feature_id")
                        or f"{source.stem}:{position}"
                    ),
                    layer=layer,
                    category=category,
                    name=row.get("name") or None,
                    latitude=lat,
                    longitude=lon,
                    tags=dict(row),
                    operational=_csv_bool(row.get("operational")),
                    source=str(source),
                )
            )
    return result


def load_osm_pbf(
    path: Path | str, *, layers: Iterable[str] | None = None
) -> list[GeoFeature]:
    """Load an OSM PBF when ``pyrosm`` is installed; never downloads a PBF."""

    source = Path(path)
    if not source.exists():
        raise DataUnavailableError(f"OSM PBF is missing locally: {source}")
    try:
        from pyrosm import OSM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DataUnavailableError(
            "Loading OSM PBF requires optional package 'pyrosm'"
        ) from exc
    # pyrosm returns GeoDataFrames.  Conversion is kept optional and local.
    osm = OSM(str(source))
    selected = set(layers or OSM_TAG_RULES)
    result: list[GeoFeature] = []
    for requested in sorted(selected):
        frame = _pyrosm_layer(osm, requested)
        if frame is None:
            continue
        for position, row in enumerate(frame.to_dict("records")):
            tags = {key: value for key, value in row.items() if value is not None}
            point = _representative_point_from_pyrosm_row(row)
            result.append(
                GeoFeature(
                    feature_id=str(
                        row.get("id") or row.get("osm_id") or f"{requested}:{position}"
                    ),
                    layer=requested,
                    category=requested,
                    name=_name(tags),
                    latitude=point[0] if point else None,
                    longitude=point[1] if point else None,
                    tags=tags,
                    operational=operational_status(tags),
                    source=str(source),
                )
            )
    return result


def load_optional_raster(path: Path | str, *, name: str) -> RasterLayer:
    """Register a local raster, using rasterio only if already installed."""

    source = Path(path)
    if not source.exists():
        return RasterLayer(
            name=name, path=source, available=False, reason="file_missing"
        )
    try:
        import rasterio  # type: ignore[import-not-found]
    except ImportError:
        return RasterLayer(
            name=name, path=source, available=False, reason="rasterio_not_installed"
        )
    return RasterLayer(
        name=name,
        path=source,
        available=True,
        _dataset=_RasterioAdapter(rasterio.open(source)),
    )


def discover_local_geo_files(data_root: Path | str) -> dict[str, list[Path]]:
    """Inspect local files only; this is intentionally not a downloader."""

    root = Path(data_root)
    suffixes = {".pbf", ".osm", ".gpkg", ".geojson", ".tif", ".tiff", ".shp", ".csv"}
    found = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    ]
    return {
        suffix: sorted(path for path in found if path.suffix.lower() == suffix)
        for suffix in sorted(suffixes)
    }


def _representative_point(
    geometry_type: str, coordinates: Any
) -> tuple[float, float] | None:
    if (
        geometry_type == "Point"
        and isinstance(coordinates, (list, tuple))
        and len(coordinates) >= 2
    ):
        return float(coordinates[1]), float(coordinates[0])
    points = list(_iter_geojson_points(coordinates))
    if not points:
        return None
    lon = sum(point[0] for point in points) / len(points)
    lat = sum(point[1] for point in points) / len(points)
    return lat, lon


def _iter_geojson_points(value: Any):
    if (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and all(isinstance(item, (int, float)) for item in value[:2])
    ):
        yield float(value[0]), float(value[1])
        return
    if isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_geojson_points(child)


def _name(properties: dict[str, Any]) -> str | None:
    return next(
        (
            str(properties[key])
            for key in ("name", "official_name", "name:vi")
            if properties.get(key)
        ),
        None,
    )


def _csv_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    return str(value).lower() in {"1", "true", "yes", "operational"}


def _pyrosm_layer(osm: Any, requested: str) -> Any:
    methods = {
        "poi": "get_pois",
        "major_road": "get_network",
        "railway_station": "get_data_by_custom_criteria",
    }
    method = methods.get(requested)
    if method is None or not hasattr(osm, method):
        return None
    try:
        return getattr(osm, method)()
    except TypeError:
        return None


def _representative_point_from_pyrosm_row(
    row: dict[str, Any],
) -> tuple[float, float] | None:
    geometry = row.get("geometry")
    if geometry is not None and hasattr(geometry, "centroid"):
        centroid = geometry.centroid
        return float(centroid.y), float(centroid.x)
    try:
        return float(row["lat"]), float(row["lon"])
    except (KeyError, TypeError, ValueError):
        return None


class _RasterioAdapter:
    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def mean_within(
        self, latitude: float, longitude: float, radius_m: float
    ) -> float | None:
        # The optional adapter samples the raster window bounding the metric
        # circle; exact area weighting belongs in a future raster-specific
        # implementation and is not silently approximated here.
        import numpy as np  # type: ignore[import-not-found]

        row, col = self.dataset.index(longitude, latitude)
        x_res, y_res = abs(self.dataset.transform.a), abs(self.dataset.transform.e)
        radius_x = max(1, int(radius_m / max(x_res, 1e-9)))
        radius_y = max(1, int(radius_m / max(y_res, 1e-9)))
        window = (
            (max(0, row - radius_y), row + radius_y + 1),
            (max(0, col - radius_x), col + radius_x + 1),
        )
        data = self.dataset.read(1, window=window, masked=True)
        values = np.asarray(data.compressed(), dtype=float)
        return float(values.mean()) if values.size else None
