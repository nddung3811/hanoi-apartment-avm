"""CRS-safe, dependency-free geometry primitives.

Distances use a geodesic Haversine calculation.  Buffer and polygon operations
use a local equirectangular meter projection centered at each listing; degrees
are never used as a distance unit.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

EARTH_RADIUS_M = 6_371_008.8


def valid_coordinate(latitude: Any, longitude: Any) -> bool:
    try:
        lat, lon = float(latitude), float(longitude)
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(lat)
        and math.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def haversine_m(
    latitude: float, longitude: float, other_latitude: float, other_longitude: float
) -> float:
    lat1, lat2 = math.radians(latitude), math.radians(other_latitude)
    delta_lat = lat2 - lat1
    delta_lon = math.radians(other_longitude - longitude)
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return EARTH_RADIUS_M * 2 * math.asin(math.sqrt(min(1.0, value)))


def local_xy_m(
    origin_lat: float, origin_lon: float, latitude: float, longitude: float
) -> tuple[float, float]:
    """Return east/north meters in a local metric projection."""

    mean_lat = math.radians((origin_lat + latitude) / 2.0)
    x = math.radians(longitude - origin_lon) * EARTH_RADIUS_M * math.cos(mean_lat)
    y = math.radians(latitude - origin_lat) * EARTH_RADIUS_M
    return x, y


def feature_points(
    geometry_type: str, coordinates: Any
) -> Iterator[tuple[float, float]]:
    """Yield ``(latitude, longitude)`` from GeoJSON coordinates."""

    if coordinates is None:
        return
    if geometry_type == "Point":
        if isinstance(coordinates, (list, tuple)) and len(coordinates) >= 2:
            yield float(coordinates[1]), float(coordinates[0])
        return
    if geometry_type == "MultiPoint" or geometry_type == "LineString":
        for point in coordinates:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                yield float(point[1]), float(point[0])
        return
    if geometry_type == "MultiLineString" or geometry_type == "Polygon":
        for group in coordinates:
            for point in group:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    yield float(point[1]), float(point[0])
        return
    if geometry_type == "MultiPolygon":
        for polygon in coordinates:
            for ring in polygon:
                for point in ring:
                    if isinstance(point, (list, tuple)) and len(point) >= 2:
                        yield float(point[1]), float(point[0])


def geometry_rings(
    geometry_type: str, coordinates: Any
) -> list[list[tuple[float, float]]]:
    """Return polygon/line rings as latitude/longitude pairs."""

    if geometry_type == "Polygon":
        return [[(float(p[1]), float(p[0])) for p in ring] for ring in coordinates]
    if geometry_type == "MultiPolygon":
        return [
            [(float(p[1]), float(p[0])) for p in ring]
            for polygon in coordinates
            for ring in polygon
        ]
    if geometry_type == "LineString":
        return [[(float(p[1]), float(p[0])) for p in coordinates]]
    if geometry_type == "MultiLineString":
        return [[(float(p[1]), float(p[0])) for p in line] for line in coordinates]
    return []


def polygon_parts(
    geometry_type: str, coordinates: Any
) -> list[list[list[tuple[float, float]]]]:
    """Return polygons as ``[polygon[outer, holes...], ...]`` parts."""

    if geometry_type == "Polygon":
        return [
            [[(float(p[1]), float(p[0])) for p in ring] for ring in coordinates]
        ]
    if geometry_type == "MultiPolygon":
        return [
            [[(float(p[1]), float(p[0])) for p in ring] for ring in polygon]
            for polygon in coordinates
        ]
    return []


def geometry_bounds(feature: Any) -> tuple[float, float, float, float] | None:
    points = list(feature_points(feature.geometry_type, feature.coordinates))
    if not points and feature.latitude is not None and feature.longitude is not None:
        points = [(feature.latitude, feature.longitude)]
    if not points:
        return None
    lats, lons = zip(*points, strict=True)
    return min(lats), max(lats), min(lons), max(lons)


def point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    inside = False
    if len(polygon) < 3:
        return False
    for start, end in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        x1, y1 = start
        x2, y2 = end
        intersects = (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (
            (y2 - y1) or 1e-12
        ) + x1
        if intersects:
            inside = not inside
    return inside


def point_to_segment_m(
    point_lat: float,
    point_lon: float,
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    px, py = local_xy_m(point_lat, point_lon, point_lat, point_lon)
    ax, ay = local_xy_m(point_lat, point_lon, start[0], start[1])
    bx, by = local_xy_m(point_lat, point_lon, end[0], end[1])
    dx, dy = bx - ax, by - ay
    denominator = dx * dx + dy * dy
    factor = (
        max(0.0, min(1.0, (px - ax) * dx + (py - ay) * dy) / denominator)
        if denominator
        else 0.0
    )
    closest_x, closest_y = ax + factor * dx, ay + factor * dy
    return math.hypot(closest_x - px, closest_y - py)


def distance_to_feature_m(latitude: float, longitude: float, feature: Any) -> float:
    if feature.geometry_type == "Point" or not feature.coordinates:
        if feature.latitude is None or feature.longitude is None:
            return math.inf
        return haversine_m(latitude, longitude, feature.latitude, feature.longitude)
    rings = geometry_rings(feature.geometry_type, feature.coordinates)
    if feature.geometry_type in {"Polygon", "MultiPolygon"}:
        projected_parts = [
            [
                [local_xy_m(latitude, longitude, lat, lon) for lat, lon in ring]
                for ring in part
            ]
            for part in polygon_parts(feature.geometry_type, feature.coordinates)
        ]
        if any(
            part
            and point_in_polygon(0.0, 0.0, part[0])
            and not any(point_in_polygon(0.0, 0.0, hole) for hole in part[1:])
            for part in projected_parts
        ):
            return 0.0
    distances = [
        point_to_segment_m(latitude, longitude, a, b)
        for ring in rings
        for a, b in zip(ring, ring[1:], strict=False)
    ]
    if distances:
        return min(distances)
    if feature.latitude is not None and feature.longitude is not None:
        return haversine_m(latitude, longitude, feature.latitude, feature.longitude)
    return math.inf


def line_length_m_within_radius(
    latitude: float, longitude: float, feature: Any, radius_m: float
) -> float:
    total = 0.0
    for ring in geometry_rings(feature.geometry_type, feature.coordinates):
        for start, end in zip(ring, ring[1:], strict=False):
            length = haversine_m(start[0], start[1], end[0], end[1])
            midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
            if haversine_m(latitude, longitude, midpoint[0], midpoint[1]) <= radius_m:
                total += length
    return total


def polygon_share_within_radius(
    latitude: float,
    longitude: float,
    feature: Any,
    radius_m: float,
    step_m: float = 75.0,
) -> float:
    """Estimate one polygon's share of the complete metric buffer."""

    return polygon_union_share_within_radius(
        latitude, longitude, [feature], radius_m, step_m=step_m
    )


def polygon_union_share_within_radius(
    latitude: float,
    longitude: float,
    features: list[Any],
    radius_m: float,
    step_m: float = 75.0,
) -> float:
    """Estimate ``area(union(polygons) ∩ buffer) / area(buffer)``."""

    return float(
        polygon_union_diagnostics(
            latitude, longitude, features, radius_m, step_m=step_m
        )["share"]
    )


def polygon_union_diagnostics(
    latitude: float,
    longitude: float,
    features: list[Any],
    radius_m: float,
    step_m: float = 75.0,
) -> dict[str, Any]:
    """Return deterministic metric-grid union and contribution evidence."""

    prepared = []
    for feature in features:
        parts = polygon_parts(feature.geometry_type, feature.coordinates)
        projected_parts = [
            [
                [local_xy_m(latitude, longitude, lat, lon) for lat, lon in ring]
                for ring in part
            ]
            for part in parts
        ]
        outers = [part[0] for part in projected_parts if part]
        if not outers:
            continue
        prepared.append(
            {
                "feature": feature,
                "parts": projected_parts,
                "bounds": (
                    min(x for outer in outers for x, _ in outer),
                    max(x for outer in outers for x, _ in outer),
                    min(y for outer in outers for _, y in outer),
                    max(y for outer in outers for _, y in outer),
                ),
            }
        )

    denominator = 0
    union_numerator = 0
    individual_counts = [0 for _ in prepared]
    assigned_counts = [0 for _ in prepared]
    x = -radius_m + step_m / 2
    while x < radius_m:
        y = -radius_m + step_m / 2
        while y < radius_m:
            if x * x + y * y <= radius_m * radius_m:
                denominator += 1
                matching: list[int] = []
                for index, item in enumerate(prepared):
                    min_x, max_x, min_y, max_y = item["bounds"]
                    if not (min_x <= x <= max_x and min_y <= y <= max_y):
                        continue
                    if _point_in_parts(x, y, item["parts"]):
                        matching.append(index)
                        individual_counts[index] += 1
                if matching:
                    union_numerator += 1
                    assigned_counts[matching[0]] += 1
            y += step_m
        x += step_m

    cell_area = step_m * step_m
    buffer_area = math.pi * radius_m * radius_m
    union_area = (
        union_numerator / denominator * buffer_area if denominator else 0.0
    )
    contributions = []
    for index, item in enumerate(prepared):
        feature = item["feature"]
        contributions.append(
            {
                "feature_id": feature.feature_id,
                "osm_id": feature.tags.get("osm_id"),
                "osm_type": feature.tags.get("osm_type"),
                "category": feature.category,
                "name": feature.name,
                "geometry_type": feature.geometry_type,
                "tags": dict(feature.tags),
                "raw_geometry_area_m2": _projected_polygon_area(item["parts"]),
                "intersection_area_m2": individual_counts[index] * cell_area,
                "union_assigned_area_m2": assigned_counts[index] * cell_area,
                "overlap_sample_count": max(
                    0, individual_counts[index] - assigned_counts[index]
                ),
                "geometry_source": feature.source,
            }
        )
    return {
        "share": union_area / buffer_area if buffer_area else 0.0,
        "buffer_area_m2": buffer_area,
        "union_intersection_area_m2": union_area,
        "sample_cell_area_m2": cell_area,
        "buffer_sample_count": denominator,
        "union_sample_count": union_numerator,
        "polygon_count": len(prepared),
        "contributions": contributions,
    }


def _point_in_parts(
    x: float, y: float, parts: list[list[list[tuple[float, float]]]]
) -> bool:
    return any(
        part
        and point_in_polygon(x, y, part[0])
        and not any(point_in_polygon(x, y, hole) for hole in part[1:])
        for part in parts
    )


def _projected_polygon_area(
    parts: list[list[list[tuple[float, float]]]]
) -> float:
    area = 0.0
    for part in parts:
        if not part:
            continue
        area += abs(_ring_area(part[0]))
        area -= sum(abs(_ring_area(hole)) for hole in part[1:])
    return max(0.0, area)


def _ring_area(ring: list[tuple[float, float]]) -> float:
    return 0.5 * sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1], strict=True)
    )
