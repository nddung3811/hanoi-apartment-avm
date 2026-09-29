"""Offline grid spatial index for batch nearest/count queries."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable

from .geometry import distance_to_feature_m, geometry_bounds
from .models import GeoFeature


class SpatialIndex:
    """A coarse geographic grid followed by exact metric distance checks."""

    def __init__(
        self, features: Iterable[GeoFeature], cell_size_deg: float = 0.05
    ) -> None:
        self.features = tuple(features)
        self.cell_size_deg = cell_size_deg
        self._cells: dict[tuple[int, int], list[GeoFeature]] = defaultdict(list)
        for feature in self.features:
            bounds = geometry_bounds(feature)
            if bounds is None:
                continue
            min_lat, max_lat, min_lon, max_lon = bounds
            for lat_cell in range(self._cell(min_lat), self._cell(max_lat) + 1):
                for lon_cell in range(self._cell(min_lon), self._cell(max_lon) + 1):
                    self._cells[(lat_cell, lon_cell)].append(feature)

    def _cell(self, value: float) -> int:
        return math.floor(value / self.cell_size_deg)

    def _candidates(
        self, latitude: float, longitude: float, radius_m: float | None
    ) -> list[GeoFeature]:
        radius = radius_m if radius_m is not None else 5_000.0
        lat_delta = radius / 111_320.0
        lon_delta = radius / (111_320.0 * max(0.05, math.cos(math.radians(latitude))))
        min_lat, max_lat = latitude - lat_delta, latitude + lat_delta
        min_lon, max_lon = longitude - lon_delta, longitude + lon_delta
        candidates: dict[str, GeoFeature] = {}
        for lat_cell in range(self._cell(min_lat), self._cell(max_lat) + 1):
            for lon_cell in range(self._cell(min_lon), self._cell(max_lon) + 1):
                for feature in self._cells.get((lat_cell, lon_cell), ()):
                    candidates[feature.feature_id] = feature
        return list(candidates.values())

    def within(
        self, latitude: float, longitude: float, radius_m: float
    ) -> list[GeoFeature]:
        return [
            feature
            for feature in self._candidates(latitude, longitude, radius_m)
            if distance_to_feature_m(latitude, longitude, feature) <= radius_m
        ]

    def nearest(
        self, latitude: float, longitude: float
    ) -> tuple[GeoFeature | None, float | None]:
        if not self.features:
            return None, None
        radius = self.cell_size_deg * 111_320.0
        candidates = self._candidates(latitude, longitude, radius)
        while not candidates and radius < 20_000_000:
            radius *= 2
            candidates = self._candidates(latitude, longitude, radius)
        if not candidates:
            candidates = list(self.features)
        best = min(
            candidates, key=lambda f: distance_to_feature_m(latitude, longitude, f)
        )
        return best, distance_to_feature_m(latitude, longitude, best)

    def distance_to_nearest_point(
        self, latitude: float, longitude: float
    ) -> float | None:
        feature, distance = self.nearest(latitude, longitude)
        del feature
        return distance

    def deduplicated_count(
        self, latitude: float, longitude: float, radius_m: float
    ) -> int:
        return len(self.within(latitude, longitude, radius_m))
