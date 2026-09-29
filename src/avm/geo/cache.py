"""Versioned, point-level cache for reusable geo features.

The cache deliberately contains no listing or project fields.  It stores only
features whose value is determined by a normalized geographic point and the
external-data/feature-definition versions used to calculate it.
"""

from __future__ import annotations

import copy
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .geometry import valid_coordinate
from .pipeline import FEATURE_FIELDS

if TYPE_CHECKING:
    from .pipeline import GeoEnrichmentPipeline


COORDINATE_DECIMALS = 6
# Bump when relation/multipolygon handling or any cacheable feature definition
# changes.  geo-v1 rows remain in SQLite for auditability but are never queried
# by a geo-v2 cache instance.
GEO_FEATURE_SCHEMA_VERSION = "geo-v4"


@dataclass(frozen=True)
class NormalizedGeoPoint:
    normalized_lat: float
    normalized_lon: float
    geo_point_id: str


def normalize_coordinate(
    latitude: Any, longitude: Any, *, decimals: int = COORDINATE_DECIMALS
) -> NormalizedGeoPoint | None:
    """Return a stable meter-scale-ish key, or ``None`` for invalid input."""

    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return None
    if not valid_coordinate(lat, lon):
        return None
    normalized_lat = round(lat, decimals)
    normalized_lon = round(lon, decimals)
    # Avoid two textual keys for the mathematically identical value -0.0.
    normalized_lat = 0.0 if normalized_lat == 0.0 else normalized_lat
    normalized_lon = 0.0 if normalized_lon == 0.0 else normalized_lon
    geo_point_id = f"{normalized_lat:.{decimals}f},{normalized_lon:.{decimals}f}"
    return NormalizedGeoPoint(normalized_lat, normalized_lon, geo_point_id)


@dataclass
class GeoPointGroup:
    geo_point_id: str
    normalized_lat: float
    normalized_lon: float
    row_indexes: list[int]
    listing_ids: list[str]
    project_names: list[str]
    original_coordinates: list[list[float]]


@dataclass
class CoordinateGrouping:
    total_listings: int
    valid_listings: int
    invalid_listing_ids: list[str]
    exact_unique_coordinate_pairs: int
    groups: dict[str, GeoPointGroup]

    @property
    def normalized_unique_coordinate_pairs(self) -> int:
        return len(self.groups)

    @property
    def duplicate_groups(self) -> list[GeoPointGroup]:
        return [group for group in self.groups.values() if len(group.row_indexes) > 1]

    @property
    def largest_group_size(self) -> int:
        return max(
            (len(group.row_indexes) for group in self.groups.values()), default=0
        )

    @property
    def reuse_rate(self) -> float:
        if not self.valid_listings:
            return 0.0
        return 1.0 - (self.normalized_unique_coordinate_pairs / self.valid_listings)


def _listing_id(row: dict[str, Any], index: int) -> str:
    value = row.get("listing_id") or row.get("source_listing_id") or row.get("id")
    return str(value) if value is not None else f"row-{index}"


def _project_name(row: dict[str, Any]) -> str | None:
    for field in (
        "project_name_normalized",
        "project_name",
        "project",
        "project_name_raw",
        "project_canonical",
        "project_name_candidate",
    ):
        value = row.get(field)
        if value not in (None, ""):
            return str(value)
    return None


def group_coordinate_rows(rows: list[dict[str, Any]]) -> CoordinateGrouping:
    groups: dict[str, GeoPointGroup] = {}
    exact_pairs: set[tuple[float, float]] = set()
    invalid_listing_ids: list[str] = []
    valid_count = 0
    for index, row in enumerate(rows):
        listing_id = _listing_id(row, index)
        point = normalize_coordinate(row.get("latitude"), row.get("longitude"))
        if point is None:
            invalid_listing_ids.append(listing_id)
            continue
        valid_count += 1
        exact_pairs.add((float(row["latitude"]), float(row["longitude"])))
        group = groups.get(point.geo_point_id)
        if group is None:
            group = GeoPointGroup(
                geo_point_id=point.geo_point_id,
                normalized_lat=point.normalized_lat,
                normalized_lon=point.normalized_lon,
                row_indexes=[],
                listing_ids=[],
                project_names=[],
                original_coordinates=[],
            )
            groups[point.geo_point_id] = group
        group.row_indexes.append(index)
        group.listing_ids.append(listing_id)
        project_name = _project_name(row)
        if project_name and project_name not in group.project_names:
            group.project_names.append(project_name)
        group.original_coordinates.append(
            [float(row["latitude"]), float(row["longitude"])]
        )
    return CoordinateGrouping(
        total_listings=len(rows),
        valid_listings=valid_count,
        invalid_listing_ids=invalid_listing_ids,
        exact_unique_coordinate_pairs=len(exact_pairs),
        groups=groups,
    )


class PersistentGeoCache:
    """Portable SQLite cache keyed by point and data/logic versions."""

    def __init__(
        self,
        path: Path | str,
        *,
        osm_snapshot: str,
        geo_schema_version: str = GEO_FEATURE_SCHEMA_VERSION,
    ) -> None:
        self.path = Path(path)
        self.osm_snapshot = str(osm_snapshot)
        self.geo_schema_version = str(geo_schema_version)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        self._connection.execute("PRAGMA busy_timeout=5000")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS geo_point_features (
                geo_point_id TEXT NOT NULL,
                normalized_lat REAL NOT NULL,
                normalized_lon REAL NOT NULL,
                osm_snapshot TEXT NOT NULL,
                geo_schema_version TEXT NOT NULL,
                generated_at TEXT NOT NULL,
                feature_values_json TEXT NOT NULL,
                feature_status_json TEXT NOT NULL,
                nearest_json TEXT NOT NULL,
                PRIMARY KEY (geo_point_id, osm_snapshot, geo_schema_version)
            )
            """
        )
        self._connection.commit()

    def get_many(self, geo_point_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not geo_point_ids:
            return {}
        result: dict[str, dict[str, Any]] = {}
        # SQLite's parameter limit varies by build; 500 is conservative.
        for start in range(0, len(geo_point_ids), 500):
            chunk = geo_point_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            query = f"""
                SELECT geo_point_id, normalized_lat, normalized_lon, generated_at,
                       feature_values_json, feature_status_json, nearest_json
                FROM geo_point_features
                WHERE osm_snapshot = ? AND geo_schema_version = ?
                  AND geo_point_id IN ({placeholders})
            """
            params = [self.osm_snapshot, self.geo_schema_version, *chunk]
            for row in self._connection.execute(query, params):
                result[row[0]] = {
                    "geo_point_id": row[0],
                    "normalized_lat": row[1],
                    "normalized_lon": row[2],
                    "osm_snapshot": self.osm_snapshot,
                    "geo_schema_version": self.geo_schema_version,
                    "generated_at": row[3],
                    "feature_values": json.loads(row[4]),
                    "feature_status": json.loads(row[5]),
                    "nearest": json.loads(row[6]),
                }
        return result

    def put_many(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        self._connection.executemany(
            """
            INSERT OR REPLACE INTO geo_point_features (
                geo_point_id, normalized_lat, normalized_lon, osm_snapshot,
                geo_schema_version, generated_at, feature_values_json,
                feature_status_json, nearest_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["geo_point_id"],
                    row["normalized_lat"],
                    row["normalized_lon"],
                    self.osm_snapshot,
                    self.geo_schema_version,
                    row["generated_at"],
                    json.dumps(
                        row["feature_values"], sort_keys=True, ensure_ascii=False
                    ),
                    json.dumps(
                        row["feature_status"], sort_keys=True, ensure_ascii=False
                    ),
                    json.dumps(row["nearest"], sort_keys=True, ensure_ascii=False),
                )
                for row in rows
            ],
        )
        self._connection.commit()

    def count(self) -> int:
        return int(
            self._connection.execute(
                """
                SELECT COUNT(*) FROM geo_point_features
                WHERE osm_snapshot = ? AND geo_schema_version = ?
                """,
                (self.osm_snapshot, self.geo_schema_version),
            ).fetchone()[0]
        )

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> PersistentGeoCache:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def cache_row_from_output(
    output: dict[str, Any], *, generated_at: str | None = None
) -> dict[str, Any]:
    if not output.get("geo_point_id"):
        raise ValueError("Cannot cache an invalid coordinate")
    return {
        "geo_point_id": output["geo_point_id"],
        "normalized_lat": output["normalized_lat"],
        "normalized_lon": output["normalized_lon"],
        "generated_at": generated_at or datetime.now(UTC).isoformat(),
        "feature_values": {field: output.get(field) for field in FEATURE_FIELDS},
        "feature_status": copy.deepcopy(output.get("feature_status", {})),
        "nearest": copy.deepcopy(output.get("nearest", {})),
    }


@dataclass
class CacheRunResult:
    rows: list[dict[str, Any]]
    stats: dict[str, Any]


class GeoCacheRunner:
    """Compute one representative row per normalized point and join it back."""

    def __init__(self, pipeline: GeoEnrichmentPipeline, cache: PersistentGeoCache):
        self.pipeline = pipeline
        self.cache = cache

    def enrich_many(self, rows: list[dict[str, Any]]) -> CacheRunResult:
        grouping = group_coordinate_rows(rows)
        point_ids = list(grouping.groups)
        cached = self.cache.get_many(point_ids)
        missing_groups = [
            group
            for group in grouping.groups.values()
            if group.geo_point_id not in cached
        ]
        computed_rows: list[dict[str, Any]] = []
        for group in missing_groups:
            representative = rows[group.row_indexes[0]]
            computed = self.pipeline.enrich_one(representative)
            computed_rows.append(cache_row_from_output(computed))
        self.cache.put_many(computed_rows)
        cached.update({row["geo_point_id"]: row for row in computed_rows})

        enriched: list[dict[str, Any]] = []
        for _index, row in enumerate(rows):
            point = normalize_coordinate(row.get("latitude"), row.get("longitude"))
            if point is None:
                enriched.append(self.pipeline.enrich_one(row))
                continue
            output = self.pipeline._listing_shell(row)
            point_row = cached[point.geo_point_id]
            output.update(point_row["feature_values"])
            output["feature_status"] = copy.deepcopy(point_row["feature_status"])
            output["nearest"] = copy.deepcopy(point_row["nearest"])
            output["osm_snapshot"] = self.cache.osm_snapshot
            output["geo_schema_version"] = self.cache.geo_schema_version
            enriched.append(output)

        stats = {
            "total_listings": grouping.total_listings,
            "valid_listings": grouping.valid_listings,
            "invalid_listings": len(grouping.invalid_listing_ids),
            "unique_geo_points": len(grouping.groups),
            "cache_hits": len(cached) - len(computed_rows),
            "cache_misses": len(missing_groups),
            "computations": len(missing_groups),
            "duplicate_coordinate_groups": len(grouping.duplicate_groups),
            "largest_duplicate_group": grouping.largest_group_size,
            "reuse_rate": grouping.reuse_rate,
        }
        return CacheRunResult(enriched, stats)


def compare_geo_features(
    baseline: list[dict[str, Any]],
    cached: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare cacheable values, allowing tiny coordinate-rounding float drift."""

    compared = 0
    mismatches = 0
    max_abs_difference = 0.0
    affected: set[str] = set()

    def compare_value(
        field: str, left: Any, right: Any, tolerance: float = 0.0
    ) -> None:
        nonlocal compared, mismatches, max_abs_difference
        compared += 1
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if isinstance(left, bool) or isinstance(right, bool):
                equal = left == right
            elif left is None or right is None:
                equal = left == right
            else:
                difference = abs(float(left) - float(right))
                max_abs_difference = max(max_abs_difference, difference)
                equal = math.isclose(
                    float(left), float(right), abs_tol=tolerance, rel_tol=1e-9
                )
        else:
            equal = left == right
        if not equal:
            mismatches += 1
            affected.add(field)

    if len(baseline) != len(cached):
        return {
            "equal": False,
            "number_of_compared_values": 0,
            "mismatches": abs(len(baseline) - len(cached)),
            "max_absolute_difference": None,
            "affected_feature_names": ["row_count"],
        }
    for left_row, right_row in zip(baseline, cached, strict=True):
        for field in FEATURE_FIELDS:
            tolerance = 0.5 if field.startswith("distance_") else 1e-6
            compare_value(field, left_row.get(field), right_row.get(field), tolerance)
        compare_value(
            "feature_status",
            left_row.get("feature_status"),
            right_row.get("feature_status"),
        )
        compare_value("nearest", left_row.get("nearest"), right_row.get("nearest"))
    return {
        "equal": mismatches == 0,
        "number_of_compared_values": compared,
        "mismatches": mismatches,
        "max_absolute_difference": max_abs_difference,
        "affected_feature_names": sorted(affected),
    }


def grouping_report(grouping: CoordinateGrouping, *, limit: int = 10) -> dict[str, Any]:
    top = sorted(
        grouping.duplicate_groups,
        key=lambda group: (-len(group.row_indexes), group.geo_point_id),
    )[:limit]
    return {
        "total_listings": grouping.total_listings,
        "valid_coordinates": grouping.valid_listings,
        "invalid_coordinates": len(grouping.invalid_listing_ids),
        "exact_unique_coordinate_pairs": grouping.exact_unique_coordinate_pairs,
        "normalized_unique_coordinate_pairs": (
            grouping.normalized_unique_coordinate_pairs
        ),
        "duplicate_coordinate_groups": len(grouping.duplicate_groups),
        "largest_duplicate_group": grouping.largest_group_size,
        "reuse_rate": grouping.reuse_rate,
        "top_duplicate_coordinate_groups": [
            {
                "geo_point_id": group.geo_point_id,
                "normalized_lat": group.normalized_lat,
                "normalized_lon": group.normalized_lon,
                "listing_count": len(group.row_indexes),
                "listing_ids": group.listing_ids,
                "project_names": group.project_names,
                "original_coordinates": group.original_coordinates,
            }
            for group in top
        ],
    }
