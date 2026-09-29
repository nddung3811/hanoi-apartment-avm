"""Artifact writers for JSON and optional flat Parquet output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .quality import write_json


def write_enriched_json(rows: list[dict[str, Any]], path: Path | str) -> None:
    write_json({"schema_version": "geo-enriched-listings-v1", "records": rows}, path)


def write_enriched_parquet(rows: list[dict[str, Any]], path: Path | str) -> bool:
    """Write a flat Parquet artifact when DuckDB is locally available."""

    try:
        import duckdb
    except ImportError:
        return False
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    scalar_fields = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if not isinstance(value, (dict, list, tuple))
        }
    )
    columns = [(field, _duckdb_type(field, rows)) for field in scalar_fields]
    nested_fields = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if isinstance(value, (dict, list, tuple))
        }
    )
    columns += [(field, "VARCHAR") for field in nested_fields]
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE enriched ("
            + ", ".join(f'"{name}" {kind}' for name, kind in columns)
            + ")"
        )
        values = []
        for row in rows:
            values.append(
                tuple(
                    _value(row.get(name), name in nested_fields) for name, _ in columns
                )
            )
        if values:
            placeholders = ", ".join("?" for _ in columns)
            connection.executemany(
                f"INSERT INTO enriched VALUES ({placeholders})", values
            )
        connection.execute(
            "COPY enriched TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
            [str(target.resolve())],
        )
    return True


def _value(value: Any, nested: bool) -> Any:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True)
        if nested and value is not None
        else value
    )


def _duckdb_type(field: str, rows: list[dict[str, Any]]) -> str:
    values = [row.get(field) for row in rows if row.get(field) is not None]
    known_boolean = {
        "coordinate_valid",
        "urban_rail_available",
        "developer_foreign_flag",
        "mixed_use_flag",
        "pool_flag",
    }
    known_integer = {
        "schools_1km",
        "universities_3km",
        "hospitals_2km",
        "malls_3km",
        "parks_1km",
        "urban_rail_stations_2km",
        "tourist_attractions_3km",
        "hotels_3km",
        "cultural_pois_3km",
        "project_age_at_listing",
        "project_age_at_listing_days",
    }
    if not values:
        if field in known_boolean:
            return "BOOLEAN"
        if field in known_integer:
            return "BIGINT"
        if (
            field.startswith("distance_")
            or field.endswith("_density_1km")
            or field.endswith("_density_3km")
            or field.endswith("_share_1km")
            or field.endswith("_share_3km")
            or field in {"nightlight_mean_1km", "elevation_m", "flood_risk_score"}
        ):
            return "DOUBLE"
        return "VARCHAR"
    if all(isinstance(value, bool) for value in values):
        return "BOOLEAN"
    if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return "BIGINT"
    if all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in values
    ):
        return "DOUBLE"
    return "VARCHAR"
