import sqlite3

import pytest

from avm.geo.cache import (
    GEO_FEATURE_SCHEMA_VERSION,
    PersistentGeoCache,
    compare_geo_features,
    group_coordinate_rows,
    normalize_coordinate,
)
from avm.geo.models import GeoDataCatalog
from avm.geo.pipeline import GeoEnrichmentPipeline


def rows() -> list[dict[str, object]]:
    return [
        {
            "listing_id": "a",
            "project_name": "Same Project",
            "latitude": 21.0123451,
            "longitude": 105.8123451,
        },
        {
            "listing_id": "b",
            "project_name": "Same Project",
            "latitude": 21.0123451,
            "longitude": 105.8123451,
        },
        {
            "listing_id": "c",
            "project_name": "Same Project",
            "latitude": 21.012346,
            "longitude": 105.812345,
        },
        {
            "listing_id": "d",
            "project_name": "Different Project",
            "latitude": 10.7769,
            "longitude": 106.7009,
        },
    ]


def test_coordinate_normalization_is_stable_and_rejects_invalid_values() -> None:
    first = normalize_coordinate(21.0123451, 105.8123451)
    second = normalize_coordinate("21.012345", "105.812345")
    assert first == second
    assert first is not None
    assert first.geo_point_id == "21.012345,105.812345"
    assert normalize_coordinate(91, 105) is None
    assert normalize_coordinate(float("nan"), 105) is None


def test_grouping_is_by_coordinate_not_project_name() -> None:
    grouped = group_coordinate_rows(rows())
    assert grouped.total_listings == 4
    assert grouped.valid_listings == 4
    assert grouped.exact_unique_coordinate_pairs == 3
    assert grouped.normalized_unique_coordinate_pairs == 3
    assert len(grouped.duplicate_groups) == 1
    assert grouped.largest_group_size == 2
    assert grouped.reuse_rate == pytest.approx(0.25)

    same_project_different_coordinates = [
        group
        for group in grouped.groups.values()
        if "c" in group.listing_ids
    ]
    assert len(same_project_different_coordinates) == 1
    assert same_project_different_coordinates[0].listing_ids == ["c"]


def test_cache_hits_partial_misses_and_join_back(tmp_path) -> None:
    pipeline = GeoEnrichmentPipeline(GeoDataCatalog(), centers=())
    fixture_rows = rows()
    baseline = pipeline.enrich_many(fixture_rows)
    cache_path = tmp_path / "geo_point_cache.sqlite"
    with PersistentGeoCache(
        cache_path,
        osm_snapshot="snapshot-1",
        geo_schema_version=GEO_FEATURE_SCHEMA_VERSION,
    ) as cache:
        first = pipeline.enrich_many_cached(fixture_rows, cache)
        second = pipeline.enrich_many_cached(fixture_rows, cache)

    assert first.stats["cache_misses"] == 3
    assert first.stats["computations"] == 3
    assert first.stats["cache_hits"] == 0
    assert second.stats["cache_hits"] == 3
    assert second.stats["cache_misses"] == 0
    assert second.stats["computations"] == 0
    assert compare_geo_features(baseline, first.rows)["equal"]
    assert first.rows[0]["geo_point_id"] == first.rows[1]["geo_point_id"]
    assert first.rows[0]["poi_density_1km"] == first.rows[1]["poi_density_1km"]

    # Only one point is preloaded; the runner must compute the other two.
    with PersistentGeoCache(
        tmp_path / "partial.sqlite",
        osm_snapshot="snapshot-1",
        geo_schema_version=GEO_FEATURE_SCHEMA_VERSION,
    ) as partial_cache:
        pipeline.enrich_many_cached(fixture_rows[:2], partial_cache)
        partial = pipeline.enrich_many_cached(fixture_rows, partial_cache)
        assert partial.stats["cache_hits"] == 1
        assert partial.stats["cache_misses"] == 2
        assert partial_cache.count() == 3


def test_cache_version_and_snapshot_invalidate_without_silent_reuse(tmp_path) -> None:
    pipeline = GeoEnrichmentPipeline(GeoDataCatalog(), centers=())
    fixture_rows = rows()[:1]
    cache_path = tmp_path / "versioned.sqlite"
    with PersistentGeoCache(
        cache_path, osm_snapshot="snapshot-1", geo_schema_version="schema-1"
    ) as cache:
        first = pipeline.enrich_many_cached(fixture_rows, cache)
    with PersistentGeoCache(
        cache_path, osm_snapshot="snapshot-1", geo_schema_version="schema-1"
    ) as cache:
        same = pipeline.enrich_many_cached(fixture_rows, cache)
    with PersistentGeoCache(
        cache_path, osm_snapshot="snapshot-1", geo_schema_version="schema-2"
    ) as cache:
        changed_schema = pipeline.enrich_many_cached(fixture_rows, cache)
    with PersistentGeoCache(
        cache_path, osm_snapshot="snapshot-2", geo_schema_version="schema-1"
    ) as cache:
        changed_snapshot = pipeline.enrich_many_cached(fixture_rows, cache)

    assert first.stats["computations"] == 1
    assert same.stats["cache_hits"] == 1
    assert changed_schema.stats["cache_misses"] == 1
    assert changed_snapshot.stats["cache_misses"] == 1

    with sqlite3.connect(cache_path) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM geo_point_features"
        ).fetchone()[0]
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(geo_point_features)")
        }
    assert count == 3
    assert "listing_id" not in columns
