from avm.geo.models import GeoDataCatalog, GeoFeature
from scripts.build_geo_manual_review import (
    _case_geojson,
    _nearest_check,
    _preserve_review,
    _primary_evidence,
)


def _feature(
    feature_id: str,
    layer: str,
    geometry_type: str,
    coordinates: object,
    latitude: float = 21.0,
    longitude: float = 105.0,
) -> GeoFeature:
    return GeoFeature(
        feature_id=feature_id,
        layer=layer,
        category=layer,
        name=feature_id,
        latitude=latitude,
        longitude=longitude,
        geometry_type=geometry_type,
        coordinates=coordinates,
        tags={"name": feature_id},
    )


def test_river_line_and_multiline_selected_geometries_are_exported() -> None:
    catalog = GeoDataCatalog()
    catalog.add_features(
        "river",
        [
            _feature(
                "way/river-line",
                "river",
                "LineString",
                [[105.0, 20.99], [105.0, 21.01]],
            ),
            _feature(
                "relation/river-multiline",
                "river",
                "MultiLineString",
                [[[105.01, 20.99], [105.01, 21.01]]],
            ),
        ],
    )
    row = {"latitude": 21.0, "longitude": 105.0, "distance_river_m": 0.0}
    check = _nearest_check(row, "distance_river_m", catalog, None)
    output = _case_geojson(
        "case-river",
        {"latitude": 21.0, "longitude": 105.0, "feature": "distance_river_m"},
        {"kind": "nearest_distance"},
        {"distance_river_m": check},
        catalog,
    )
    river_geometries = [
        item for item in output if item["properties"].get("role") == "nearest_candidate"
    ]
    assert {item["geometry"]["type"] for item in river_geometries} == {
        "LineString",
        "MultiLineString",
    }
    selected = [item for item in river_geometries if item["properties"]["selected"]]
    assert len(selected) == 1
    assert selected[0]["properties"]["layer"] == "river"
    assert selected[0]["properties"]["osm_type"] in {"way", "relation"}


def test_buffer_count_exports_all_eight_contributors() -> None:
    catalog = GeoDataCatalog()
    features = [
        _feature(
            f"way/park-{index}",
            "park",
            "Polygon",
            [[[104.999, 20.999], [105.001, 20.999], [105.001, 21.001],
              [104.999, 21.001], [104.999, 20.999]]],
            latitude=21.0,
            longitude=105.0 + index * 0.0001,
        )
        for index in range(8)
    ]
    catalog.add_features("park", features)
    row = {"latitude": 21.0, "longitude": 105.0, "parks_1km": 8}
    primary = _primary_evidence(
        {"feature": "parks_1km", "evidence": {}}, row, catalog
    )
    output = _case_geojson(
        "case-parks",
        {"latitude": 21.0, "longitude": 105.0, "feature": "parks_1km"},
        primary,
        {},
        catalog,
    )
    contributors = [
        item
        for item in output
        if item["properties"].get("role") == "buffer_count_contributor"
    ]
    assert primary["computed_count"] == 8
    assert primary["contributor_count"] == 8
    assert len(primary["objects"]) == 8
    assert len(contributors) == 8
    assert all(item["properties"]["counted"] for item in contributors)


def test_polygon_nearest_geometry_remains_exported() -> None:
    catalog = GeoDataCatalog()
    catalog.add_features(
        "lake",
        [
            _feature(
                "relation/lake-1",
                "lake",
                "MultiPolygon",
                [[[[104.999, 20.999], [105.001, 20.999], [105.001, 21.001],
                   [104.999, 21.001], [104.999, 20.999]]]],
            )
        ],
    )
    row = {"latitude": 21.0, "longitude": 105.0, "distance_lake_m": 0.0}
    check = _nearest_check(row, "distance_lake_m", catalog, None)
    output = _case_geojson(
        "case-lake",
        {"latitude": 21.0, "longitude": 105.0, "feature": "distance_lake_m"},
        {"kind": "nearest_distance"},
        {"distance_lake_m": check},
        catalog,
    )
    candidates = [
        item for item in output if item["properties"].get("role") == "nearest_candidate"
    ]
    assert candidates and candidates[0]["geometry"]["type"] == "MultiPolygon"


def test_existing_pass_is_preserved_and_affected_case_requires_review_again() -> None:
    existing = {
        "geo-v4-review-01-46089321": {"map_review": "PASS", "reason": "checked"},
        "geo-v4-review-17-42527084": {"map_review": "FAIL", "reason": "old"},
    }
    preserved = _preserve_review(existing, "geo-v4-review-01-46089321")
    assert preserved["map_review"] == "PASS"
    affected = _preserve_review(existing, "geo-v4-review-17-42527084")
    assert affected["map_review"] == "REVIEW_AGAIN"
    assert affected["previous_map_review"] == "FAIL"
