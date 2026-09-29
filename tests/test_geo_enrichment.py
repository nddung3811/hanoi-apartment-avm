from datetime import date

import pytest

from avm.geo.config import OSM_TAG_RULES, UrbanCenter
from avm.geo.geometry import (
    distance_to_feature_m,
    haversine_m,
    polygon_share_within_radius,
    polygon_union_diagnostics,
    valid_coordinate,
)
from avm.geo.index import SpatialIndex
from avm.geo.models import GeoDataCatalog, GeoFeature, ProjectMetadata
from avm.geo.pipeline import GeoEnrichmentPipeline
from avm.geo.project import enrich_project_metadata
from avm.geo.quality import build_manual_audit, write_json


def point(
    feature_id: str, category: str, latitude: float, longitude: float, **tags: str
) -> GeoFeature:
    return GeoFeature(
        feature_id=feature_id,
        layer=category,
        category=category,
        name=feature_id,
        latitude=latitude,
        longitude=longitude,
        tags=tags,
    )


def test_distance_uses_meters_and_is_nationwide() -> None:
    assert haversine_m(21.0285, 105.8542, 21.0285, 105.8542) == pytest.approx(0)
    assert haversine_m(21.0285, 105.8542, 21.0295, 105.8542) == pytest.approx(
        111.2, abs=1.0
    )
    for latitude, longitude in ((21.03, 105.85), (10.78, 106.70), (16.05, 108.20)):
        assert haversine_m(latitude, longitude, latitude + 0.01, longitude + 0.01) > 0


def test_invalid_coordinates_are_rejected() -> None:
    assert not valid_coordinate(91, 105)
    assert not valid_coordinate(None, 105)
    result = GeoEnrichmentPipeline(GeoDataCatalog()).enrich_one(
        {"listing_id": "bad", "latitude": 91, "longitude": 105}
    )
    assert result["coordinate_valid"] is False
    assert result["distance_school_m"] is None
    assert result["feature_status"]["distance_school_m"] == "invalid_coordinate"


def test_nearest_and_buffer_count_use_spatial_index() -> None:
    features = [
        point("near", "school", 21.0005, 105.0),
        point("far", "school", 21.02, 105.0),
    ]
    index = SpatialIndex(features)
    nearest, distance = index.nearest(21.0, 105.0)
    assert nearest is not None and nearest.feature_id == "near"
    assert distance == pytest.approx(55.6, abs=3)
    assert index.deduplicated_count(21.0, 105.0, 1_000) == 1


def test_land_share_uses_local_meter_geometry() -> None:
    square = GeoFeature(
        feature_id="green-1",
        layer="green_land",
        category="green_land",
        name="square",
        latitude=0,
        longitude=0,
        geometry_type="Polygon",
        coordinates=[
            [[-0.02, -0.02], [0.02, -0.02], [0.02, 0.02], [-0.02, 0.02], [-0.02, -0.02]]
        ],
    )
    share = polygon_share_within_radius(0, 0, square, 1_000)
    assert 0.9 <= share <= 1.0


def test_multipolygon_keeps_disjoint_outers_separate_from_holes() -> None:
    feature = GeoFeature(
        feature_id="multi",
        layer="water",
        category="water",
        name="two ponds",
        latitude=21.0,
        longitude=105.0,
        geometry_type="MultiPolygon",
        coordinates=[
            [
                [
                    [104.995, 20.995],
                    [105.005, 20.995],
                    [105.005, 21.005],
                    [104.995, 21.005],
                    [104.995, 20.995],
                ]
            ],
            [
                [
                    [105.010, 21.010],
                    [105.020, 21.010],
                    [105.020, 21.020],
                    [105.010, 21.020],
                    [105.010, 21.010],
                ]
            ],
        ],
    )
    assert distance_to_feature_m(21.015, 105.015, feature) == pytest.approx(0)
    assert polygon_share_within_radius(21.0, 105.0, feature, 2_000) > 0.1


def test_polygon_union_uses_full_buffer_and_deduplicates_overlaps() -> None:
    square = GeoFeature(
        feature_id="land-1",
        layer="green_land",
        category="green_land",
        name="small square",
        latitude=21.0,
        longitude=105.0,
        geometry_type="Polygon",
        coordinates=[
            [[104.998, 20.998], [105.002, 20.998], [105.002, 21.002],
             [104.998, 21.002], [104.998, 20.998]]
        ],
    )
    overlapping = GeoFeature(
        feature_id="land-duplicate-representation",
        layer="green_land",
        category="green_land",
        name="same footprint",
        latitude=21.0,
        longitude=105.0,
        geometry_type="Polygon",
        coordinates=square.coordinates,
        tags={"osm_id": "same-object"},
    )
    single = polygon_share_within_radius(21.0, 105.0, square, 1_000)
    diagnostics = polygon_union_diagnostics(
        21.0, 105.0, [square, overlapping], 1_000
    )
    assert 0.0 < single < 0.2
    assert diagnostics["share"] == pytest.approx(single, abs=0.01)
    assert diagnostics["union_intersection_area_m2"] < diagnostics["buffer_area_m2"]
    assert diagnostics["contributions"][1]["overlap_sample_count"] > 0


def test_poi_diversity_is_normalized_shannon_entropy_and_duplicates_are_avoided() -> (
    None
):
    catalog = GeoDataCatalog()
    catalog.add_features(
        "poi",
        [
            point("school:1", "poi", 21.0, 105.0, osm_id="1", amenity="school"),
            point(
                "school:1:duplicate", "poi", 21.0, 105.0, osm_id="1", amenity="school"
            ),
            point("hospital:2", "poi", 21.0, 105.001, osm_id="2", amenity="hospital"),
        ],
    )
    result = GeoEnrichmentPipeline(catalog, centers=()).enrich_one(
        {"listing_id": "1", "latitude": 21.0, "longitude": 105.0}
    )
    assert result["poi_density_1km"] == pytest.approx(2 / 3.141592653589793, rel=1e-5)
    assert result["poi_diversity_1km"] == pytest.approx(1.0)


def test_missing_dataset_and_empty_nearby_case_are_explicit() -> None:
    catalog = GeoDataCatalog()
    catalog.add_features("school", [])
    result = GeoEnrichmentPipeline(catalog, centers=()).enrich_one(
        {"listing_id": "1", "latitude": 21.0, "longitude": 105.0}
    )
    assert result["distance_school_m"] is None
    assert result["schools_1km"] == 0
    assert result["feature_status"]["distance_school_m"] == "available"
    assert result["feature_status"]["distance_hospital_m"] == "not_available"
    empty_poi = GeoEnrichmentPipeline(GeoDataCatalog(), centers=()).enrich_one(
        {"listing_id": "1", "latitude": 21.0, "longitude": 105.0}
    )
    assert empty_poi["poi_diversity_1km"] is None


def test_rail_operational_is_separate_from_planned_and_project_age_is_historical() -> (
    None
):
    catalog = GeoDataCatalog()
    catalog.add_features(
        "urban_rail_planned",
        [
            point(
                "planned",
                "urban_rail_planned",
                21.0,
                105.0,
                railway="station",
                status="planned",
            )
        ],
    )
    catalog.add_features(
        "urban_rail_operational",
        [
            point(
                "active",
                "urban_rail_operational",
                21.01,
                105.0,
                railway="station",
                status="operational",
            )
        ],
    )
    project = ProjectMetadata(project_id="p1", handover_date=date(2020, 1, 1))
    result = GeoEnrichmentPipeline(
        catalog, centers=(), project_registry={"1": project}
    ).enrich_one(
        {
            "listing_id": "1",
            "latitude": 21.0,
            "longitude": 105.0,
            "listing_date": "2021-01-01",
        }
    )
    assert result["urban_rail_available"] is True
    assert result["distance_operational_urban_rail_m"] is not None
    assert result["project_age_at_listing"] == 366
    assert (
        enrich_project_metadata({"listing_date": "2019-01-01"}, None)[
            "project_age_at_listing"
        ]
        is None
    )


def test_nationwide_pipeline_has_valid_geometry_and_invalid_input_is_safe() -> None:
    centers = (UrbanCenter("hcm", "HCMC", None, "HCMC", 10.7769, 106.7009),)
    pipeline = GeoEnrichmentPipeline(GeoDataCatalog(), centers=centers)
    rows = pipeline.enrich_many(
        [
            {"listing_id": "hn", "latitude": 21.0285, "longitude": 105.8542},
            {"listing_id": "hcm", "latitude": 10.7769, "longitude": 106.7009},
            {"listing_id": "dn", "latitude": 16.0544, "longitude": 108.2022},
        ]
    )
    assert all(row["coordinate_valid"] for row in rows)
    assert rows[1]["distance_primary_center_m"] == pytest.approx(0)


def test_osm_rules_are_centralized_and_manual_audit_is_reproducible(tmp_path) -> None:
    assert any(
        rule.key == "amenity" and "school" in rule.values
        for rule in OSM_TAG_RULES["school"]
    )
    rows = GeoEnrichmentPipeline(GeoDataCatalog(), centers=()).enrich_many(
        [
            {"listing_id": str(i), "latitude": 21 + i / 1000, "longitude": 105}
            for i in range(12)
        ]
    )
    first = build_manual_audit(rows)
    second = build_manual_audit(rows)
    assert first == second
    output = tmp_path / "audit.json"
    write_json(first, output)
    assert output.exists()
