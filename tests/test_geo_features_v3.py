from avm.modeling.geo_features_v3 import (
    LOCATION_FIELDS,
    build_geo_overlay,
    join_geo_overlay,
)


def _base(observation_id: str = "1:unit") -> dict:
    return {
        "observation_id": observation_id,
        "source_listing_id": observation_id.split(":", 1)[0],
        "asking_price_vnd": 1_000_000_000,
        "city": "Hanoi",
        "district": "Ba Dinh",
        "area_m2": 50.0,
    }


def _geo(observation_id: str = "1:unit", status: str = "listing_valid") -> dict:
    return {
        "observation_id": observation_id,
        "source_listing_id": observation_id.split(":", 1)[0],
        "coordinate_quality": "valid",
        "coordinate_resolution_status": status,
        "geo_coordinate_source": (
            "listing_valid" if status == "listing_valid" else "project_html_map_proxy"
        ),
        "latitude": 21.0,
        "longitude": 105.8,
        "geo_point_id": "21.000000,105.800000",
        "geo_provenance": {
            "osm_snapshot": "vietnam-260916",
            "geo_schema_version": "geo-v4",
        },
        "geo_feature_status": {field: "available" for field in LOCATION_FIELDS},
        **{field: 100.0 for field in LOCATION_FIELDS},
    }


def test_project_coordinate_is_missing_and_listing_is_accepted():
    payload, audit = build_geo_overlay(
        [_base("1:unit"), _base("2:unit")],
        [_geo("1:unit"), _geo("2:unit", "project_map_proxy")],
        geo_dataset_sha256="a" * 64,
        geo_report_sha256="b" * 64,
    )
    assert audit["counts"]["coordinate_accepted"] == 1
    assert payload["records"][0]["geo_values"][LOCATION_FIELDS[0]] == 100.0
    assert payload["records"][1]["geo_values"][LOCATION_FIELDS[0]] is None
    assert "asking_price_vnd" not in payload["records"][0]


def test_join_preserves_base_target_and_ids():
    base = [_base()]
    payload, _ = build_geo_overlay(
        base,
        [_geo()],
        geo_dataset_sha256="a" * 64,
        geo_report_sha256="b" * 64,
    )
    joined, audit = join_geo_overlay(base, payload, overlay_sha256="c" * 64)
    assert audit["join_cardinality"] == "one_to_one"
    assert audit["target_preserved"] is True
    assert joined[0]["asking_price_vnd"] == base[0]["asking_price_vnd"]
    assert joined[0]["observation_id"] == base[0]["observation_id"]


def test_missing_geo_record_is_retained():
    payload, audit = build_geo_overlay(
        [_base()],
        [],
        geo_dataset_sha256="a" * 64,
        geo_report_sha256="b" * 64,
    )
    assert audit["counts"]["coordinate_rejected"] == 1
    assert payload["records"][0]["geo_values"][LOCATION_FIELDS[0]] is None
