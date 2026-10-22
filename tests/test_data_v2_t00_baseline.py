from __future__ import annotations

import pytest

from scripts.run_data_v2_t00_baseline import (
    METRIC_UNITS,
    _encoded_feature_names,
    _feature_rows,
    _fold_split,
    _metrics,
)


def _row(identifier: str, cluster: str, listing: str) -> dict:
    return {
        "observation_id": identifier,
        "source_listing_id": listing,
        "property_cluster_id": cluster,
        "area_m2": 60.0,
        "bedrooms": 2,
        "bathrooms": 1,
        "city": "Hanoi",
        "district": "Cau Giay",
        "project_id": "project-1",
        "asking_price_vnd": 3_000_000_000,
        "distance_primary_center_m": 123.0,
        "listing_floor": "12",
        "listing_furniture": "full",
        "listing_legal_status": "pink book",
        "listing_house_orientation": "east",
        "listing_balcony_orientation": "west",
        "listing_building_tower": "A",
        "area_basis": "usable",
    }


def test_feature_rows_keep_only_locked_fields_and_unknown_seven():
    rows = _feature_rows([_row("obs", "cluster", "listing")])
    row = rows[0]
    assert row["_geo_values"] == {
        "distance_primary_center_m": 123.0,
        "distance_major_road_m": None,
        "distance_airport_m": None,
        "distance_coast_m": None,
        "distance_lake_m": None,
        "distance_river_m": None,
        "poi_density_1km": None,
        "poi_diversity_1km": None,
        "road_density_1km": None,
        "parks_1km": None,
        "schools_1km": None,
        "hospitals_2km": None,
        "malls_3km": None,
        "urban_rail_stations_2km": None,
        "cultural_pois_3km": None,
    }
    assert all(
        row[name] is None
        for name in (
            "area_basis",
            "listing_floor",
            "listing_furniture",
            "listing_legal_status_claim",
            "listing_house_orientation",
            "listing_balcony_orientation",
            "listing_building_tower",
        )
    )
    assert "asking_price_vnd" in row
    assert "listing_full_location" not in row


def test_fold_split_requires_exact_ids_and_group_isolation():
    rows = [
        {
            "observation_id": f"obs-{i}",
            "property_cluster_id": f"c-{i}",
            "source_listing_id": f"l-{i}",
        }
        for i in range(5)
    ]
    assignments = [
        {"observation_id": row["observation_id"], "fold_id": i}
        for i, row in enumerate(rows)
    ]
    splits = _fold_split(rows, assignments)
    assert len(splits) == 5
    duplicated = [dict(row) for row in rows]
    duplicated[1]["property_cluster_id"] = duplicated[0]["property_cluster_id"]
    with pytest.raises(ValueError, match="outer_fold_cluster_leakage"):
        _fold_split(
            duplicated,
            [
                {"observation_id": row["observation_id"], "fold_id": i % 2}
                for i, row in enumerate(duplicated)
            ],
        )


def test_ten_metric_units_and_values():
    y = __import__("numpy").array([100.0, 200.0, 300.0])
    pred = __import__("numpy").array([110.0, 180.0, 300.0])
    values = _metrics(y, pred)
    assert set(values) == set(METRIC_UNITS)
    assert values["signed_percentage_bias"] == pytest.approx(0.0)
    assert values["mape_fraction"] == pytest.approx(0.0666666667)
    assert values["within_10_fraction"] == pytest.approx(1.0)


def test_ten_metric_output_rejects_empty_input():
    import numpy as np

    with pytest.raises(ValueError, match="metric_length_or_empty"):
        _metrics(np.array([]), np.array([]))


def test_encoded_width_is_dynamic_and_names_must_match_matrices():
    import numpy as np

    class Preprocessor:
        def get_feature_names_out(self):
            return ["numeric__a", "categorical__b"]

    names = _encoded_feature_names(Preprocessor(), np.zeros((4, 2)), np.zeros((1, 2)))
    assert names == ["numeric__a", "categorical__b"]
    with pytest.raises(ValueError, match="t00_dynamic_encoded_width_mismatch"):
        _encoded_feature_names(Preprocessor(), np.zeros((4, 3)), np.zeros((1, 2)))
