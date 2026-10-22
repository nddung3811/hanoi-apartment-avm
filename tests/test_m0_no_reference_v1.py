import numpy as np

from avm.modeling.features.contracts import FeatureContract
from avm.modeling.m0_no_reference_v1 import (
    M0_EXCLUDED_RAW_FEATURES_V1,
    build_m0_preprocessor_v1,
    m0_feature_contract_v1,
    select_m0_raw_matrix_v1,
)


def _base_contract() -> FeatureContract:
    numeric = (
        "area_log",
        "bedrooms",
        "bathrooms",
        "project_cluster_count_log1p",
        "reference_ppsqm_log",
        "reference_support_clusters_log1p",
        "area_times_reference_price_log",
        "distance_primary_center_m",
        "distance_major_road_m",
        "distance_airport_m",
        "distance_coast_m",
        "distance_lake_m",
        "distance_river_m",
        "poi_density_1km",
        "poi_diversity_1km",
        "road_density_1km",
        "parks_1km",
        "schools_1km",
        "hospitals_2km",
        "malls_3km",
        "urban_rail_stations_2km",
        "cultural_pois_3km",
    )
    categorical = (
        "district",
        "city",
        "listing_floor",
        "listing_furniture",
        "listing_legal_status_claim",
        "listing_house_orientation",
        "listing_balcony_orientation",
        "area_basis",
        "project_id",
        "listing_building_tower",
        "reference_fallback_level",
    )
    return FeatureContract(
        "T00",
        numeric + ("district_missing",) + categorical,
        numeric,
        categorical,
        None,
    )


def _base_matrix() -> np.ndarray:
    contract = _base_contract()
    matrix = np.full((4, 34), np.nan, dtype=object)
    for row in range(4):
        for col in range(22):
            matrix[row, col] = float(row + col + 1)
        matrix[row, 22] = float(row == 0)
        for col in range(23, 34):
            matrix[row, col] = "UNKNOWN" if row == 0 else f"category_{col}_{row % 2}"
    matrix[:, contract.logical_order.index("district")] = [
        "UNKNOWN",
        "D1",
        "D2",
        "D1",
    ]
    matrix[:, contract.logical_order.index("city")] = ["C1", "C1", "C2", "C2"]
    matrix[:, contract.logical_order.index("project_id")] = [
        "P1",
        "P2",
        "UNKNOWN",
        "P1",
    ]
    matrix[1, contract.logical_order.index("schools_1km")] = np.nan
    return matrix


def test_m0_contract_drops_exact_four_slots_and_shifts_preprocessor_indices():
    base = _base_contract()
    m0 = m0_feature_contract_v1(base)
    assert len(m0.logical_order) == 30
    assert all(name not in m0.logical_order for name in M0_EXCLUDED_RAW_FEATURES_V1)
    assert m0.logical_order == tuple(
        name for name in base.logical_order if name not in M0_EXCLUDED_RAW_FEATURES_V1
    )
    preprocessor = build_m0_preprocessor_v1(base)
    assert preprocessor.transformers[0][2] == list(range(19))
    assert preprocessor.transformers[2][2] == [19]
    assert preprocessor.transformers[3][2] == list(range(20, 30))


def test_poisoning_removed_reference_slots_cannot_change_m0_or_inference():
    base = _base_contract()
    clean = _base_matrix()
    poisoned = clean.copy()
    for name in M0_EXCLUDED_RAW_FEATURES_V1:
        poisoned[:, base.logical_order.index(name)] = [
            "poison_a",
            -999999999.0,
            "poison_c",
            10**30,
        ]
    clean_m0 = select_m0_raw_matrix_v1(clean, base)
    poisoned_m0 = select_m0_raw_matrix_v1(poisoned, base)
    np.testing.assert_allclose(
        clean_m0[:, :20].astype(float),
        poisoned_m0[:, :20].astype(float),
        equal_nan=True,
    )
    np.testing.assert_array_equal(clean_m0[:, 20:], poisoned_m0[:, 20:])

    clean_preprocessor = build_m0_preprocessor_v1(base)
    clean_transformed = clean_preprocessor.fit_transform(clean_m0)
    poison_transformed = clean_preprocessor.transform(poisoned_m0)
    np.testing.assert_array_equal(clean_transformed, poison_transformed)


def test_m0_matrix_selection_preserves_ids_as_external_scope():
    base = _base_contract()
    matrix = _base_matrix()
    observation_ids = ("o1", "o2", "o3", "o4")
    selected = select_m0_raw_matrix_v1(matrix, base)
    assert len(observation_ids) == selected.shape[0]
