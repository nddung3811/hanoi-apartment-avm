import joblib
import numpy as np

from avm.modeling.apartment_preprocessing import (
    GroupRoomImputer,
    floor_from_unit_text,
    normalize_attribute,
    recover_rooms,
)
from scripts.run_apartment_pipeline_update import contract, enrich, pipeline


def test_floor_is_not_building_total_or_range_midpoint():
    assert normalize_attribute("listing_floor", "tòa nhà 30 tầng") is None
    assert normalize_attribute("listing_floor", "15") == "exact_15"
    assert normalize_attribute("listing_floor", "15-20") == "range_15-20"
    assert normalize_attribute("listing_floor", "cao") == "high_unspecified"
    assert floor_from_unit_text("Tòa nhà 30 tầng") is None
    assert floor_from_unit_text("Tòa nhà tầng 30") is None
    assert floor_from_unit_text("Căn hộ tầng 15, tòa nhà 30 tầng") == "exact_15"
    assert floor_from_unit_text("Căn hộ tầng 15-20") == "range_15-20"


def test_missing_furniture_and_orientation_are_not_observed_categories():
    assert normalize_attribute("listing_furniture", None) is None
    assert normalize_attribute("listing_furniture", "Không nội thất") == "unfurnished"
    assert normalize_attribute("listing_house_orientation", None) is None
    assert normalize_attribute("listing_balcony_orientation", "SE") == "SE"


def test_unit_evidence_does_not_borrow_another_units_rooms():
    assert recover_rooms("55m2 2PN 1WC", "bedrooms") == 2
    assert recover_rooms("55m2 2PN; 80m2 3PN", "bedrooms") is None
    assert recover_rooms("55m2 không ghi số phòng", "bathrooms") is None


def example_matrix():
    c = contract()
    x = np.ones((60, len(c.logical_order)), dtype=object)
    x[:, len(c.numeric_columns) + 1 :] = "UNKNOWN"
    x[:, 0] = np.log(65)
    x[:, 1] = 2
    x[:, 2] = 1
    return c, x


def test_group_imputer_fit_scope_discrete_and_original_mask():
    c, x = example_matrix()
    x[0, 1] = np.nan
    x[0, 13] = 0  # valid POI count
    p = GroupRoomImputer(c.logical_order).fit(
        x, cluster_ids=[f"cluster{i}" for i in range(60)]
    )
    q = p.transform(x)
    assert q[0, 1] == 2 and q[0, -2] == 1
    assert q[0, 13] == 0
    assert np.isnan(x[0, 1])


def test_pipeline_order_unseen_and_saved_reload(tmp_path):
    c, x = example_matrix()
    x[0, 1] = np.nan
    y = np.arange(60) / 60 + 20
    for strategy in ("M0", "M1", "M2"):
        p = pipeline(
            "ExtraTreesRegressor", {"params": {"n_estimators": 3}}, strategy, c
        )
        kwargs = {"rooms__cluster_ids": list(range(60))} if strategy == "M2" else {}
        p.fit(x, y, **kwargs)
        q = x[:4].copy()
        q[:, -1] = "UNSEEN_CATEGORY"
        path = tmp_path / f"{strategy}.joblib"
        joblib.dump(p, path)
        assert np.array_equal(p.predict(q), joblib.load(path).predict(q))


def test_original_cv_seed_rule_and_full_fit_seed():
    c = contract()
    config = {"params": {"n_estimators": 3}}
    for fold in range(5):
        p = pipeline("ExtraTreesRegressor", config, "M0", c, seed=42 + fold)
        assert p.named_steps["regressor"].random_state == 42 + fold
    assert (
        pipeline("ExtraTreesRegressor", config, "M0", c)
        .named_steps["regressor"]
        .random_state
        == 42
    )


def test_enrichment_matches_ids_and_never_adds_target():
    c, x = example_matrix()
    originals = x.copy()
    norm = {"unit1": {"bedrooms": 3}, "unit2": {"bedrooms": None}}
    q = enrich(x[:2], ["unit2", "unit1"], norm, True, c)
    assert np.isnan(q[0, 1]) and q[1, 1] == 3
    assert q.shape[1] == len(c.logical_order)
    assert np.array_equal(x, originals)
