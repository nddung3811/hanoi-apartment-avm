import joblib
import numpy as np
import pandas as pd
import pytest

from avm.modeling.preprocessing import build_historical_preprocessor
from avm.modeling.unit_price_features import UnitPriceFeatureBuilder, UnitPricePredictor
from scripts.run_apartment_pipeline_update import contract
from scripts.run_ppsqm_feature_models import build_pipeline, dual_metrics


def sample():
    c = contract()
    x = pd.DataFrame(np.ones((80, 34), dtype=object), columns=c.logical_order)
    x.loc[:, c.categorical_columns] = "UNKNOWN"
    x["area_log"] = np.log(np.arange(80) + 40)
    x["bedrooms"] = 2
    x["bathrooms"] = 1
    x["city"] = "CITY"
    x["district"] = "DIST"
    x["project_id"] = "PROJECT"
    x["listing_floor"] = "exact_12"
    return c, x


def test_room_zero_missing_and_floor_precision():
    c, x = sample()
    x.loc[0, "bedrooms"] = 0
    x.loc[1, "bedrooms"] = np.nan
    x.loc[2, "listing_floor"] = "range_10-20"
    x.loc[3, "listing_floor"] = "high_unspecified"
    b = UnitPriceFeatureBuilder(c.logical_order, "U2_floor_interactions").fit(x)
    z = b.transform(x)
    assert np.isnan(z.loc[0, "area_per_bedroom"]) and np.isnan(
        z.loc[1, "area_per_bedroom"]
    )
    assert (
        z.loc[0, "studio_zero_observed"] == 1 and z.loc[1, "studio_zero_observed"] == 0
    )
    assert z.loc[0, "bedrooms_per_100sqm"] == 0
    assert np.isnan(z.loc[2, "floor_exact"]) and np.isnan(z.loc[3, "floor_exact"])
    assert z.loc[4, "floor_exact"] == 12


def test_context_fit_only_cluster_dedup_and_target_independence():
    c, x = sample()
    clusters = list(range(80))
    a = UnitPriceFeatureBuilder(c.logical_order, "U3_area_context").fit(
        x, np.arange(80), cluster_ids=clusters
    )
    b = UnitPriceFeatureBuilder(c.logical_order, "U3_area_context").fit(
        x, np.arange(80)[::-1] * 1e9, cluster_ids=clusters
    )
    assert a.context_ == b.context_
    assert a.context_[("project", "PROJECT")][1] == 80
    query = x[:2].copy()
    query["area_log"] = np.log(1e6)
    before = a.context_.copy()
    a.transform(query)
    assert a.context_ == before
    dup = pd.concat([x, x.iloc[:1].loc[x.index[:1].repeat(100)]], ignore_index=True)
    ids = clusters + [0] * 100
    d = UnitPriceFeatureBuilder(c.logical_order, "U3_area_context").fit(
        dup, cluster_ids=ids
    )
    assert d.context_ == a.context_


def test_target_column_and_feature_order_rejected():
    c, x = sample()
    b = UnitPriceFeatureBuilder(c.logical_order)
    with pytest.raises(ValueError, match="feature_order_or_target"):
        b.fit(x.assign(asking_price_vnd=1))
    with pytest.raises(ValueError, match="feature_order_or_target"):
        b.fit(x.iloc[:, ::-1])


def test_unit_public_predict_saved_reload_and_unknown_category(tmp_path):
    c, x = sample()
    x.loc[0, "listing_floor"] = "UNKNOWN"
    x.loc[1, "bathrooms"] = np.nan
    p = build_pipeline(
        "ExtraTreesRegressor",
        {"params": {"n_estimators": 4, "min_samples_leaf": 2}},
        c,
        "U3_area_context",
        43,
    )
    y = np.linspace(30e6, 70e6, len(x))
    p.fit(x, np.log(y), features__cluster_ids=list(range(len(x))))
    wrapper = UnitPricePredictor(p, c.logical_order)
    q = x[:4].copy()
    q["city"] = "UNSEEN"
    q["project_id"] = "UNSEEN_PROJECT"
    path = tmp_path / "unit.joblib"
    joblib.dump(wrapper, path)
    reloaded = joblib.load(path)
    assert wrapper.prediction_unit_ == "VND/m2"
    assert np.array_equal(wrapper.predict(q), reloaded.predict(q))
    assert np.allclose(
        wrapper.predict_total_price(q),
        wrapper.predict(q) * np.exp(q.area_log.astype(float)),
    )
    assert p.named_steps["regressor"].random_state == 43


def test_ape_identity_across_units():
    price = np.array([2e9, 5e9, 9e9])
    area = np.array([40.0, 90.0, 150.0])
    pp = price / area * np.array([1.1, 0.9, 1.25])
    result = dual_metrics(price, area, pp)
    assert result["target_unit"] == "VND/m2"
    assert result["MAPE_percent"] == pytest.approx(15)


def test_unit_target_control_keeps_historical_encoded_inputs():
    c, x = sample()
    x.loc[0, "bathrooms"] = np.nan
    expected = build_historical_preprocessor(c).fit_transform(x.to_numpy())
    p = build_pipeline(
        "ExtraTreesRegressor", {"params": {"n_estimators": 3}}, c, "U0_base", 42
    )
    actual = p.named_steps["preprocessor"].fit_transform(x)
    assert np.array_equal(actual, expected)
