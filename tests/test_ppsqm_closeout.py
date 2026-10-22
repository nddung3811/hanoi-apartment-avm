import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.closeout_ppsqm_diagnostics import diagnostic_inputs
from scripts.run_ppsqm_feature_models import fit_predictor
from tests.test_unit_price_features import sample


def inputs_fixture():
    c, x = sample()
    x.loc[0, "bedrooms"] = np.nan
    x.loc[1, "bedrooms"] = 0
    cov = x.copy()
    cov["bedrooms"] = 4
    cov["listing_furniture"] = "fully_furnished"
    cov["listing_floor"] = "exact_25"
    cov.index = cov.index.astype(str)
    return c, x, cov


def test_diagnostic_modes_independent_and_do_not_mutate():
    c, x, cov = inputs_fixture()
    matrix = x.to_numpy().copy()
    before = matrix.copy()
    source_before = cov.copy(deep=True)
    d1, arm1 = diagnostic_inputs(matrix, x.index, c, "D1_source_only", cov)
    d2, arm2 = diagnostic_inputs(matrix, x.index, c, "D2_ratios_only", cov)
    assert arm1 == "U0_base" and arm2 == "U1_rooms_attributes"
    assert (d1.bedrooms == 4).all() and np.isnan(d2.bedrooms.iloc[0])
    assert d2.bedrooms.iloc[1] == 0
    assert (d1.listing_floor == x.listing_floor).all()
    assert (d2.listing_furniture == x.listing_furniture).all()
    pd.testing.assert_frame_equal(cov, source_before)
    pd.testing.assert_frame_equal(pd.DataFrame(matrix), pd.DataFrame(before))


@pytest.mark.parametrize("mode", ["D1_source_only", "D2_ratios_only"])
def test_diagnostic_pipeline_reload_and_query_target_rejection(mode, tmp_path):
    c, x, cov = inputs_fixture()
    d, arm = diagnostic_inputs(x.to_numpy(), x.index, c, mode, cov)
    rows = [
        dict(asking_price_vnd=2e9 + i * 1e7, area_m2=50 + i, property_cluster_id=str(i))
        for i in range(len(x))
    ]
    p = fit_predictor(
        "ExtraTreesRegressor", {"params": {"n_estimators": 3}}, c, arm, 43, d, rows
    )
    engineered = p.pipeline.named_steps["features"].transform(d)
    assert list(engineered.columns[:34]) == list(c.logical_order)
    assert len(engineered.columns) == (34 if mode.startswith("D1") else 39)
    if mode.startswith("D2"):
        assert np.isnan(engineered.area_per_bedroom.iloc[0])
        assert np.isnan(engineered.area_per_bedroom.iloc[1])
        assert engineered.bedrooms_per_100sqm.iloc[1] == 0
    with pytest.raises(ValueError, match="feature_order_or_target"):
        p.predict(d.assign(asking_price_vnd=1))
    with pytest.raises(ValueError, match="feature_order_or_target"):
        p.predict(d.iloc[:, ::-1])
    path = tmp_path / "diagnostic.joblib"
    joblib.dump(p, path)
    assert np.array_equal(p.predict(d.iloc[:3]), joblib.load(path).predict(d.iloc[:3]))
