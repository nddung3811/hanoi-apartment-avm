from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from avm.modeling.extrapolating_u1 import HedonicUnitPredictor, RoutedHedonicPredictor
from scripts.run_apartment_pipeline_update import contract
from scripts.run_u1_extrapolation_review import candidates, run, stress_partition


def sample():
    c = contract()
    area = np.linspace(50, 120, 60)
    x = pd.DataFrame(
        np.ones((60, len(c.logical_order)), dtype=object), columns=c.logical_order
    )
    x.loc[:, list(c.categorical_columns)] = "UNKNOWN"
    x["area_log"] = np.log(area)
    rows = [
        dict(
            observation_id=str(i),
            source_listing_id=str(i),
            property_cluster_id=str(i),
            area_m2=float(a),
            asking_price_vnd=float(25e9 * (a / 100) ** 1.5),
        )
        for i, a in enumerate(area)
    ]
    return x, rows


def test_hedonic_can_extrapolate_area_with_covariates_only():
    x, rows = sample()
    model = HedonicUnitPredictor(x.columns, 5e9, 0.01).fit(x, rows)
    query = x.iloc[-1:].copy()
    query["area_log"] = np.log(300.0)
    prediction = model.predict(query)[0] * 300
    assert prediction > max(r["asking_price_vnd"] for r in rows)
    assert prediction == pytest.approx(25e9 * 3**1.5, rel=0.02)
    assert model.total_area_elasticity == pytest.approx(1.5, abs=0.02)


def test_reference_price_features_cannot_leak_into_hedonic_fit_or_inference():
    x, rows = sample()
    first = HedonicUnitPredictor(x.columns, 10e9, 10.0).fit(x, rows)
    changed = x.copy()
    for column in [
        "reference_ppsqm_log",
        "area_times_reference_price_log",
        "reference_support_clusters_log1p",
    ]:
        changed[column] = np.arange(len(x)) * 1e9
    second = HedonicUnitPredictor(x.columns, 10e9, 10.0).fit(changed, rows)
    np.testing.assert_allclose(first.predict(x), second.predict(changed), rtol=1e-12)
    with pytest.raises(ValueError, match="target column"):
        first.predict(x.assign(asking_price_vnd=25e9))


def test_fit_scope_and_input_alignment_are_checked():
    x, rows = sample()
    model = HedonicUnitPredictor(x.columns, 20e9, 1.0).fit(x, rows)
    assert model.fit_n == sum(r["asking_price_vnd"] >= 20e9 for r in rows)
    with pytest.raises(ValueError, match="alignment"):
        HedonicUnitPredictor(x.columns, 20e9, 1.0).fit(x, rows[::-1])
    with pytest.raises(ValueError, match="At least 20"):
        HedonicUnitPredictor(x.columns, 1e12, 1.0).fit(x, rows)


def test_serialized_routed_model_matches_price_free_inference(tmp_path):
    x, rows = sample()
    expert = HedonicUnitPredictor(x.columns, 10e9, 10.0).fit(x, rows)
    model = RoutedHedonicPredictor(expert, expert, 0.5)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_allclose(joblib.load(path).predict(x), model.predict(x))


def test_stress_holds_out_full_connected_groups_not_just_high_price_rows():
    rows = [
        dict(
            observation_id="a",
            source_listing_id="l1",
            property_cluster_id="p1",
            asking_price_vnd=45e9,
        ),
        dict(
            observation_id="b",
            source_listing_id="l1",
            property_cluster_id="p2",
            asking_price_vnd=15e9,
        ),
        dict(
            observation_id="c",
            source_listing_id="l2",
            property_cluster_id="p2",
            asking_price_vnd=16e9,
        ),
        dict(
            observation_id="d",
            source_listing_id="l3",
            property_cluster_id="p3",
            asking_price_vnd=20e9,
        ),
    ]
    mask, fit_rows, query_rows = stress_partition(rows)
    assert mask.tolist() == [True, True, True, False]
    assert [r["observation_id"] for r in fit_rows] == ["d"]
    assert {r["observation_id"] for r in query_rows} == {"a", "b", "c"}
    assert len(candidates()) == 8


def test_repeat_test_is_blocked_before_loading_data(tmp_path, monkeypatch):
    from scripts import run_u1_extrapolation_review as runner

    (tmp_path / "evaluation_started.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        runner, "load_historical_cohort", lambda _: pytest.fail("Must not fit again")
    )
    with pytest.raises(FileExistsError, match="already started"):
        run(SimpleNamespace(stage="evaluate", output=tmp_path))
