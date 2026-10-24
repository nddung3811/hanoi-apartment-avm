from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from avm.modeling.high_value_u1 import (
    HighValueGate,
    HighValueU1Predictor,
    fit_experts,
    high_value_mask,
    mix_units,
    route_weight,
)
from avm.modeling.structural_u1 import fit_structural
from scripts.run_apartment_pipeline_update import contract, sha
from scripts.run_u1_high_value_review import cached_validation, candidates, choose, run


@pytest.fixture(scope="module")
def fitted():
    c = contract()
    x = pd.DataFrame(
        np.ones((60, len(c.logical_order)), dtype=object), columns=c.logical_order
    )
    x.loc[:, list(c.categorical_columns)] = "UNKNOWN"
    x["city"], x["district"], x["project_id"] = "CITY", "DISTRICT", "PROJECT"
    x["reference_fallback_level"] = "project"
    x["area_log"] = np.log(np.arange(60) + 50.0)
    x["reference_ppsqm_log"] = np.log(100e6)
    x["bedrooms"], x["bathrooms"] = 2.0, 1.0
    rows = [
        dict(
            property_cluster_id=str(i),
            area_m2=i + 50.0,
            asking_price_vnd=25e9 + i * 100e6 if i < 30 else (i + 50.0) * 100e6,
        )
        for i in range(60)
    ]
    gate = HighValueGate(c).fit(x, rows)
    experts = fit_experts(c, x, rows)
    base = fit_structural("u1_baseline", c, x, rows)
    return x, rows, gate, experts, base


def test_train_membership_threshold_and_alignment():
    rows = [{"asking_price_vnd": 19e9}, {"asking_price_vnd": 20e9}]
    assert high_value_mask(rows, 2).tolist() == [False, True]
    with pytest.raises(ValueError, match="align"):
        high_value_mask(rows, 1)


def test_hard_router_uses_predicted_total_price_only():
    prediction = mix_units(
        [100e6, 250e6], [500e6, 500e6], [0.9, 0.1], [100, 100], "base20", 1.0
    )
    np.testing.assert_array_equal(prediction, [100e6, 500e6])
    np.testing.assert_array_equal(
        route_weight([200e6], [0.1], [100], "base20", 0.5), [0.5]
    )


def test_soft_gate_blends_on_price_scale_with_fixed_strength():
    prediction = mix_units(
        [100e6, 250e6], [500e6, 500e6], [0.9, 0.1], [100, 100], "probability", 0.5
    )
    np.testing.assert_allclose(prediction, [280e6, 262.5e6])


@pytest.mark.parametrize(
    "probability,area,route",
    [
        ([1.1], [100], "probability"),
        ([0.5], [float("nan")], "base20"),
        ([0.5, 0.1], [100], "base20"),
        ([0.5], [100], "oracle_true_price"),
    ],
)
def test_invalid_or_oracle_routing_is_rejected(probability, area, route):
    with pytest.raises(ValueError, match="routing"):
        route_weight([100e6], probability, area, route, 1.0)


def test_gate_inference_requires_covariates_without_query_target(fitted):
    x, _, gate, _, _ = fitted
    probability = gate.predict_probability(x.iloc[:4])
    assert probability.shape == (4,)
    assert ((probability >= 0) & (probability <= 1)).all()
    with pytest.raises(ValueError, match="target_column"):
        gate.predict_probability(x.iloc[:4].assign(asking_price_vnd=25e9))
    with pytest.raises(TypeError):
        gate.predict_probability(x.iloc[:4], query_prices=[25e9] * 4)


def test_expert_fits_only_high_value_train_targets(monkeypatch):
    from avm.modeling import high_value_u1 as module
    from catboost import CatBoostRegressor

    captured = {}

    def capture_fit(self, x, y, **kwargs):
        captured["targets_bn"] = np.asarray(y)
        return self

    monkeypatch.setattr(CatBoostRegressor, "fit", capture_fit)
    c = contract()
    x = pd.DataFrame(
        np.ones((21, len(c.logical_order)), dtype=object), columns=c.logical_order
    )
    x.loc[:, list(c.categorical_columns)] = "UNKNOWN"
    x["area_log"], x["reference_ppsqm_log"] = np.log(100.0), np.log(100e6)
    rows = [
        dict(
            property_cluster_id=str(i),
            asking_price_vnd=25e9 if i < 20 else 5e9,
            area_m2=100.0,
        )
        for i in range(21)
    ]

    def capture_extra(name, c, features, fit_rows):
        captured["extra_rows"] = fit_rows
        return object()

    monkeypatch.setattr(module, "fit_structural", capture_extra)
    fit_experts(c, x, rows)
    assert len(captured["extra_rows"]) == 20
    assert (captured["targets_bn"] == 25.0).all()


def test_mixture_predicts_and_survives_serialization_without_labels(fitted, tmp_path):
    x, _, gate, experts, base = fitted
    model = HighValueU1Predictor(
        base, experts["cat_total_mae"], gate, "probability", 0.5
    )
    query = x.iloc[:5].copy()
    prediction = model.predict(query)
    assert np.isfinite(prediction).all() and (prediction > 0).all()
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_allclose(joblib.load(path).predict(query), prediction)


def test_selection_uses_whole_validation_mae_and_keeps_control_in_ties():
    scores = {
        "original_blend": {"metrics": {"MAE_VND": 100}},
        "specialist": {"metrics": {"MAE_VND": 101}},
    }
    assert choose(scores, list(scores)) == "original_blend"
    scores["specialist"]["metrics"]["MAE_VND"] = 100
    assert choose(scores, list(scores)) == "original_blend"
    assert len(candidates()) == 8


def test_evaluate_refuses_a_second_test_before_loading_cohort(tmp_path, monkeypatch):
    from scripts import run_u1_high_value_review as runner

    (tmp_path / "evaluation_started.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        runner, "load_historical_cohort", lambda _: pytest.fail("Must not fit again")
    )
    with pytest.raises(FileExistsError, match="already started"):
        run(SimpleNamespace(stage="evaluate", output=tmp_path))


@pytest.mark.parametrize("tamper", [None, "creator", "query_area", "fit_label"])
def test_cache_requires_original_creator_and_unchanged_partition_values(
    tmp_path, tamper
):
    feature_code = tmp_path / "src/avm/modeling/structural_u1.py"
    feature_code.parent.mkdir(parents=True)
    feature_code.write_text("feature_code\n", encoding="utf-8")
    creator = tmp_path / "executed_runner.py"
    creator.write_text("original_creator\n", encoding="utf-8")
    row = dict(
        observation_id="train",
        asking_price_vnd=25e9,
        area_m2=100.0,
        property_cluster_id="cluster",
        source_listing_id="listing",
    )
    partitions = {"train": [row], "validation": [{"area_m2": 100.0}]}
    cache = {
        "checksums": {
            "manifest": "manifest",
            "source": {},
            "feature_code": sha(feature_code),
            "runner": sha(creator),
        },
        "fit_rows": [row.copy()],
        "fit_x": pd.DataFrame({"area_log": [np.log(100.0)]}),
        "validation_x": pd.DataFrame({"area_log": [np.log(100.0)]}),
    }
    if tamper == "creator":
        creator.write_text("different_creator\n", encoding="utf-8")
    elif tamper == "query_area":
        cache["validation_x"]["area_log"] = np.log(101.0)
    elif tamper == "fit_label":
        cache["fit_rows"][0]["asking_price_vnd"] = 26e9
    path = tmp_path / "validation_matrices.joblib"
    joblib.dump(cache, path)
    if tamper:
        with pytest.raises(ValueError, match="cache"):
            cached_validation(path, partitions, {}, "manifest", tmp_path)
    else:
        fit_rows, _, _ = cached_validation(path, partitions, {}, "manifest", tmp_path)
        assert fit_rows == [row]
