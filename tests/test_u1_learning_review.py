from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from avm.modeling.alternative_u1 import (
    AlternativeU1Predictor,
    fit_alternative,
    mae_multiplier,
)
from scripts.run_u1_learning_review import choose


def test_evaluate_refuses_existing_test_result_before_building_features(
    tmp_path, monkeypatch
):
    import json

    from scripts import run_u1_learning_review as runner

    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr(
        runner, "load_historical_cohort", lambda _: ([], None, None, {})
    )
    monkeypatch.setattr(runner, "validate_manifest", lambda *args: {})
    monkeypatch.setattr(runner, "contract", lambda: None)
    monkeypatch.setattr(
        runner, "prepare_matrices", lambda *args: pytest.fail("Must not fit again")
    )
    (tmp_path / "result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already been evaluated"):
        runner.run("evaluate", tmp_path, manifest, tmp_path)


def test_direct_targets_return_unit_prices_for_observed_areas():
    features = pd.DataFrame({"area_log": np.log([50.0, 100.0])})
    pipeline = SimpleNamespace(predict=lambda _: np.array([5.0, 8.0]))
    model = AlternativeU1Predictor(pipeline, "total_price")
    np.testing.assert_allclose(model.predict(features), [100e6, 80e6])
    unit_model = AlternativeU1Predictor(pipeline, "area_weighted_ppsqm")
    np.testing.assert_allclose(unit_model.predict(features), [5e6, 8e6])


def test_area_weighting_and_target_scaling_are_train_only(monkeypatch):
    captured = {}

    class Pipeline:
        def fit(self, features, target, **kwargs):
            captured.update(target=target, kwargs=kwargs)

    monkeypatch.setattr(
        "avm.modeling.alternative_u1.build_pipeline", lambda *args: Pipeline()
    )
    rows = [
        {"area_m2": 50.0, "asking_price_vnd": 5e9, "property_cluster_id": "a"},
        {"area_m2": 100.0, "asking_price_vnd": 8e9, "property_cluster_id": "b"},
    ]
    fit_alternative("area_weighted_ppsqm", None, None, rows)
    np.testing.assert_allclose(captured["target"], [100.0, 80.0])
    np.testing.assert_allclose(
        captured["kwargs"]["regressor__sample_weight"], [2 / 3, 4 / 3]
    )
    fit_alternative("total_price", None, None, rows)
    np.testing.assert_allclose(captured["target"], [5.0, 8.0])


def test_selection_uses_only_finite_validation_mae():
    scores = [
        {"candidate": "a", "metrics": {"MAE_VND": 10, "MAPE_percent": 1}},
        {"candidate": "b", "metrics": {"MAE_VND": 9, "MAPE_percent": 5}},
    ]
    assert choose(scores)["candidate"] == "b"
    with pytest.raises(ValueError, match="Finite"):
        choose([{"candidate": "a", "metrics": {"MAE_VND": float("nan")}}])


def test_multiplier_minimizes_bounded_absolute_price_error():
    truth = np.array([100, 210, 310, 410], dtype=float)
    prediction = np.array([100, 200, 300, 400], dtype=float)
    multiplier = mae_multiplier(truth, prediction)
    best = np.abs(truth - prediction * multiplier).sum()
    assert 0.95 <= multiplier <= 1.05
    assert all(
        best <= np.abs(truth - prediction * value).sum() + 1e-9
        for value in np.linspace(0.95, 1.05, 101)
    )
    with pytest.raises(ValueError, match="positive finite"):
        mae_multiplier(truth, np.zeros(4))
