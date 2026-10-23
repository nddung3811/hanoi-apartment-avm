import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import tune_u1_validation as tuner
from scripts.run_u1_frozen_split import freeze_manifest


def cohort():
    return [
        {
            "observation_id": str(index),
            "source_listing_id": f"listing-{index}",
            "property_cluster_id": f"cluster-{index}",
            "asking_price_vnd": 100.0,
            "area_m2": 10.0,
        }
        for index in range(100)
    ]


def manifest_for(rows):
    return {
        **freeze_manifest(rows, mode="grouped"),
        "source_sha256": {"source": "hash"},
    }


def test_manifest_rejects_partition_or_source_changes():
    rows = cohort()
    manifest = manifest_for(rows)
    partitions = tuner.validate_manifest(rows, manifest, {"source": "hash"})
    assert sum(map(len, partitions.values())) == 100
    with pytest.raises(ValueError, match="source hashes"):
        tuner.validate_manifest(rows, manifest, {"source": "changed"})
    manifest["partitions"]["test"].append(manifest["partitions"]["train"][0])
    with pytest.raises(ValueError, match="partition"):
        tuner.validate_manifest(rows, manifest, {"source": "hash"})


def test_selection_uses_validation_mae_with_deterministic_ties():
    scores = [
        {"config": {"id": "a"}, "metrics": {"MAE_VND": 20, "MAPE_percent": 1}},
        {"config": {"id": "c"}, "metrics": {"MAE_VND": 10, "MAPE_percent": 8}},
        {"config": {"id": "b"}, "metrics": {"MAE_VND": 10, "MAPE_percent": 9}},
    ]
    assert tuner.select_candidate(scores)["config"]["id"] == "b"
    with pytest.raises(ValueError, match="finite"):
        tuner.select_candidate(
            [{"config": {"id": "x"}, "metrics": {"MAE_VND": np.nan}}]
        )


@pytest.mark.parametrize("mutate_manifest", [False, True])
def test_selection_is_persisted_before_test_features_are_built(
    tmp_path, monkeypatch, mutate_manifest
):
    rows = cohort()
    manifest = manifest_for(rows)
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        tuner,
        "load_historical_cohort",
        lambda _: (rows, None, None, {"source": "hash"}),
    )
    monkeypatch.setattr(tuner, "contract", lambda: None)
    monkeypatch.setattr(
        tuner,
        "candidate_configs",
        lambda: [{"id": "a", "params": {}}, {"id": "b", "params": {}}],
    )
    calls = []

    def prepare(fit_rows, query_rows, *args):
        calls.append((fit_rows, query_rows))
        if len(calls) == 2:
            selection = json.loads((tmp_path / "run/selection.json").read_text())
            assert len(selection["validation_scores"]) == 2
            assert selection["test_evaluations_before_selection"] == 0
            assert selection["selected_config"]["id"] == "a"
            raise RuntimeError("test-build boundary")
        return fit_rows, object(), len(query_rows), {}

    monkeypatch.setattr(tuner, "prepare_matrices", prepare)
    original_select = tuner.select_candidate

    def select(scores):
        if mutate_manifest:
            manifest_path.write_text("{}", encoding="utf-8")
        return original_select(scores)

    monkeypatch.setattr(tuner, "select_candidate", select)
    monkeypatch.setattr(
        tuner,
        "fit_predictor",
        lambda *args: SimpleNamespace(predict=lambda n: np.full(n, 10.0)),
    )
    error = ValueError if mutate_manifest else RuntimeError
    message = "manifest changed" if mutate_manifest else "test-build boundary"
    with pytest.raises(error, match=message):
        tuner.run(tmp_path, manifest_path, tmp_path / "run")
    assert not (tmp_path / "run/test_predictions.csv").exists()
    assert len(calls) == (1 if mutate_manifest else 2)
