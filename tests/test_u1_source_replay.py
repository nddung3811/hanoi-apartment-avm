import pandas as pd
import pytest

from scripts.replay_u1_source_review import checked_predictions


def predictions(tmp_path, **updates):
    columns = {
        "observation_id": ["a", "b"],
        "prediction_ppsqm_vnd": [100e6, 200e6],
        "prediction_total_vnd": [10e9, 40e9],
        "target_total_vnd": [11e9, 42e9],
    }
    path = tmp_path / "predictions.csv"
    pd.DataFrame(columns | updates).to_csv(path, index=False)
    rows = [
        {"observation_id": "a", "area_m2": 100, "asking_price_vnd": 11e9},
        {"observation_id": "b", "area_m2": 200, "asking_price_vnd": 42e9},
    ]
    return path, rows


def test_replay_scores_same_ids_and_exact_labels(tmp_path):
    path, rows = predictions(tmp_path)
    assert checked_predictions(path, rows)["MAE_VND"] == 1.5e9


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"observation_id": ["a", "a"]}, "IDs/order"),
        ({"target_total_vnd": [11e9, 43e9]}, "labels differ"),
        ({"prediction_total_vnd": [10e9, 41e9]}, "price/area pairing"),
        ({"prediction_ppsqm_vnd": [100e6, float("nan")]}, "positive and finite"),
    ],
)
def test_replay_rejects_changed_identity_label_area_or_invalid_prediction(
    tmp_path, updates, message
):
    path, rows = predictions(tmp_path, **updates)
    with pytest.raises(ValueError, match=message):
        checked_predictions(path, rows)
