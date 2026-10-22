import numpy as np
import pytest

from scripts.prepare_data_v2_comparable_v3 import (
    _append_one_column,
    _validate_geo_binding,
    _validate_geo_parity_claims,
)


def test_candidate_preparation_appends_one_column_without_changing_t00():
    base = np.empty((2, 34), dtype=object)
    base[:] = 1.0
    base[0, 3] = np.nan
    ids = ["a", "b"]
    features = [
        {"observation_id": "b", "comparable_premium_log_ppsqm": 0.25},
        {"observation_id": "a", "comparable_premium_log_ppsqm": -0.1},
    ]

    augmented = _append_one_column(base, ids, features)

    assert augmented.shape == (2, 35)
    assert np.isnan(augmented[0, 3])
    assert augmented[0, -1] == pytest.approx(-0.1)
    assert augmented[1, -1] == pytest.approx(0.25)
    for row in range(2):
        for col in range(34):
            if isinstance(base[row, col], float) and np.isnan(base[row, col]):
                assert np.isnan(augmented[row, col])
            else:
                assert augmented[row, col] == base[row, col]


def test_candidate_preparation_rejects_id_set_mismatch():
    with pytest.raises(ValueError, match="feature_id_set_mismatch"):
        _append_one_column(
            np.zeros((1, 34), dtype=object),
            ["query"],
            [{"observation_id": "other", "comparable_premium_log_ppsqm": 0.2}],
        )


@pytest.mark.parametrize(
    "geo,cohort,rows",
    [
        (
            {"cohort_manifest_sha256": "bad", "development_rows_sha256": "rows"},
            "cohort",
            "rows",
        ),
        (
            {"cohort_manifest_sha256": "cohort", "development_rows_sha256": "bad"},
            "cohort",
            "rows",
        ),
    ],
)
def test_geo_binding_rejects_either_independent_pin_mismatch(geo, cohort, rows):
    with pytest.raises(ValueError, match="geo_parity_cohort_binding_mismatch"):
        _validate_geo_binding(geo, cohort, rows)


@pytest.mark.parametrize(
    "geo,match",
    [
        (
            {
                "status": "FAIL",
                "base34_full_mapping_parity": "PASS",
                "feature_pipeline_parity": "YES",
            },
            "full_geo_parity_not_pass",
        ),
        (
            {
                "status": "PASS",
                "base34_full_mapping_parity": "FAIL",
                "feature_pipeline_parity": "YES",
            },
            "base34_full_mapping_parity_not_pass",
        ),
        (
            {
                "status": "PASS",
                "base34_full_mapping_parity": "PASS",
                "feature_pipeline_parity": "NO",
            },
            "feature_pipeline_parity_not_pass",
        ),
    ],
)
def test_geo_gate_requires_every_claim(geo, match):
    with pytest.raises(ValueError, match=match):
        _validate_geo_parity_claims(geo)
