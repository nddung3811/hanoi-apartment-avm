import math

import numpy as np
import pytest

from avm.modeling.adaptive_comparables_v6 import (
    build_query_feature_v6,
    t00_reference_log_map_v6,
)
from scripts.prepare_data_v2_comparable_v6 import (
    _validate_reference_matrix,
    _validate_reference_units,
)


def _row(identifier, price):
    return {
        "observation_id": identifier,
        "source_listing_id": f"listing-{identifier}",
        "property_cluster_id": f"cluster-{identifier}",
        "asking_price_vnd": price,
        "area_m2": 50.0,
        "bedrooms": 2,
        "bathrooms": 1,
        "city": "Hanoi",
        "district": "Ba Dinh",
        "project_id": "project-a",
    }


def _mixed_34_matrix(reference_log):
    """A raw T00 row in current logical order, including category/missing values."""
    return [[
        3.9, 2, 1, np.nan, reference_log, np.nan, np.nan,
        np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
        np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
        np.nan, 0, "UNKNOWN", "Hanoi", np.nan, "UNKNOWN", "UNKNOWN",
        "UNKNOWN", "UNKNOWN", "UNKNOWN", "project-a", "UNKNOWN", "UNKNOWN",
    ]]


def test_raw_t00_reference_is_logged_once_and_rejects_invalid_units():
    raw = 50_000_000.0
    logged = t00_reference_log_map_v6({"q": raw})
    assert logged["q"] == pytest.approx(math.log(raw))
    with pytest.raises(ValueError, match="positive_finite"):
        t00_reference_log_map_v6({"q": 0})


def test_exact_ppsqm_match_produces_plausible_near_zero_log_premium():
    ppsqm = 50_000_000.0
    donors = [_row(f"d{i}", ppsqm * 50.0) for i in range(8)]
    query = _row("q", 1.0)
    raw_t00_reference = ppsqm
    reference_log = t00_reference_log_map_v6({"q": raw_t00_reference})["q"]

    feature = build_query_feature_v6(
        query, donors, t00_reference_log_ppsqm=reference_log
    )

    assert feature["comparable_premium_log_ppsqm"] == pytest.approx(0.0, abs=1e-12)


def test_reference_slot_and_premium_are_dimensionally_aligned_for_each_row():
    raw_reference = 50_000_000.0
    reference_log = math.log(raw_reference)
    comparable_log = math.log(52_000_000.0)
    ids = ["q"]
    feature = {
        "observation_id": "q",
        "comparable_log_ppsqm": comparable_log,
        "comparable_premium_log_ppsqm": comparable_log - reference_log,
        "t00_reference_log_ppsqm": reference_log,
    }

    _validate_reference_units(
        ids=ids,
        base_matrix=_mixed_34_matrix(reference_log),
        reference_rows={"q": {"reference_ppsqm": raw_reference}},
        features=[feature],
        feature_contract_order=(
            "area_log",
            "bedrooms",
            "bathrooms",
            "project_cluster_count_log1p",
            "reference_ppsqm_log",
        ),
        allowed_log_price_min=math.log(40_000_000.0),
        allowed_log_price_max=math.log(60_000_000.0),
    )

    bad_feature = {**feature, "t00_reference_log_ppsqm": raw_reference}
    with pytest.raises(ValueError, match="feature_reference_log_mismatch"):
        _validate_reference_units(
            ids=ids,
            base_matrix=_mixed_34_matrix(reference_log),
            reference_rows={"q": {"reference_ppsqm": raw_reference}},
            features=[bad_feature],
            feature_contract_order=(
                "area_log",
                "bedrooms",
                "bathrooms",
                "project_cluster_count_log1p",
                "reference_ppsqm_log",
            ),
            allowed_log_price_min=math.log(40_000_000.0),
            allowed_log_price_max=math.log(60_000_000.0),
        )


def test_reference_input_to_feature_uses_exact_saved_baseline_column_value():
    raw_reference = 50_000_000.0
    saved_column_value = math.log(raw_reference) + 4e-13
    logged = _validate_reference_matrix(
        ids=["q"],
        base_matrix=_mixed_34_matrix(saved_column_value),
        reference_rows={"q": {"reference_ppsqm": raw_reference}},
        feature_contract_order=(
            "area_log",
            "bedrooms",
            "bathrooms",
            "project_cluster_count_log1p",
            "reference_ppsqm_log",
        ),
    )
    assert logged["q"] == saved_column_value
