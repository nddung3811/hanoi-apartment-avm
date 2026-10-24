import numpy as np
import pytest

from avm.modeling.comparable_u1 import ComparableU1Features, fit_comparable
from scripts.run_data_v2_donor_profile_block_7023_v2 import PROFILE_NAMES
from tests.test_structural_u1 import sample


def profile_sample():
    contract, features, rows = sample()
    for name in PROFILE_NAMES:
        features[name] = "project" if name == "selected_parent_fallback_tier" else 1.0
    return contract, features, rows


def test_comparable_builder_preserves_explicit_schema_and_missing_profile():
    contract, features, rows = profile_sample()
    features["effective_selected_donor_n"] = np.nan
    builder = ComparableU1Features(contract.logical_order).fit(
        features, cluster_ids=[row["property_cluster_id"] for row in rows]
    )
    result = builder.transform(features)
    assert result.shape[1] == 57
    assert result.effective_selected_donor_n.isna().all()
    with pytest.raises(ValueError, match="schema"):
        builder.transform(features.assign(asking_price_vnd=1))


@pytest.mark.parametrize(
    "candidate", ["profile_log_unit", "profile_reference_residual"]
)
def test_profile_pipeline_handles_missing_profile_fields(candidate):
    contract, features, rows = profile_sample()
    features["weighted_mean_selected_donor_bathrooms"] = np.nan
    model = fit_comparable(candidate, contract, features, rows)
    prediction = model.predict(features.iloc[:3])
    assert prediction.shape == (3,)
    assert np.isfinite(prediction).all() and (prediction > 0).all()
