import numpy as np
import pandas as pd
import pytest

from avm.modeling.structural_u1 import CANDIDATES, NativeU1Features, fit_structural
from scripts.run_apartment_pipeline_update import contract
from scripts.run_u1_structural_review import segment_metrics


def sample():
    c = contract()
    features = pd.DataFrame(
        np.ones((60, len(c.logical_order)), dtype=object), columns=c.logical_order
    )
    features.loc[:, list(c.categorical_columns)] = "UNKNOWN"
    features["city"] = "CITY"
    features["district"] = "DISTRICT"
    features["project_id"] = "PROJECT"
    features["reference_fallback_level"] = "project"
    features["area_log"] = np.log(np.arange(60) + 40.0)
    features["reference_ppsqm_log"] = np.log(80e6)
    features["bedrooms"] = 2.0
    features["bathrooms"] = 1.0
    rows = [
        {
            "property_cluster_id": str(i),
            "area_m2": i + 40.0,
            "asking_price_vnd": (i + 40.0) * (80e6 + (i % 3) * 1e6),
        }
        for i in range(60)
    ]
    return c, features, rows


def test_native_features_keep_missingness_and_fit_only_categories():
    c, features, rows = sample()
    builder = NativeU1Features(c).fit(
        features, [r["property_cluster_id"] for r in rows]
    )
    query = features.iloc[:2].copy()
    query["project_id"] = "UNSEEN"
    query["bedrooms"] = np.nan
    result = builder.transform(query, category_dtype=True)
    assert result.project_id.isna().all()
    assert (result.room_missing_count == 1).all()
    assert "UNSEEN" not in builder.categories["project_id"]
    assert all(dtype != object for dtype in result.dtypes)
    with pytest.raises(ValueError, match="feature_order_or_target_column"):
        builder.transform(query.assign(asking_price_vnd=1))


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_structural_candidates_support_normal_prediction_entrypoint(candidate):
    c, features, rows = sample()
    model = fit_structural(candidate, c, features, rows)
    query = features.iloc[:3].copy()
    query["project_id"] = "UNSEEN"
    prediction = model.predict(query)
    assert prediction.shape == (3,)
    assert np.isfinite(prediction).all() and (prediction > 0).all()


def test_segment_errors_sum_to_whole_cohort():
    rows = [
        {"asking_price_vnd": 1e9, "area_m2": 50},
        {"asking_price_vnd": 25e9, "area_m2": 100},
    ]
    segments = segment_metrics(rows, [18e6, 240e6])
    assert sum(row["n"] for row in segments) == 2
    assert sum(row["absolute_error_sum"] for row in segments) == pytest.approx(1.1e9)
