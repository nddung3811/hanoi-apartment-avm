from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from avm.modeling.blended_u1 import BlendedU1Predictor


def test_selected_blend_roundtrips_with_native_categories(tmp_path):
    import joblib

    from avm.modeling.structural_u1 import fit_structural
    from tests.test_structural_u1 import sample

    contract, features, rows = sample()
    names = ["u1_baseline", "cat_absolute_total"]
    models = [fit_structural(name, contract, features, rows) for name in names]
    model = BlendedU1Predictor(models, [0.75, 0.25], [list(features.columns)] * 2)
    query = features.iloc[:3].copy()
    query["project_id"] = "NEW_PROJECT"
    expected = model.predict(query)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(query), expected)


def test_blend_uses_member_schemas_and_unit_price_weights():
    first = SimpleNamespace(predict=lambda frame: frame.a.to_numpy())
    second = SimpleNamespace(predict=lambda frame: frame.b.to_numpy())
    model = BlendedU1Predictor([first, second], [0.75, 0.25], [["a"], ["b"]])
    np.testing.assert_allclose(
        model.predict(pd.DataFrame({"a": [2.0, 4.0], "b": [6.0, 8.0]})), [3.0, 5.0]
    )


@pytest.mark.parametrize("weights", [[0.5, 0.6], [-0.1, 1.1], [float("nan"), 0.0]])
def test_blend_rejects_invalid_weights(weights):
    with pytest.raises(ValueError, match="convex"):
        BlendedU1Predictor([None, None], weights, [["a"], ["b"]])
