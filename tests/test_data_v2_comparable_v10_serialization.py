import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.run_data_v2_comparable_v10 import _install_fitted_preprocessor


def test_fitted_candidate_preprocessor_is_attached_and_replays(tmp_path):
    x = np.asarray([[1.0, 2.0], [2.0, np.nan], [4.0, 8.0], [5.0, 10.0]])
    y = np.asarray([1.0, 2.0, 4.0, 5.0])
    candidate = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler())]),
                [0, 1],
            )
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocess", ColumnTransformer([("old", StandardScaler(), [0, 1])])),
            ("model", LinearRegression()),
        ]
    )
    encoded = candidate.fit_transform(x)
    _install_fitted_preprocessor(pipeline, candidate)
    assert pipeline.named_steps["preprocess"] is candidate
    pipeline.named_steps["model"].fit(encoded, y)
    expected = pipeline.named_steps["model"].predict(candidate.transform(x))
    path = tmp_path / "pipeline.joblib"
    joblib.dump(pipeline, path)
    replay = joblib.load(path)
    assert np.array_equal(expected, replay.predict(x))
    assert replay.named_steps["preprocess"] is replay.steps[0][1]
