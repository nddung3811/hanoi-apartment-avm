"""Augment U1 with the existing, strictly fit-only comparable donor profile."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from avm.modeling.structural_u1 import BASE_CONFIG, StructuralU1Predictor
from avm.modeling.unit_price_features import UnitPriceFeatureBuilder, UnitPricePredictor
from scripts.run_data_v2_donor_profile_block_7023_v2 import (
    PROFILE_NAMES,
    PROFILE_NUMERIC_NAMES,
)
from scripts.run_ppsqm_feature_models import build_pipeline


class ComparableU1Features(TransformerMixin, BaseEstimator):
    def __init__(self, logical_order):
        self.logical_order = logical_order

    def _base(self, features):
        if tuple(features.columns) != tuple(self.logical_order) + tuple(PROFILE_NAMES):
            raise ValueError(
                "Comparable U1 input schema differs from the frozen feature order"
            )
        return features.loc[:, list(self.logical_order)]

    def fit(self, features, y=None, *, cluster_ids=None):
        self.builder_ = UnitPriceFeatureBuilder(
            self.logical_order, "U1_rooms_attributes"
        )
        self.builder_.fit(self._base(features), cluster_ids=cluster_ids)
        return self

    def transform(self, features):
        result = self.builder_.transform(self._base(features))
        for name in PROFILE_NAMES:
            result[name] = features[name].to_numpy()
        return result


def fit_comparable(name, contract, features, rows):
    if name not in ("profile_log_unit", "profile_reference_residual"):
        raise ValueError("Unknown comparable profile candidate")
    pipeline = build_pipeline(
        "ExtraTreesRegressor", BASE_CONFIG, contract, "U1_rooms_attributes", 42
    )
    transforms = list(pipeline.named_steps["preprocessor"].transformers)
    transforms.extend(
        [
            (
                "donor_numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median",
                                add_indicator=True,
                                keep_empty_features=True,
                            ),
                        )
                    ]
                ),
                list(PROFILE_NUMERIC_NAMES),
            ),
            (
                "donor_category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["selected_parent_fallback_tier"],
            ),
        ]
    )
    pipeline.set_params(
        features=ComparableU1Features(contract.logical_order),
        preprocessor=ColumnTransformer(transforms, sparse_threshold=0),
    )
    target = np.log([row["asking_price_vnd"] / row["area_m2"] for row in rows])
    if name == "profile_reference_residual":
        target -= features.reference_ppsqm_log.to_numpy(dtype=float)
    pipeline.fit(
        features,
        target,
        features__cluster_ids=[row["property_cluster_id"] for row in rows],
    )
    if name == "profile_reference_residual":
        return StructuralU1Predictor(pipeline, None, "residual")
    return UnitPricePredictor(pipeline, tuple(features.columns))
