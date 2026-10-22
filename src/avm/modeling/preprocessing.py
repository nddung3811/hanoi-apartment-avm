"""Fit-scoped historical preprocessing; semantics mirror the locked T00 path."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling.features.contracts import FeatureContract


def build_historical_preprocessor(contract: FeatureContract) -> ColumnTransformer:
    numeric_indices = list(range(len(contract.numeric_columns)))
    categorical_indices = list(
        range(
            len(contract.numeric_columns) + 1,
            len(contract.numeric_columns) + 1 + len(contract.categorical_columns),
        )
    )
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_indices,
            ),
            ("numeric_missing", MissingIndicator(features="all"), numeric_indices),
            ("district_missing", "passthrough", [len(contract.numeric_columns)]),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value="UNKNOWN"),
                        ),
                        (
                            "one_hot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_indices,
            ),
        ],
        sparse_threshold=0,
    )


def fit_transform_scope(
    preprocessor: ColumnTransformer, fit_matrix: Any, query_matrix: Any
) -> tuple[Any, Any]:
    transformed_fit = preprocessor.fit_transform(fit_matrix)
    transformed_query = preprocessor.transform(query_matrix)
    return transformed_fit, transformed_query
