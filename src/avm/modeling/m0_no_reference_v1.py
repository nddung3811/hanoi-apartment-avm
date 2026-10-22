"""Covariate-only M0 contract built from saved T00 raw matrices.

This module only selects columns and constructs a preprocessing template. It
does not fit a preprocessor or estimator and never rebuilds reference values.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer

from avm.modeling.features.contracts import FeatureContract
from avm.modeling.preprocessing import build_historical_preprocessor

M0_EXCLUDED_RAW_FEATURES_V1 = (
    "reference_ppsqm_log",
    "reference_support_clusters_log1p",
    "reference_fallback_level",
    "area_times_reference_price_log",
)
M0_BASE_RAW_WIDTH_V1 = 34
M0_RAW_WIDTH_V1 = 30


def m0_feature_contract_v1(base: FeatureContract) -> FeatureContract:
    """Return the exact 30-column T00 subset with all reference signals removed."""

    if len(base.logical_order) != M0_BASE_RAW_WIDTH_V1:
        raise ValueError("m0_v1_expected_t00_raw34_contract")
    if len(set(base.logical_order)) != len(base.logical_order):
        raise ValueError("m0_v1_duplicate_base_feature_name")
    if any(base.logical_order.count(name) != 1 for name in M0_EXCLUDED_RAW_FEATURES_V1):
        raise ValueError("m0_v1_reference_exclusion_set_mismatch")

    excluded = set(M0_EXCLUDED_RAW_FEATURES_V1)
    logical_order = tuple(name for name in base.logical_order if name not in excluded)
    numeric_columns = tuple(
        name for name in base.numeric_columns if name not in excluded
    )
    categorical_columns = tuple(
        name for name in base.categorical_columns if name not in excluded
    )
    expected_order = numeric_columns + ("district_missing",) + categorical_columns
    if logical_order != expected_order:
        raise ValueError("m0_v1_feature_order_contract_mismatch")
    if len(logical_order) != M0_RAW_WIDTH_V1:
        raise ValueError("m0_v1_expected_raw30_contract")
    if any("reference" in name.casefold() for name in logical_order):
        raise ValueError("m0_v1_reference_feature_retained")
    if any("comparable" in name.casefold() for name in logical_order):
        raise ValueError("m0_v1_comparable_feature_retained")

    return replace(
        base,
        logical_order=logical_order,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        encoded_width=None,
    )


def select_m0_raw_matrix_v1(base_matrix: Any, base: FeatureContract) -> np.ndarray:
    """Select retained columns by name without reconstructing or reading labels."""

    contract = m0_feature_contract_v1(base)
    original = np.asarray(base_matrix, dtype=object)
    if original.ndim != 2 or original.shape[1] != len(base.logical_order):
        raise ValueError("m0_v1_expected_raw34_matrix")
    indices = [base.logical_order.index(name) for name in contract.logical_order]
    selected = original[:, indices].copy()
    if selected.shape != (original.shape[0], M0_RAW_WIDTH_V1):
        raise ValueError("m0_v1_selected_matrix_shape_mismatch")
    return selected


def build_m0_preprocessor_v1(base: FeatureContract) -> ColumnTransformer:
    """Create the historical fit-scoped transform layout for the 30 M0 inputs."""

    return build_historical_preprocessor(m0_feature_contract_v1(base))


__all__ = [
    "M0_BASE_RAW_WIDTH_V1",
    "M0_EXCLUDED_RAW_FEATURES_V1",
    "M0_RAW_WIDTH_V1",
    "build_m0_preprocessor_v1",
    "m0_feature_contract_v1",
    "select_m0_raw_matrix_v1",
]
