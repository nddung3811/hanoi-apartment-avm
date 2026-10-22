from __future__ import annotations

import numpy as np

from avm.modeling import luna_23_catboost_recovered_f2 as task23


def test_catboost_config_is_fixed_and_single_threaded() -> None:
    config = task23.CATBOOST_CONFIG
    assert config["iterations"] == 500
    assert config["depth"] == 6
    assert config["learning_rate"] == 0.05
    assert config["l2_leaf_reg"] == 3.0
    assert config["random_seed"] == 42
    assert config["thread_count"] == 1
    assert config["boosting_type"] == "Ordered"
    assert config["bootstrap_type"] == "No"
    assert config["allow_writing_files"] is False


def test_preprocessor_fits_medians_and_keeps_categories_as_strings() -> None:
    numeric, categorical = task23.snapshot_features_v3._feature_columns(task23.F2_FEATURE_SET)
    numeric_count, categorical_count = len(numeric), len(categorical)
    width = numeric_count + 1 + categorical_count
    fit = np.full((2, width), None, dtype=object)
    query = np.full((1, width), None, dtype=object)
    fit[0, 0], fit[0, 1], fit[0, numeric_count], fit[0, numeric_count + 1] = 1.0, np.nan, 0.0, "A"
    fit[1, 0], fit[1, 1], fit[1, numeric_count] = 3.0, 5.0, 1.0
    query[0, 1], query[0, numeric_count], query[0, numeric_count + 1] = 7.0, 0.0, "NEW"
    fit_matrix, query_matrix, audit = task23.fit_preprocessor(fit, query, numeric_count=numeric_count, categorical_count=categorical_count)
    assert fit_matrix[0, 0] == 1.0
    assert fit_matrix[0, 1] == 5.0
    assert fit_matrix[0, numeric_count] == 0.0
    assert fit_matrix[0, numeric_count + 1] == 1.0
    assert fit_matrix[0, 2 * numeric_count] == 0.0
    assert query_matrix[0, 0] == 2.0
    assert query_matrix[0, 1] == 7.0
    assert query_matrix[0, numeric_count] == 1.0
    assert query_matrix[0, numeric_count + 1] == 0.0
    assert query_matrix[0, 2 * numeric_count] == 0.0
    assert query_matrix[0, 2 * numeric_count + 1] == "NEW"
    assert fit_matrix[1, 2 * numeric_count + 1] == "UNKNOWN"
    assert audit["cat_feature_indices"][0] == 2 * numeric_count + 1


def test_matrix_hash_is_deterministic() -> None:
    matrix = np.asarray([[1.0, "A"], [2.0, "UNKNOWN"]], dtype=object)
    assert task23.matrix_hash(matrix) == task23.matrix_hash(matrix.copy())


def test_config_policy_disables_validation_selection() -> None:
    assert task23.CATBOOST_CONFIG["use_best_model"] is False
