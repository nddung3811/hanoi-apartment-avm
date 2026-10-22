import numpy as np
from scipy import sparse

from scripts.run_data_v2_comparable_v7_compat import same_encoded_numeric


def test_object_numeric_encoded_prefix_matches_float_with_nan():
    baseline = np.asarray([[1.25, np.nan, 0.0], [2.5, 3.0, 1.0]])
    mixed = baseline.astype(object)
    assert same_encoded_numeric(mixed, baseline)
    mixed[1, 0] = 2.5000001
    assert not same_encoded_numeric(mixed, baseline)


def test_sparse_encoded_prefix_is_compared_as_dense_numeric():
    baseline = np.asarray([[1.0, 0.0], [0.0, np.nan]])
    assert same_encoded_numeric(sparse.csr_matrix(baseline), baseline)
    changed = baseline.copy()
    changed[1, 0] = 4.0
    assert not same_encoded_numeric(sparse.csr_matrix(changed), baseline)
