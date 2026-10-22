import numpy as np
import pytest

from scripts.prepare_data_v2_m0_noref_v1 import _validate_scope_cardinality


def test_scope_cardinality_accepts_repeated_query_cluster_per_row():
    _validate_scope_cardinality(
        fit_ids=["fit-a", "fit-b"],
        query_ids=["query-a", "query-b", "query-c"],
        query_cluster_ids=["cluster-1", "cluster-1", "cluster-2"],
        fit_matrix=np.zeros((2, 34), dtype=object),
        query_matrix=np.zeros((3, 34), dtype=object),
        raw_feature_count=34,
        fold_id=0,
    )


@pytest.mark.parametrize(
    ("fit_ids", "query_ids", "query_clusters", "fit_shape", "query_shape", "error"),
    [
        (["a", "a"], ["q"], ["c"], (2, 34), (1, 34), "duplicate_ids"),
        (["a"], ["q"], ["c"], (2, 34), (1, 34), "raw_matrix_id_cardinality"),
        (["a"], ["q"], [], (1, 34), (1, 34), "query_cluster_id_cardinality"),
        (["a"], ["q"], ["c"], (1, 33), (1, 34), "raw_matrix_id_cardinality"),
    ],
)
def test_scope_cardinality_rejects_misaligned_saved_scopes(
    fit_ids, query_ids, query_clusters, fit_shape, query_shape, error
):
    with pytest.raises(ValueError, match=error):
        _validate_scope_cardinality(
            fit_ids=fit_ids,
            query_ids=query_ids,
            query_cluster_ids=query_clusters,
            fit_matrix=np.zeros(fit_shape, dtype=object),
            query_matrix=np.zeros(query_shape, dtype=object),
            raw_feature_count=34,
            fold_id=0,
        )
