from avm.modeling.snapshot_cohort import build_snapshot_cohort
from scripts.audit_avm_snapshot_eda import snapshot_eda
from tests.test_snapshot_ab import _rows


def test_snapshot_eda_uses_fixed_cohort_without_temporal_split():
    rows = _rows()
    cohort = build_snapshot_cohort(rows)
    result = snapshot_eda(rows, cohort)
    assert result["rows"] == len(rows)
    assert "temporal_split_by_city" not in result
    input_ids = {str(row["observation_id"]) for row in rows}
    b_partition_ids = {
        row_id
        for partition in cohort["partitions"].values()
        for row_id in partition["b_ids"]
    }
    assert b_partition_ids == input_ids
    assert sum(
        result["split_drift"]["B_missing_allowed"]["sizes"].values()
    ) == cohort["eligible_rows"]
    assert result["split_drift"]["A_complete"]["sizes"]["test"] == len(
        cohort["common_test_ids"]
    )
    assert (
        result["split_drift"]["B_missing_allowed"]["test_vs_train"]["price_vnd"][
            "holdout_to_train_ratio"
        ]
        > 0
    )
