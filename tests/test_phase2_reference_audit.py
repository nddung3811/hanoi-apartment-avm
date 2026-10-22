from __future__ import annotations

import math

from avm.diagnostics.phase2_reference import reference_dependence_tables


def test_reference_correction_categories_partition_rows_and_quality_boundary() -> None:
    rows = [
        {
            "observation_id": "better",
            "property_cluster_id": "c1",
            "R_vnd": 80.0,
            "prediction_vnd": 95.0,
            "target_vnd": 100.0,
            "support_cluster_count": 1,
        },
        {
            "observation_id": "worse",
            "property_cluster_id": "c2",
            "R_vnd": 100.0,
            "prediction_vnd": 106.0,
            "target_vnd": 100.0,
            "support_cluster_count": 1,
        },
        {
            "observation_id": "tie",
            "property_cluster_id": "c3",
            "R_vnd": 100.0,
            "prediction_vnd": 100.0,
            "target_vnd": 100.0,
            "support_cluster_count": 1,
        },
        {
            "observation_id": "exact-five-percent",
            "property_cluster_id": "c4",
            "R_vnd": 95.0,
            "prediction_vnd": 100.0,
            "target_vnd": 100.0,
            "support_cluster_count": 1,
        },
    ]
    result = reference_dependence_tables(rows)

    assert result["overall"]["improvement_rate_pct"] == 50
    assert result["overall"]["worsening_rate_pct"] == 25
    assert result["overall"]["unchanged_reference_rate_pct"] == 25
    assert result["correction_flags"]["corrects_toward_target"]["n"] == 2
    assert result["reference_quality_bins"]["<5%"]["n"] == 2
    assert result["reference_quality_bins"]["5-10%"]["n"] == 1


def test_reference_error_decomposition_uses_log_ratio() -> None:
    row = {
        "observation_id": "x",
        "property_cluster_id": "c",
        "R_vnd": 80.0,
        "prediction_vnd": 100.0,
        "target_vnd": 100.0,
        "support_cluster_count": 1,
    }
    result = reference_dependence_tables([row])
    assert abs(row["log_adjustment"] - math.log(1.25)) < 1e-12
    assert row["corrects_toward_target"] is True
    assert row["crosses_target"] is False
    assert result["overall"]["mean_delta_ape_pp"] == -20.0
