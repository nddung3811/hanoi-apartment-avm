from __future__ import annotations

import pytest

from avm.diagnostics.phase3a_feature_context import analyze_train_oof_feature_context
from avm.diagnostics.phase3a_single_feature_analysis import (
    analyze_single_feature_oof,
    validate_single_feature_oof,
)


def _rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    control: list[dict[str, object]] = []
    candidate: list[dict[str, object]] = []
    for index in range(10):
        fold = str(index // 2)
        cluster = f"cluster-{index}"
        shared = {
            "observation_id": f"obs-{index}",
            "property_cluster_id": cluster,
            "fold": fold,
            "target_vnd": 100.0,
            "city": "Hanoi",
            "district": "D1",
            "project_id": "P1",
            "area_m2": 50.0,
            "reference_ppsqm": 2.0,
            "allowed_donor_cluster_count": 20,
            "reference_donor_cluster_ids_sha256": f"donors-{index}",
            "support_cluster_count": 10,
            "query_cluster_excluded": True,
            "donor_overlap_count": 0,
        }
        control.append({**shared, "prediction_vnd": 110.0})
        candidate.append(
            {
                **shared,
                "prediction_vnd": 109.0,
                "orientation": "UNKNOWN" if index % 2 else "north",
            }
        )
    return control, candidate


def test_single_feature_analyzer_pairs_oof_and_reports_unknown_and_categories() -> None:
    control, candidate = _rows()
    result = analyze_single_feature_oof(
        control,
        candidate,
        feature_key="orientation",
        allowed_categories={"north", "south"},
        category_fit_counts_by_fold={
            str(fold): {"north": 2, "UNKNOWN": 2} for fold in range(5)
        },
        complexity_evidence={"encoded_feature_count_by_fold": [2] * 5},
        expected_observations=10,
        n_resamples=20,
        seed=42,
    )

    assert result["overall"]["n_observations"] == 10
    assert result["category_groups"]["UNKNOWN"]["n_observations"] == 5
    assert result["category_groups"]["north"]["n_observations"] == 5
    assert result["categories_absent_from_oof"] == ["south"]
    assert result["fold_mape_direction"] == {
        "better": 5,
        "worse": 0,
        "tied": 0,
        "interpretation": (
            "descriptive only; fixed folds are not independent experiments"
        ),
    }


def test_single_feature_pairing_rejects_scope_and_category_changes() -> None:
    control, candidate = _rows()
    changed_scope = [dict(row) for row in candidate]
    changed_scope[0]["property_cluster_id"] = "other"
    with pytest.raises(ValueError, match="pair_mismatch:property_cluster_id"):
        validate_single_feature_oof(
            control,
            changed_scope,
            feature_key="orientation",
            allowed_categories={"north", "south"},
            expected_observations=10,
        )

    changed_category = [dict(row) for row in candidate]
    changed_category[0]["orientation"] = "northeast-ish"
    with pytest.raises(ValueError, match="unadjudicated_single_feature_category"):
        validate_single_feature_oof(
            control,
            changed_category,
            feature_key="orientation",
            allowed_categories={"north", "south"},
            expected_observations=10,
        )

    missing_feature = [dict(row) for row in candidate]
    missing_feature[0].pop("orientation")
    with pytest.raises(ValueError, match="candidate_feature_field_missing"):
        validate_single_feature_oof(
            control,
            missing_feature,
            feature_key="orientation",
            allowed_categories={"north", "south"},
            expected_observations=10,
        )

    null_feature = [dict(row) for row in candidate]
    null_feature[0]["orientation"] = None
    with pytest.raises(ValueError, match="candidate_feature_value_invalid"):
        validate_single_feature_oof(
            control,
            null_feature,
            feature_key="orientation",
            allowed_categories={"north", "south"},
            expected_observations=10,
        )


def test_generic_feature_context_reports_outer_fit_and_support_groups() -> None:
    control, candidate = _rows()
    for row in control + candidate:
        row["project_cluster_count_log1p"] = 1.0986122886681098
        row["fallback_level"] = "project"
        row["bedrooms"] = 2
    context = analyze_train_oof_feature_context(
        control,
        candidate,
        feature_key="orientation",
        allowed_categories={"north", "south"},
        category_fit_counts_by_fold={
            str(fold): {"north": 2, "UNKNOWN": 2} for fold in range(5)
        },
        expected_observations=10,
    )

    assert context["n_observations"] == 10
    assert "orientation_seen_in_outer_fit" in context["error_group_summaries"]
    assert "reference_selected_cell_support" in context["error_group_summaries"]
    assert "allowed_donor_pool_support" in context["error_group_summaries"]
    assert "project_support_from_outer_fit" in context["error_group_summaries"]
    assert context["paired_residual_delta"]["improved_rows"] == 10
