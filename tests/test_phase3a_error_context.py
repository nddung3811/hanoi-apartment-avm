from __future__ import annotations

import math

import pytest

from avm.diagnostics.phase3a_error_context import analyze_train_oof_error_context


def _paired() -> tuple[list[dict], list[dict], list[dict]]:
    control: list[dict] = []
    candidate: list[dict] = []
    fold_records: list[dict] = []
    categories = [
        "fully_furnished",
        "basic_furnishing",
        "unfurnished",
        "furnished_unspecified",
        "UNKNOWN",
    ]
    for fold in range(5):
        fold_records.append(
            {
                "fold": fold,
                "furniture_fit_counts": {
                    category: (
                        0
                        if fold == 4 and category == "basic_furnishing"
                        else 20
                    )
                    for category in categories
                },
            }
        )
        for cluster_no in range(2):
            cluster = f"cluster-{fold}-{cluster_no}"
            for row_no in range(2):
                index = (fold + cluster_no + row_no) % len(categories)
                furniture = categories[index]
                target = 100.0 + (fold * 4 + cluster_no * 2 + row_no)
                project_missing = fold == 0 and row_no == 0
                shared = {
                    "observation_id": f"obs-{fold}-{cluster_no}-{row_no}",
                    "property_cluster_id": cluster,
                    "fold": fold,
                    "target_vnd": target,
                    "city": "Hanoi" if fold % 2 == 0 else "Da Nang",
                    "district": None if fold == 0 else "D1",
                    "project_id": None if project_missing else f"project-{cluster_no}",
                    "area_m2": 50.0 + row_no,
                    "bedrooms": 2,
                    "reference_ppsqm": 5_000_000.0 + fold,
                    "support_cluster_count": 1 + cluster_no,
                    "allowed_donor_cluster_count": 10 + cluster_no,
                    "reference_donor_cluster_ids_sha256": f"donors-{fold}-{cluster_no}",
                    "query_cluster_excluded": True,
                    "donor_overlap_count": 0,
                }
                control.append(
                    {**shared, "prediction_vnd": target * (1.08 if row_no else 0.94)}
                )
                candidate.append(
                    {
                        **shared,
                        "prediction_vnd": target * (1.04 if row_no else 0.97),
                        "listing_furniture": furniture,
                        "project_cluster_count_log1p": math.log1p(
                            0 if project_missing else cluster_no + 1
                        ),
                    }
                )
    return control, candidate, fold_records


def test_error_context_separates_fold_safe_project_and_reference_support() -> None:
    control, candidate, folds = _paired()
    result = analyze_train_oof_error_context(
        control, candidate, folds, expected_observations=20
    )

    assert result["schema_version"] == "avm.phase3a-train-oof-error-context.v1"
    groups = result["error_group_summaries"]
    assert groups["district"]["MISSING"]["n_observations"] == 4
    assert groups["project_outer_fit_status"]["project_id_missing"][
        "n_observations"
    ] == 2
    assert groups["project_support_from_outer_fit"]["project_fit_clusters_0"][
        "n_observations"
    ] == 2
    assert "selected_reference_cell_clusters_1-2" in groups[
        "reference_selected_cell_support"
    ]
    assert "eligible_donor_pool_clusters_6+" in groups[
        "allowed_donor_pool_support"
    ]
    assert groups["furniture_seen_in_outer_fit"]["unseen"]["n_observations"] > 0
    assert result["tail_summary"]["candidate_tail_property_clusters"] > 0
    assert "not identify source" in result["error_source_limit"]
    assert result["significance_or_promotion_claim"] == "not made"


def test_error_context_requires_all_five_fold_fit_category_audits() -> None:
    control, candidate, folds = _paired()
    with pytest.raises(ValueError, match="expected_exact_five_fold_audits"):
        analyze_train_oof_error_context(
            control, candidate, folds[:-1], expected_observations=20
        )


def test_error_context_rejects_missing_fold_category_evidence() -> None:
    control, candidate, folds = _paired()
    folds[2].pop("furniture_fit_counts")
    with pytest.raises(ValueError, match="fold_fit_category_counts_missing:2"):
        analyze_train_oof_error_context(
            control, candidate, folds, expected_observations=20
        )
