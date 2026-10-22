from __future__ import annotations

from copy import deepcopy

import pytest

from avm.diagnostics.phase3a_furniture_analysis import (
    analyze_paired_furniture_oof,
    validate_paired_oof,
)


def _arms() -> tuple[list[dict], list[dict]]:
    control: list[dict] = []
    candidate: list[dict] = []
    for fold in range(5):
        for cluster_no in range(2):
            cluster = f"cluster-{fold}-{cluster_no}"
            for row_no in range(2):
                target = 100.0 + fold * 10 + cluster_no * 3 + row_no
                base = {
                    "observation_id": f"obs-{fold}-{cluster_no}-{row_no}",
                    "property_cluster_id": cluster,
                    "fold": fold,
                    "target_vnd": target,
                    "city": "Hanoi" if fold % 2 == 0 else "Da Nang",
                    "district": "D1",
                    "project_id": f"project-{cluster_no}",
                    "area_m2": 50.0 + row_no,
                    "bedrooms": 2,
                    "reference_ppsqm": 5_000_000.0 + fold,
                    "R_vnd": (5_000_000.0 + fold) * 80.0,
                    "fallback_level": "project",
                    "support_cluster_count": 2,
                    "allowed_donor_cluster_count": 2,
                    "reference_donor_cluster_ids_sha256": f"donors-{fold}-{cluster_no}",
                    "query_cluster_excluded": True,
                    "donor_overlap_count": 0,
                }
                control.append({**base, "prediction_vnd": target * 1.10})
                categories = [
                    "fully_furnished",
                    "basic_furnishing",
                    "unfurnished",
                    "furnished_unspecified",
                    "UNKNOWN",
                ]
                candidate.append(
                    {
                        **base,
                        "prediction_vnd": target * 1.05,
                        "listing_furniture": categories[
                            (fold + cluster_no + row_no) % 5
                        ],
                        "project_cluster_count_log1p": 1.0986122886681098,
                        "reference_support_cluster_count": 2,
                        "source": "batdongsan",
                    }
                )
    return control, candidate


def test_paired_oof_metrics_and_cluster_bootstrap_are_repeatable() -> None:
    control, candidate = _arms()
    first = analyze_paired_furniture_oof(
        control, candidate, expected_observations=20, n_resamples=100, seed=19
    )
    second = analyze_paired_furniture_oof(
        control, candidate, expected_observations=20, n_resamples=100, seed=19
    )

    assert first == second
    assert first["n_observations"] == 20
    assert first["n_property_clusters"] == 10
    assert first["mape_delta_percentage_points"] == pytest.approx(-5.0)
    assert first["delta_candidate_minus_control"]["mae_vnd"] < 0
    assert first["candidate"]["r2"] > first["control"]["r2"]
    assert first["fold_direction_consistency"]["mape_candidate_better_folds"] == 5
    assert first["furniture_subgroups"]["observed"]["n_observations"] == 16
    assert first["furniture_subgroups"]["UNKNOWN"]["n_observations"] == 4
    assert first["composition"]["source"]["batdongsan"]["n_observations"] == 20
    assert (
        first["composition"]["source"]["between_source_comparison_estimable"] is False
    )
    assert "reference donor support" not in first["composition"][
        "project_support_from_T00_project_cluster_count"
    ].get("status", "")
    assert sum(first["residual_diagnostics"]["fractions"].values()) == pytest.approx(
        1.0
    )
    bootstrap = first["paired_cluster_bootstrap"]
    assert bootstrap["n_property_clusters"] == 10
    assert bootstrap["n_resamples"] == 100
    assert bootstrap["seed"] == 19
    assert bootstrap["metrics"]["mape_fraction"]["reported_unit"] == "percentage_points"
    assert bootstrap["metrics"]["mae_vnd"]["reported_unit"] == "VND"
    assert first["statistical_significance_claim"] == "not made"


def test_paired_oof_fails_closed_on_id_cluster_fold_or_target_mismatch() -> None:
    control, candidate = _arms()
    with pytest.raises(ValueError, match="paired_oof_row_count_mismatch"):
        validate_paired_oof(control[:-1], candidate[:-1], expected_observations=20)

    changed = deepcopy(candidate)
    changed[0]["observation_id"] = "different-id"
    with pytest.raises(ValueError, match="paired_oof_observation_id_set_mismatch"):
        validate_paired_oof(control, changed, expected_observations=20)

    changed = deepcopy(candidate)
    changed[0]["property_cluster_id"] = "other-cluster"
    with pytest.raises(ValueError, match="paired_oof_property_cluster_id_mismatch"):
        validate_paired_oof(control, changed, expected_observations=20)

    changed = deepcopy(candidate)
    changed[0]["target_vnd"] += 1
    with pytest.raises(ValueError, match="paired_oof_target_vnd_mismatch"):
        validate_paired_oof(control, changed, expected_observations=20)

    changed = deepcopy(candidate)
    changed[0]["reference_donor_cluster_ids_sha256"] = "different-donors"
    with pytest.raises(
        ValueError, match="paired_oof_reference_donor_cluster_ids_sha256_mismatch"
    ):
        validate_paired_oof(control, changed, expected_observations=20)

    changed = deepcopy(candidate)
    changed[0]["donor_overlap_count"] = 1
    with pytest.raises(ValueError, match="candidate_reference_donor_overlap"):
        validate_paired_oof(control, changed, expected_observations=20)


def test_cluster_cannot_span_outer_folds() -> None:
    control, candidate = _arms()
    for arm in (control, candidate):
        arm[0]["property_cluster_id"] = "spanning"
        arm[4]["property_cluster_id"] = "spanning"
    with pytest.raises(ValueError, match="property_clusters_span_oof_folds"):
        validate_paired_oof(control, candidate, expected_observations=20)
