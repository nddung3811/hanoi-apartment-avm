from __future__ import annotations

import copy

import pytest

from avm.diagnostics.phase3b_relative_iqr_analysis import (
    analyze_relative_iqr_oof,
    validate_relative_iqr_oof,
)


def _paired_rows(n: int = 25) -> tuple[list[dict], list[dict]]:
    control = []
    candidate = []
    for i in range(n):
        target = 2_000_000_000.0 + i * 10_000_000
        base = {
            "observation_id": f"obs-{i:03d}",
            "property_cluster_id": f"cluster-{i:03d}",
            "fold": i % 5,
            "target_vnd": target,
            "prediction_vnd": target * 1.02,
            "city": "Hanoi",
            "district": "Ba Dinh",
            "project_id": f"p{i % 3}",
            "area_m2": 55.0 + i,
            "bedrooms": 2,
            "reference_ppsqm": 40_000_000.0,
            "R_vnd": target,
            "fallback_level": "project",
            "support_cluster_count": 2,
            "allowed_donor_cluster_count": 2,
            "reference_donor_cluster_ids_sha256": f"donors-{i}",
            "query_cluster_excluded": True,
            "donor_overlap_count": 0,
        }
        trial = dict(base)
        trial["prediction_vnd"] = target * (1.01 if i % 2 else 1.03)
        trial.update(
            {
                "relative_donor_iqr": 0.4,
                "iqr_q25_ppsqm": 80.0,
                "iqr_q75_ppsqm": 120.0,
                "iqr_median_ppsqm": 100.0,
                "iqr_donor_count": 2,
                "iqr_selected_fallback_level": "project",
                "iqr_reference_ppsqm": 40_000_000.0,
                "iqr_reference_support_cluster_count": 2,
                "iqr_query_cluster_excluded": True,
                "iqr_donor_overlap_count": 0,
                "iqr_donor_cluster_ids_sha256": f"donors-{i}",
            }
        )
        control.append(base)
        candidate.append(trial)
    return control, candidate


def test_paired_relative_iqr_analysis_reports_metrics_and_context() -> None:
    control, candidate = _paired_rows()
    result = analyze_relative_iqr_oof(
        control,
        candidate,
        complexity_evidence={"status": "recorded"},
        expected_rows=25,
        n_resamples=25,
        seed=42,
    )
    assert result["n_observations"] == 25
    assert result["overall"]["control"]["mape_fraction"] == pytest.approx(0.02)
    assert result["paired_cluster_bootstrap"]["n_resamples"] == 25
    assert "support_cluster_count_phase2b_bins" in result["context_groups"]
    assert "reference_quality_bins_phase2b" in result["context_groups"]
    assert (
        result["relative_iqr_distribution"]["spearman_rho_vs_support_cluster_count"]
        is None
    )
    assert result["automatic_promotion_rule"] == "none"


def test_candidate_donor_hash_must_match_frozen_reference_row() -> None:
    control, candidate = _paired_rows()
    candidate[0]["iqr_donor_cluster_ids_sha256"] = "wrong"
    with pytest.raises(ValueError, match="outer_donor_hash_mismatch"):
        validate_relative_iqr_oof(control, candidate, expected_rows=25)


def test_paired_target_mutation_is_rejected() -> None:
    control, candidate = _paired_rows()
    changed = copy.deepcopy(candidate)
    changed[0]["target_vnd"] *= 1.1
    with pytest.raises(ValueError, match="pair_field_mismatch:target_vnd"):
        validate_relative_iqr_oof(control, changed, expected_rows=25)
