from __future__ import annotations

from copy import deepcopy

import pytest

from avm.diagnostics.phase2_variability import (
    analyze_oof_variability,
    assess_frozen_model_determinism,
)


def _records() -> list[dict]:
    rows = []
    for fold in range(5):
        for cluster_index in range(2):
            cluster = f"cluster-{fold}-{cluster_index}"
            for row_index in range(2):
                target = 100.0 + fold * 10 + cluster_index * 4 + row_index
                rows.append(
                    {
                        "observation_id": f"obs-{fold}-{cluster_index}-{row_index}",
                        "property_cluster_id": cluster,
                        "fold": fold,
                        "city": "Hanoi" if fold % 2 == 0 else "Da Nang",
                        "fallback_level": "project" if cluster_index == 0 else "city",
                        "target_vnd": target,
                        "prediction_vnd": target * (1.0 + 0.01 * (fold + 1)),
                        "query_cluster_excluded": True,
                        "donor_overlap_count": 0,
                    }
                )
    return rows


def test_oof_variability_is_repeatable_and_reports_fixed_fold_and_group_scope() -> None:
    first = analyze_oof_variability(
        _records(), expected_observations=20, n_resamples=25, seed=7
    )
    second = analyze_oof_variability(
        _records(), expected_observations=20, n_resamples=25, seed=7
    )

    assert first == second
    assert first["overall"]["n_observations"] == 20
    assert first["fold_variability_interpretation"]["not_independent_experiments"]
    assert first["folds"]["0"]["n_observations"] == 4
    assert first["folds"]["0"]["n_property_clusters"] == 2
    assert first["folds"]["0"]["city_composition"] == {"Hanoi": {"n": 4, "share": 1.0}}
    assert first["folds"]["0"]["reference_fallback_composition"] == {
        "city": {"n": 2, "share": 0.5},
        "project": {"n": 2, "share": 0.5},
    }
    bootstrap = first["property_cluster_bootstrap"]
    assert (
        bootstrap["method"]
        == "property-cluster bootstrap with shared draws across metrics"
    )
    assert bootstrap["n_clusters"] == 10
    assert bootstrap["n_resamples"] == 25
    assert bootstrap["seed"] == 7
    assert set(bootstrap["metrics"]) == {
        "mae_vnd",
        "mape_fraction",
        "mdape_fraction",
        "p95_ape_fraction",
    }


def test_oof_variability_fails_closed_on_row_coverage_or_leakage() -> None:
    rows = _records()
    with pytest.raises(ValueError, match="oof_row_count_mismatch"):
        analyze_oof_variability(rows[:-1], expected_observations=20, n_resamples=2)

    leaked = deepcopy(rows)
    leaked[0]["query_cluster_excluded"] = False
    with pytest.raises(ValueError, match="oof_query_cluster_exclusion_not_proven"):
        analyze_oof_variability(leaked, expected_observations=20, n_resamples=2)

    leaked[0]["query_cluster_excluded"] = True
    leaked[0]["donor_overlap_count"] = 1
    with pytest.raises(ValueError, match="oof_reference_donor_overlap"):
        analyze_oof_variability(leaked, expected_observations=20, n_resamples=2)


def test_oof_variability_rejects_clusters_crossing_folds() -> None:
    rows = _records()
    rows[0]["property_cluster_id"] = "cluster-cross-fold"
    rows[4]["property_cluster_id"] = "cluster-cross-fold"
    with pytest.raises(ValueError, match="property_clusters_span_oof_folds"):
        analyze_oof_variability(rows, expected_observations=20, n_resamples=2)


def test_frozen_deterministic_config_does_not_claim_measured_zero_variance() -> None:
    assessment = assess_frozen_model_determinism(
        {
            "random_state": 42,
            "n_jobs": 1,
            "deterministic": True,
            "force_col_wise": True,
            "subsample": 1.0,
            "subsample_freq": 0,
            "colsample_bytree": 1.0,
        }
    )
    assert assessment["status"] == "deterministic_by_frozen_configuration"
    assert "not_estimated" in assessment["empirical_seed_variability"]
    with pytest.raises(ValueError, match="frozen_determinism_contract"):
        assess_frozen_model_determinism({"random_state": 42})
