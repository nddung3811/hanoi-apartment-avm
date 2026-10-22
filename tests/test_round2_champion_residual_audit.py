from __future__ import annotations

from avm.diagnostics.round2_champion_residual_audit import (
    error_concentration,
    grouped_error_tables,
    project_novelty,
    quantile_band,
)


def _rows() -> list[dict[str, object]]:
    return [
        {
            "observation_id": "a",
            "property_cluster_id": "c1",
            "target_vnd": 100.0,
            "prediction_vnd": 110.0,
            "any_categorical_ohe_unseen": False,
            "price_quintile": "q1",
        },
        {
            "observation_id": "b",
            "property_cluster_id": "c2",
            "target_vnd": 200.0,
            "prediction_vnd": 160.0,
            "any_categorical_ohe_unseen": True,
            "price_quintile": "q2",
        },
        {
            "observation_id": "c",
            "property_cluster_id": "c2",
            "target_vnd": 300.0,
            "prediction_vnd": 330.0,
            "any_categorical_ohe_unseen": False,
            "price_quintile": "q3",
        },
    ]


def test_boolean_group_values_keep_false_separate_from_missing() -> None:
    tables = grouped_error_tables(_rows(), group_fields=("any_categorical_ohe_unseen",))

    assert set(tables["any_categorical_ohe_unseen"]) == {"False", "True"}
    assert tables["any_categorical_ohe_unseen"]["False"]["n_observations"] == 2


def test_group_summaries_report_all_ten_metrics_and_error_contributions() -> None:
    tables = grouped_error_tables(_rows(), group_fields=("price_quintile",))
    group = tables["price_quintile"]["q1"]

    assert {
        "mape_fraction",
        "mdape_fraction",
        "mae_vnd",
        "rmse_vnd",
        "p90_ape_fraction",
        "p95_ape_fraction",
        "within_10_fraction",
        "within_20_fraction",
        "signed_percentage_bias",
        "r2",
    } <= group.keys()
    assert group["mean_absolute_error_contribution_share"] > 0


def test_project_novelty_separates_missing_known_zero_and_supported() -> None:
    assert project_novelty({"project_id": None, "project_cluster_count": 0}) == (
        "missing_project_id"
    )
    assert project_novelty({"project_id": "known", "project_cluster_count": 0}) == (
        "known_project_zero_outer_fit_support"
    )
    assert project_novelty({"project_id": "known", "project_cluster_count": 3}) == (
        "known_project_supported_in_outer_fit"
    )


def test_quantile_band_uses_pinned_inclusive_upper_edges() -> None:
    assert quantile_band(2.0, [2.0, 4.0], "price") == "price_q1"
    assert quantile_band(2.1, [2.0, 4.0], "price") == "price_q2"
    assert quantile_band(None, [2.0, 4.0], "price") == "price_missing"


def test_error_concentration_ranks_rows_and_clusters_by_total_absolute_error() -> None:
    result = error_concentration(_rows(), top_n=2)

    assert [row["observation_id"] for row in result["top_rows_by_absolute_error"]] == [
        "b",
        "c",
    ]
    assert [
        row["property_cluster_id"] for row in result["top_clusters_by_absolute_error"]
    ] == ["c2", "c1"]
