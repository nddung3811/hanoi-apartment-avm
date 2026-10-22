from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from avm.data.lineage import load_anchor
from avm.modeling.nested_blend_v1 import (
    arithmetic_blend,
    build_nested_inner_matrices,
    choose_inner_weight,
    grouped_inner_splits,
    identity_components,
)


def _rows(count: int = 50) -> list[dict]:
    rows = []
    for index in range(count):
        cluster = f"cluster-{index // 2}"
        listing = f"listing-{index // 2}"
        rows.append(
            {
                "observation_id": f"obs-{index:03d}",
                "source_listing_id": listing,
                "property_cluster_id": cluster,
                "asking_price_vnd": 2_000_000_000.0 + index * 1_000_000,
                "area_m2": 60.0 + index,
                "bedrooms": 2,
                "bathrooms": 1,
                "city": "Hanoi",
                "district": "Ba Dinh",
                "project_id": f"project-{index // 5}",
                "_geo_values": {},
                "area_basis": None,
                "listing_floor": None,
                "listing_furniture": None,
                "listing_legal_status_claim": None,
                "listing_house_orientation": None,
                "listing_balcony_orientation": None,
                "listing_building_tower": None,
            }
        )
    return rows


def test_identity_components_join_listings_and_clusters() -> None:
    rows = _rows(4)
    rows[0]["source_listing_id"] = "shared-listing"
    rows[2]["source_listing_id"] = "shared-listing"
    groups = identity_components(rows)
    assert groups[rows[0]["observation_id"]] == groups[rows[2]["observation_id"]]


def test_grouped_inner_splits_cover_rows_and_isolate_both_identities() -> None:
    rows = _rows()
    splits = grouped_inner_splits(rows)
    assert len(splits) == 5
    queries = []
    for fit, query in splits:
        assert not (
            {r["source_listing_id"] for r in fit}
            & {r["source_listing_id"] for r in query}
        )
        assert not (
            {r["property_cluster_id"] for r in fit}
            & {r["property_cluster_id"] for r in query}
        )
        queries.extend(r["observation_id"] for r in query)
    assert sorted(queries) == sorted(row["observation_id"] for row in rows)
    assert len(queries) == len(set(queries))


def test_inner_matrix_builder_rejects_query_target_before_feature_generation() -> None:
    rows = _rows()
    anchor = load_anchor(
        Path("configs/anchors/corrected_t00_20261010.toml"), repo_root=Path.cwd()
    )
    fit, query = rows[:40], [dict(rows[40])]
    query[0].pop("asking_price_vnd")
    fit_matrix, query_matrix, fit_m0, query_m0 = build_nested_inner_matrices(
        fit, query, anchor=anchor
    )
    assert fit_matrix.matrix.shape == (40, 34)
    assert query_matrix.matrix.shape == (1, 34)
    assert fit_m0.shape == (40, 30)
    assert query_m0.shape == (1, 30)
    poisoned_query = [dict(rows[40], asking_price_vnd=1.0)]
    with pytest.raises(ValueError, match="inner_query_target_present"):
        build_nested_inner_matrices(fit, poisoned_query, anchor=anchor)


def test_weight_grid_uses_mape_and_exact_ties_favor_mr() -> None:
    tied = choose_inner_weight([100, 200], [100, 200], [105, 190])
    assert tied["selected_mr_weight"] == 1.0
    m0_wins = choose_inner_weight([120, 220], [100, 200], [100, 200])
    assert m0_wins["selected_mr_weight"] == 0.0
    assert set(m0_wins["inner_mape_by_mr_weight"]) == {
        str(index / 10) for index in range(11)
    }


def test_arithmetic_blend_is_in_vnd_and_requires_valid_weight() -> None:
    result = arithmetic_blend([100.0, 300.0], [200.0, 100.0], mr_weight=0.25)
    assert np.array_equal(result, np.asarray([175.0, 150.0]))
    with pytest.raises(ValueError, match="weight_out_of_range"):
        arithmetic_blend([100.0], [200.0], mr_weight=1.1)
