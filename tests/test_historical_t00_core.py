from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from avm.data.lineage import AnchorSpec, load_anchor, verify_anchor
from avm.modeling.evaluation import cluster_bootstrap, compute_metrics
from avm.modeling.features.contracts import (
    adapt_corrected_t00_rows,
    feature_contract,
)
from avm.modeling.geo_features_v3 import LOCATION_FIELDS, POI_FIELDS
from avm.modeling.historical_t00 import (
    build_fit_matrix,
    build_query_matrix,
    historical_matrix_hash,
)
from avm.modeling.preprocessing import (
    build_historical_preprocessor,
    fit_transform_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ANCHOR_PATH = Path("configs/anchors/corrected_t00_20261010.toml")


def _anchor():
    return load_anchor(ANCHOR_PATH, repo_root=REPO_ROOT)


def _synthetic_rows(count: int, *, prefix: str, partition: str) -> list[dict]:
    rows = []
    for index in range(count):
        row = {
            "observation_id": f"{prefix}-obs-{index}",
            "source_listing_id": f"{prefix}-listing-{index}",
            "property_cluster_id": f"{prefix}-cluster-{index}",
            "partition": partition,
            "area_m2": 45.0 + index,
            "bedrooms": 2,
            "bathrooms": 1,
            "city": "Hanoi",
            "district": "District A",
            "project_id": f"project-{index // 5}",
            "asking_price_vnd": 2_000_000_000.0 + index * 100_000_000.0,
        }
        row["_geo_values"] = {
            field: float(index) for field in (*LOCATION_FIELDS, *POI_FIELDS)
        }
        rows.append(row)
    return rows


def test_anchor_verification_is_metadata_only_and_fails_closed(tmp_path: Path) -> None:
    anchor = _anchor()
    result = verify_anchor(anchor)
    assert result.anchor_id == "corrected_t00_20261010"
    assert result.checked
    with pytest.raises(ValueError, match="metadata scope only"):
        verify_anchor(anchor, required_scope="fit")

    (tmp_path / "unpinned.json").write_text("{}", encoding="utf-8")
    incomplete_payload = copy.deepcopy(anchor.payload)
    incomplete_payload["dataset"].pop("path")
    incomplete = AnchorSpec(anchor.path, anchor.repo_root, incomplete_payload)
    with pytest.raises(
        ValueError, match="Mandatory anchor path missing: \\[dataset\\].path"
    ):
        verify_anchor(incomplete)

    sections = "\n".join(
        f"[{section}]" for section in sorted(anchor.payload) if section != "anchor"
    )
    (tmp_path / "missing_path.toml").write_text(
        '[anchor]\nid = "missing-path"\nkind = "corrected_fixed_baseline"\n'
        'schema_version = "avm-anchor.v1"\n\n' + sections + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Mandatory anchor path missing"):
        load_anchor(Path("missing_path.toml"), repo_root=tmp_path)


def test_target_free_adapter_maps_seven_fields_and_checks_geo_identity() -> None:
    raw = [
        {
            "observation_id": "obs-1",
            "source_listing_id": "listing-1",
            "property_cluster_id": "cluster-1",
            "partition": "train",
            "area_m2": None,
            "raw_covariates": {"area_m2": 51.0, "bedrooms": 2, "city": "Hanoi"},
            "district": "District A",
            "f1_values": {"project_id": "project-1"},
            # This poison value proves the adapter never tries to read this key.
            "asking_price_vnd": object(),
        },
        {
            "observation_id": "obs-2",
            "source_listing_id": "listing-2",
            "property_cluster_id": "cluster-2",
            "partition": "validation",
            "area_m2": 60.0,
            "f1_values": {},
        },
    ]
    geo = [
        {
            "observation_id": "obs-1",
            "source_listing_id": "listing-1",
            "geo_values": {"distance_primary_center_m": 123.0},
        },
        {
            "observation_id": "obs-2",
            "source_listing_id": "wrong-listing",
            "geo_values": {"distance_primary_center_m": 999.0},
        },
    ]
    result = adapt_corrected_t00_rows(
        raw,
        geo,
        expected_partition_counts={"train": 1, "validation": 1, "test": 0},
    )
    assert result.audit["target_fields_read"] == []
    first, second = result.rows
    assert first["area_m2"] is None  # top-level null preserves TASK25 semantics
    assert first["bedrooms"] == 2
    assert first["project_id"] == "project-1"
    assert first["_geo_values"] == {"distance_primary_center_m": 123.0}
    assert second["_geo_values"] == {}
    for field in (
        "area_basis",
        "listing_floor",
        "listing_furniture",
        "listing_legal_status_claim",
        "listing_house_orientation",
        "listing_balcony_orientation",
        "listing_building_tower",
    ):
        assert first[field] is None
        assert second[field] is None


def test_reference_matrices_are_group_isolated_and_query_target_invariant() -> None:
    anchor = _anchor()
    contract = feature_contract(anchor.payload)
    fit_rows = _synthetic_rows(20, prefix="fit", partition="train")
    query_rows = _synthetic_rows(3, prefix="query", partition="validation")
    first_fit = build_fit_matrix(fit_rows, contract)
    second_fit = build_fit_matrix(fit_rows, contract)
    assert first_fit.matrix.shape == (20, 34)
    assert first_fit.logical_columns == contract.logical_order
    assert historical_matrix_hash(first_fit.matrix) == historical_matrix_hash(
        second_fit.matrix
    )
    changed_fit_rows = [dict(row) for row in fit_rows]
    changed_fit_rows[0]["asking_price_vnd"] *= 4
    changed_fit = build_fit_matrix(changed_fit_rows, contract)
    assert first_fit.references[0] == changed_fit.references[0]

    query_a, audit = build_query_matrix(fit_rows, query_rows, contract)
    mutated = [dict(row, asking_price_vnd=9e15) for row in query_rows]
    query_b, _ = build_query_matrix(fit_rows, mutated, contract)
    assert audit["passed"]
    assert query_a.matrix.shape == (3, 34)
    assert historical_matrix_hash(query_a.matrix) == historical_matrix_hash(
        query_b.matrix
    )
    assert query_a.references == query_b.references


def test_preprocessing_column_order_and_evaluation_are_stable() -> None:
    contract = feature_contract(_anchor().payload)
    fit_rows = _synthetic_rows(20, prefix="fit", partition="train")
    query_rows = _synthetic_rows(3, prefix="query", partition="validation")
    fit = build_fit_matrix(fit_rows, contract)
    query, _ = build_query_matrix(fit_rows, query_rows, contract)
    first = build_historical_preprocessor(contract)
    second = build_historical_preprocessor(contract)
    fit_a, query_a = fit_transform_scope(first, fit.matrix, query.matrix)
    fit_b, query_b = fit_transform_scope(second, fit.matrix, query.matrix)
    assert fit_a.shape[1] == query_a.shape[1]
    assert fit_a.shape[1] == fit_b.shape[1]
    assert (
        first.get_feature_names_out().tolist()
        == second.get_feature_names_out().tolist()
    )
    np.testing.assert_array_equal(fit_a, fit_b)
    np.testing.assert_array_equal(query_a, query_b)

    metrics = compute_metrics([10.0, 20.0], [11.0, 18.0])
    assert metrics["mae"] == 1.5
    bootstrap = cluster_bootstrap(
        [{"property_cluster_id": "a"}, {"property_cluster_id": "b"}],
        [10.0, 20.0],
        [11.0, 18.0],
        n_bootstrap=10,
    )
    assert bootstrap["cluster_count"] == 2
