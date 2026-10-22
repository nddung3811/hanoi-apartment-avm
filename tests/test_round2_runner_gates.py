from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.run_round2_relative_donor_iqr import (
    PROTOCOL_REL,
    _assert_anchor_metadata_verified,
    _assert_base_encoded_parity,
    _base_projection,
    _feature_usage_record,
    _read_json,
    _validate_cache_lineage,
)


def test_base_projection_removes_only_the_declared_inserted_column() -> None:
    base = np.arange(2 * 34, dtype=float).reshape(2, 34)
    inserted_at = 9
    candidate = np.concatenate(
        [base[:, :inserted_at], np.full((2, 1), 777.0), base[:, inserted_at:]],
        axis=1,
    )

    restored = _base_projection(candidate, base_width=34, feature_index=inserted_at)

    np.testing.assert_array_equal(restored, base)


def test_base_projection_rejects_width_or_index_guessing() -> None:
    with pytest.raises(ValueError, match="base_plus_one"):
        _base_projection(np.zeros((1, 35)), base_width=35, feature_index=9)
    with pytest.raises(ValueError, match="out_of_bounds"):
        _base_projection(np.zeros((1, 35)), base_width=34, feature_index=35)


def test_candidate_encoder_preserves_base_columns_with_iqr_and_missing_flag() -> None:
    base_names = [
        "numeric__x0",
        "numeric__x1",
        "numeric_missing__missingindicator_x0",
        "numeric_missing__missingindicator_x1",
        "district_missing__x2",
        "categorical__x3_A",
        "categorical__x3_B",
    ]
    candidate_names = [
        "numeric__x0",
        "numeric__x1",
        "numeric__x2",
        "numeric_missing__missingindicator_x0",
        "numeric_missing__missingindicator_x1",
        "numeric_missing__missingindicator_x2",
        "district_missing__x3",
        "categorical__x4_A",
        "categorical__x4_B",
    ]
    candidate = np.asarray(
        [
            [1, 2, -1, 0, 0, 0, 0, 1, 0],
            [2, 3, 0, 0, 0, 1, 0, 0, 1],
            [3, 4, 1, 0, 0, 0, 1, 1, 0],
        ],
        dtype=float,
    )
    base = candidate[:, [0, 1, 3, 4, 6, 7, 8]].copy()

    proof = _assert_base_encoded_parity(
        candidate,
        candidate_names,
        base,
        base_names,
        numeric_index=2,
    )

    assert proof["candidate_encoded_width"] == proof["base_encoded_width"] + 2
    assert proof["removed_candidate_encoded_names"] == [
        "numeric__x2",
        "numeric_missing__missingindicator_x2",
    ]
    assert len(set(candidate[:, 2])) == 3
    assert set(candidate[:, 5]) == {0.0, 1.0}

    changed_original_category = candidate.copy()
    changed_original_category[0, 7] = 0
    with pytest.raises(ValueError, match="r2_candidate_encoded_base_values_changed"):
        _assert_base_encoded_parity(
            changed_original_category,
            candidate_names,
            base,
            base_names,
            numeric_index=2,
        )

    changed_original_missingness = candidate.copy()
    changed_original_missingness[0, 3] = 1
    with pytest.raises(ValueError, match="r2_candidate_encoded_base_values_changed"):
        _assert_base_encoded_parity(
            changed_original_missingness,
            candidate_names,
            base,
            base_names,
            numeric_index=2,
        )


def test_protocol_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(
        '{"freeze_status":"FROZEN","freeze_status":"OPEN"}', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="duplicate_json_key:freeze_status"):
        _read_json(path)


def test_feature_usage_maps_by_exact_encoded_name_and_index() -> None:
    result = _feature_usage_record(
        ["numeric__x0", "numeric__x1", "district__Ba Dinh"],
        numeric_index=1,
        split_importance=np.asarray([8, 3, 2]),
        gain_importance=np.asarray([9.5, 1.25, 0.75]),
    )

    assert result == {
        "candidate_encoded_feature_name": "numeric__x1",
        "candidate_encoded_feature_index": 1,
        "candidate_split_count": 3,
        "candidate_gain_importance": 1.25,
    }


def test_anchor_verification_uses_returned_checked_pins_not_missing_pass_flag() -> None:
    anchor = SimpleNamespace(anchor_id="corrected_t00")
    verification = SimpleNamespace(
        anchor_id="corrected_t00",
        checked=({"sha256": "abc"},),
        verification_status="historical_replay",
    )

    _assert_anchor_metadata_verified(anchor, verification)

    with pytest.raises(ValueError, match="metadata_verification_failed"):
        _assert_anchor_metadata_verified(
            anchor,
            SimpleNamespace(
                anchor_id="wrong",
                checked=({"sha256": "abc"},),
                verification_status="historical_replay",
            ),
        )


def test_v2_protocol_pins_fresh_t00_adapter_cache_and_aborted_attempt() -> None:
    root = Path(__file__).resolve().parents[1]
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))

    _validate_cache_lineage(root, protocol)

    protocol["source_cache"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="t00_control_cache_protocol_pin_mismatch"):
        _validate_cache_lineage(root, protocol)
