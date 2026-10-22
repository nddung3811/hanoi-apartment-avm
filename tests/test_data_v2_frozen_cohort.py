from pathlib import Path

import pytest

from scripts.build_data_v2_frozen_cohort import _workspace_relative, decide_row


def _row(**updates):
    row = {
        "observation_id": "obs-1",
        "asking_price_vnd": 3_000_000_000,
        "area_m2": 60.0,
        "avm_eligibility": "clean",
        "quality_reason": None,
        "price_quality": "valid",
        "price_outlier_reason": None,
        "observation_type": "confirmed_unit",
    }
    row.update(updates)
    return row


def test_clean_row_kept_as_clean():
    assert decide_row(_row(), "clean") == (
        "accepted",
        "clean",
        "source_clean_finite_main_pair",
    )


def test_proxy_valid_pair_kept_as_proxy():
    row = _row(avm_eligibility="proxy", quality_reason="listing_semantics_proxy")
    assert decide_row(row, "proxy") == (
        "accepted",
        "proxy",
        "source_proxy_finite_main_pair:listing_semantics_proxy",
    )


def test_missing_target_and_explicit_price_contradiction_rejected():
    assert decide_row(_row(asking_price_vnd=None), "proxy")[0] == "rejected"
    assert (
        decide_row(
            _row(price_outlier_reason="land_listing_area_is_not_apartment_area"),
            "proxy",
        )[0]
        == "rejected"
    )


def test_coordinate_and_extreme_quarantine_can_be_retained_as_proxy():
    row = _row(avm_eligibility="quarantine", quality_reason="coordinate_not_valid")
    assert decide_row(row, "quarantine")[1] == "proxy"
    row = _row(
        avm_eligibility="quarantine",
        quality_reason="extreme_derived_price_per_m2",
        price_quality="suspicious",
        price_outlier_reason="extreme_derived_price_per_m2",
    )
    assert decide_row(row, "quarantine")[0:2] == ("accepted", "proxy")


def test_legacy_uncertain_form_quarantine_label_is_nonfatal_for_valid_pair():
    row = _row(
        avm_eligibility="quarantine",
        quality_reason="listing_semantics_quarantined",
        observation_type="uncertain_form_proxy",
        price_quality="unresolved",
        price_outlier_reason="non_clean_observation",
    )
    assert decide_row(row, "quarantine") == (
        "accepted",
        "proxy",
        "quarantine_proxy:listing_semantics_quarantined",
    )


def test_extracted_unit_requires_exact_clean_tuple_mapping():
    row = _row(
        observation_type="extracted_unit",
        unit_tuple={
            "eligibility": "clean",
            "price_vnd": 3_000_000_000,
            "area_m2": 60.0,
            "source_row": 2,
        },
    )
    assert decide_row(row, "proxy")[0] == "accepted"
    row["unit_tuple"]["area_m2"] = 42.0
    assert decide_row(row, "proxy")[0] == "rejected"


def test_workspace_relative_accepts_relative_and_absolute_paths(tmp_path: Path):
    root = tmp_path.resolve()
    expected = "reports/data.json"
    assert _workspace_relative(Path(expected), root) == expected
    assert _workspace_relative(root / expected, root) == expected
    with pytest.raises(ValueError):
        _workspace_relative(root.parent / "outside.json", root)
