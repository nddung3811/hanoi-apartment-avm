from types import SimpleNamespace

import pytest

from scripts.audit_high_value_sources import numeric_equal, source_flags


def parsed(**updates):
    fields = dict(
        asking_price_vnd=59e9,
        area_m2=150,
        title="Giỏ hàng căn hộ",
        description="Dt 117m² giá 54 tỷ",
        multi_unit_listing=True,
    )
    return SimpleNamespace(**(fields | updates))


def unit(evidence="Dt 117m² giá 54 tỷ"):
    return {
        "observation_type": "extracted_unit",
        "unit_tuple": {"price_vnd": 54e9, "area_m2": 117, "evidence": evidence},
    }


def test_explicit_unit_is_compared_with_own_pair_and_snapshot():
    row = {"asking_price_vnd": 54e9, "area_m2": 117}
    assert source_flags(row, unit(), parsed()) == []
    flags = source_flags(row | {"area_m2": 118}, unit(), parsed())
    assert flags == ["unit_area_conflict"]


def test_corpus_evidence_must_exist_in_actual_snapshot():
    flags = source_flags(
        {"asking_price_vnd": 54e9, "area_m2": 117}, unit(), parsed(description="")
    )
    assert flags == ["unit_evidence_not_in_snapshot"]


@pytest.mark.parametrize(
    "evidence",
    [
        "3PN, 162,55m²: 28 29 tỷ",
        "3PN, 162,55m²: 28–29 tỷ",
        "3PN, 162,55 162,58m²: 30,2 tỷ",
    ],
)
def test_interval_endpoints_are_flagged_even_when_legacy_tuple_matches(evidence):
    flags = source_flags(
        {"asking_price_vnd": 54e9, "area_m2": 117},
        unit(evidence),
        parsed(description=evidence),
    )
    assert "unit_interval_requires_review" in flags


def test_proxy_is_not_certified_just_because_header_matches():
    flags = source_flags(
        {"asking_price_vnd": 59e9, "area_m2": 150},
        {"observation_type": "listing_form_proxy"},
        parsed(),
    )
    assert flags == ["multi_unit_without_own_pair", "proxy_pair_requires_review"]


def test_title_area_conflict_is_review_only():
    row = {"asking_price_vnd": 54e9, "area_m2": 117}
    before = row.copy()
    flags = source_flags(row, unit(), parsed(title="Căn hộ 118m2"))
    assert flags == ["title_area_disagrees"]
    assert row == before


def test_missing_snapshot_cannot_be_certified():
    assert source_flags({}, {}, None) == ["missing_snapshot"]
    assert not numeric_equal(None, None)


@pytest.mark.parametrize(
    "evidence",
    [
        "Căn Lux6 - 30.02 126m² bán 32ty",
        "- Mã căn GH - 01 133m². Giá bán: 21 tỷ",
        "- W1 - 175m². Giá bán: 20.5 tỷ",
    ],
)
def test_unit_identifiers_next_to_area_are_not_intervals(evidence):
    flags = source_flags(
        {"asking_price_vnd": 54e9, "area_m2": 117},
        unit(evidence),
        parsed(description=evidence),
    )
    assert "unit_interval_requires_review" not in flags
