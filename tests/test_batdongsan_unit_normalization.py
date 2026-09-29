from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = (
    Path(__file__).parents[1] / "experiments/scraping/normalize_batdongsan_units.py"
)
SPEC = importlib.util.spec_from_file_location("normalize_batdongsan_units", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_explicit_same_clause_pair_is_extractable() -> None:
    units = MODULE._explicit_units("1PN - 5 ty, 2PN 83m2 - 7 ty, 3PN 95m2 - 8,7 ty")

    assert [(u["price_vnd"], u["area_m2"], u["configuration"]) for u in units] == [
        (7_000_000_000, 83.0, "2PN"),
        (8_700_000_000, 95.0, "3PN"),
    ]


def test_independent_price_and_area_lists_are_not_zipped() -> None:
    assert (
        MODULE._explicit_units("1PN - 4,6 ty; 2PN - 7 ty; 3PN - 8,5 ty; area 53m2")
        == []
    )


def test_non_unit_area_near_price_is_not_emitted_as_tuple() -> None:
    assert MODULE._explicit_units(
        "3PN 104m2, có sân vườn 10m2 view thoáng. Giá: 9.9 tỷ"
    ) == []


def test_area_and_price_ranges_are_not_paired_one_to_one() -> None:
    assert MODULE._explicit_units(
        "Penthouse: cặp căn 236m2 - 242m2 (156 - 170 tỷ)"
    ) == []


def test_persisted_normalization_has_exactly_86_records() -> None:
    output, report = MODULE.build()

    assert output["source_record_count"] == 86
    assert len(output["records"]) == 86
    assert sum(report["counts"].values()) == 86
    assert report["counts"] == {
        "uncertain": 23,
        "single_unit_clean": 24,
        "multi_unit_unextractable": 37,
        "multi_unit_extractable": 2,
    }
