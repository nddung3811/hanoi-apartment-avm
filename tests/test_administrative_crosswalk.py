"""Offline checks for the deliberately partial Hanoi administrative dataset."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from avm.administrative_crosswalk import (
    lookup_old_name,
    normalize_admin_name,
    summarize_crosswalk,
    validate_crosswalk,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "reference/administrative/hanoi_2025_crosswalk_v0_1.json"
CASES = ROOT / "tests/fixtures/hanoi_administrative_cases.json"


@pytest.fixture
def crosswalk() -> dict:
    return json.loads(DATASET.read_text(encoding="utf-8"))


def test_curated_dataset_is_valid_but_discloses_missing_old_codes(
    crosswalk: dict,
) -> None:
    result = validate_crosswalk(crosswalk)
    assert result.errors == ()
    assert len(result.warnings) == 16
    summary = summarize_crosswalk(crosswalk)
    assert summary == {
        "old_units": 17,
        "current_units": 5,
        "relations": 20,
        "one_to_one_relations": 1,
        "many_to_one_relations": 15,
        "one_to_many_relations": 4,
        "official_text_verified_relations": 20,
        "unverified_relations": 0,
        "ambiguous_old_units": 1,
        "old_units_without_verified_code": 16,
    }


def test_real_hanoi_cases_keep_all_legal_candidates(crosswalk: dict) -> None:
    fixture = json.loads(CASES.read_text(encoding="utf-8"))
    for case in fixture["cases"]:
        result = lookup_old_name(crosswalk, case["old_name"])
        assert result["status"] == case["expected_status"]
        assert [target["code"] for target in result["targets"]] == case[
            "expected_target_codes"
        ]
    assert normalize_admin_name("PHƯỜNG HÀNG BẠC") == "hang bac"
    assert lookup_old_name(crosswalk, "Phuong Hang Bac")["targets"][0][
        "code"
    ] == "00070"
    assert lookup_old_name(crosswalk, "Phường không tồn tại")["status"] == (
        "UNRESOLVED"
    )


def test_duplicate_relation_is_rejected(crosswalk: dict) -> None:
    crosswalk["relations"].append(deepcopy(crosswalk["relations"][1]))
    assert any(
        "duplicate relation" in error
        for error in validate_crosswalk(crosswalk).errors
    )


def test_duplicate_unit_is_rejected(crosswalk: dict) -> None:
    crosswalk["current_units"].append(deepcopy(crosswalk["current_units"][1]))
    assert any(
        "duplicate unit id" in error
        for error in validate_crosswalk(crosswalk).errors
    )


def test_missing_or_unofficial_source_is_rejected(crosswalk: dict) -> None:
    crosswalk["relations"][1]["source_ref"] = {
        "source_id": "missing",
        "locator": "Điều 1 khoản 1",
    }
    assert any(
        "unknown source" in error for error in validate_crosswalk(crosswalk).errors
    )
    crosswalk["sources"]["missing"] = {
        "document_id": "community",
        "authority": "someone",
        "kind": "COMMUNITY",
        "url": "https://example.org",
        "contains_codes": False,
        "accessed_on": "2026-09-23",
    }
    assert any(
        "official verification requires an official source" in error
        for error in validate_crosswalk(crosswalk).errors
    )


def test_missing_code_when_source_has_one_is_rejected(crosswalk: dict) -> None:
    crosswalk["current_units"][1]["code"] = None
    assert any(
        "source has a code but unit code is missing" in error
        for error in validate_crosswalk(crosswalk).errors
    )
    old = crosswalk["old_units"][1]
    old["source_ref"] = {"source_id": "nso_history", "locator": "2024: Hàng Bạc"}
    assert any(
        "source has a code but unit code is missing" in error
        for error in validate_crosswalk(crosswalk).errors
    )


def test_unknown_current_target_is_rejected(crosswalk: dict) -> None:
    crosswalk["relations"][1]["new_id"] = "new-ward-does-not-exist"
    assert any(
        "target unit does not exist" in error
        for error in validate_crosswalk(crosswalk).errors
    )


def test_split_cannot_lose_candidate_even_if_declared_list_changes(
    crosswalk: dict,
) -> None:
    crosswalk["relations"] = [
        edge
        for edge in crosswalk["relations"]
        if not (
            edge["old_id"] == "old-ward-016"
            and edge["new_id"] == "new-ward-00226"
        )
    ]
    old = next(unit for unit in crosswalk["old_units"] if unit["id"] == "old-ward-016")
    old["candidate_target_ids"].remove("new-ward-00226")
    assert any(
        "verified candidate set has lost a target" in error
        for error in validate_crosswalk(crosswalk).errors
    )


def test_split_requires_independent_completeness_assertion(crosswalk: dict) -> None:
    crosswalk["completeness_assertions"] = []
    assert any(
        "split requires a completeness assertion" in error
        for error in validate_crosswalk(crosswalk).errors
    )


def test_contradictory_full_edges_are_rejected(crosswalk: dict) -> None:
    for edge in crosswalk["relations"]:
        if edge["old_id"] == "old-ward-016":
            edge["relation_type"] = "FULL"
    assert any(
        "multiple targets require PARTIAL" in error
        for error in validate_crosswalk(crosswalk).errors
    )


def test_bad_normalized_name_is_rejected(crosswalk: dict) -> None:
    crosswalk["old_units"][1]["name_key"] = "hang bac typo"
    assert any(
        "bad normalized name_key" in error
        for error in validate_crosswalk(crosswalk).errors
    )


def test_outside_hanoi_is_rejected(crosswalk: dict) -> None:
    crosswalk["current_units"][1]["parent_province_code"] = "79"
    assert any(
        "outside Hanoi" in error for error in validate_crosswalk(crosswalk).errors
    )
