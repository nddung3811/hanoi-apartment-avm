"""Regression checks for the offline, non-production Hanoi v0.2 reference."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from avm.administrative_crosswalk import (
    lookup_old_name,
    summarize_crosswalk,
    validate_crosswalk,
)
from avm.hanoi_administrative_sources import build_candidate_crosswalk

ROOT = Path(__file__).resolve().parents[1]
INTERMEDIATE = ROOT / "reference/administrative/hanoi_2025_extraction_v0_2.json"
OUTPUT = ROOT / "reference/administrative/hanoi_2025_crosswalk_v0_2.json"
SPLITS = ROOT / "reference/administrative/hanoi_2025_split_candidates_v0_2.json"
PENDING = ROOT / "reference/administrative/hanoi_2024_transition_pending_v0_2.json"


@pytest.fixture(scope="module")
def crosswalk() -> dict:
    return json.loads(OUTPUT.read_text(encoding="utf-8"))


def test_candidate_vintages_and_coverage_are_explicit(crosswalk: dict) -> None:
    result = validate_crosswalk(crosswalk)
    assert result.errors == ()
    assert len(result.warnings) == 2
    summary = summarize_crosswalk(crosswalk)
    assert summary["old_2024_units"] == 579
    assert summary["intermediate_2025_units"] == 526
    assert summary["current_2025_units"] == 126
    assert summary["candidate_relations"] == 794
    assert summary["officially_verified_code_relations"] == 0
    assert summary["quarantined_source_rows"] == 1
    assert (
        sum(not unit["candidate_intermediate_ids"] for unit in crosswalk["old_units"])
        == 53
    )
    assert all(relation["nq_clause_name_match"] for relation in crosswalk["relations"])


def test_cua_nam_keeps_all_candidates_and_no_automatic_lookup(crosswalk: dict) -> None:
    unit = next(
        unit
        for unit in crosswalk["intermediate_units"]
        if unit["name"] == "Phường Cửa Nam"
    )
    targets = {item["id"]: item["code"] for item in crosswalk["current_units"]}
    assert unit["mapping_status"] == "AMBIGUOUS_SPLIT"
    assert {targets[target] for target in unit["candidate_target_ids"]} == {
        "00004",
        "00070",
        "00082",
        "00226",
    }
    with pytest.raises(ValueError, match="cannot resolve"):
        lookup_old_name(crosswalk, "Phường Cửa Nam")


def test_conflicting_source_code_is_quarantined(crosswalk: dict) -> None:
    assert crosswalk["quarantined_candidate_edges"] == [
        {
            "source_row": 426,
            "claimed_old_code": "00553",
            "claimed_old_name": "Xã Đặng Xá",
            "existing_name_for_code": "Xã Cổ Bi",
            "new_id": "new-ward-00562",
            "reason": "SAME_CANDIDATE_CODE_DIFFERENT_OLD_NAME",
        }
    ]
    dang_xa = next(
        unit for unit in crosswalk["intermediate_units"] if unit["name"] == "Xã Đặng Xá"
    )
    assert dang_xa["mapping_status"] == "AMBIGUOUS_INCOMPLETE"


def test_split_report_covers_every_ambiguous_candidate(crosswalk: dict) -> None:
    report = json.loads(SPLITS.read_text(encoding="utf-8"))
    assert len(report["split_candidates"]) == 199
    assert (
        sum(item["status"] == "AMBIGUOUS_SPLIT" for item in report["split_candidates"])
        == 198
    )
    assert all(
        not item["resolvable_by_old_name_only"] for item in report["split_candidates"]
    )
    pending = json.loads(PENDING.read_text(encoding="utf-8"))
    assert len(pending["units_without_same_code_candidate"]) == 53


def test_generator_is_deterministic_from_extracted_inputs(crosswalk: dict) -> None:
    extracted = json.loads(INTERMEDIATE.read_text(encoding="utf-8"))
    args = (
        extracted["nq1656_clauses"],
        extracted["current_official"],
        extracted["old_2024_candidates"],
        extracted["conversion_candidate_rows"],
        extracted["source_sha256"],
    )
    first = build_candidate_crosswalk(*(deepcopy(item) for item in args))
    second = build_candidate_crosswalk(*(deepcopy(item) for item in args))
    assert first == second == crosswalk


def test_validator_rejects_orphan_and_lost_split_branch(crosswalk: dict) -> None:
    damaged = deepcopy(crosswalk)
    damaged["relations"][0]["new_id"] = "new-ward-not-in-catalog"
    assert any(
        "orphan relation" in error for error in validate_crosswalk(damaged).errors
    )
    damaged = deepcopy(crosswalk)
    cua_nam = next(
        unit
        for unit in damaged["intermediate_units"]
        if unit["name"] == "Phường Cửa Nam"
    )
    damaged["relations"] = [
        edge
        for edge in damaged["relations"]
        if not (
            edge["intermediate_id"] == cua_nam["id"]
            and edge["new_id"] == "new-ward-00226"
        )
    ]
    assert any(
        "lost candidate target" in error for error in validate_crosswalk(damaged).errors
    )


def test_validator_rejects_false_official_status_and_duplicate(crosswalk: dict) -> None:
    damaged = deepcopy(crosswalk)
    damaged["intermediate_units"][0]["code_status"] = "OFFICIAL_VERIFIED"
    assert any(
        "falsely verified" in error for error in validate_crosswalk(damaged).errors
    )
    damaged = deepcopy(crosswalk)
    damaged["relations"].append(deepcopy(damaged["relations"][0]))
    assert any(
        "duplicate relation" in error for error in validate_crosswalk(damaged).errors
    )


def test_validator_rejects_missing_evidence_and_bad_code(crosswalk: dict) -> None:
    damaged = deepcopy(crosswalk)
    damaged["relations"][0]["source_refs"] = []
    assert any(
        "lacks provenance" in error for error in validate_crosswalk(damaged).errors
    )
    damaged = deepcopy(crosswalk)
    damaged["current_units"][0]["code"] = "70"
    assert any("invalid code" in error for error in validate_crosswalk(damaged).errors)
    damaged = deepcopy(crosswalk)
    damaged["sources"]["community_conversion"]["kind"] = "OFFICIAL"
    assert any(
        "cannot be labelled official" in error
        for error in validate_crosswalk(damaged).errors
    )


def test_validator_rejects_missing_coverage_and_unsafe_partial(crosswalk: dict) -> None:
    damaged = deepcopy(crosswalk)
    damaged["old_units"].pop()
    assert any("expected 579" in error for error in validate_crosswalk(damaged).errors)
    damaged = deepcopy(crosswalk)
    dang_xa = next(
        unit for unit in damaged["intermediate_units"] if unit["name"] == "Xã Đặng Xá"
    )
    dang_xa["mapping_status"] = "CANDIDATE_UNIQUE"
    assert any(
        "unsafe mapping_status" in error for error in validate_crosswalk(damaged).errors
    )


def test_nso_and_resolution_targets_match_except_document_typo() -> None:
    extracted = json.loads(INTERMEDIATE.read_text(encoding="utf-8"))
    assert len(extracted["nq1656_clauses"]) == 126
    clause_63 = extracted["nq1656_clauses"][62]
    assert clause_63["target_name"] == "xã Đại Xuyê n"
    assert any(
        unit["name"] == "Xã Đại Xuyên" and unit["code"] == "10342"
        for unit in extracted["current_official"]
    )
