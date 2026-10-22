"""Readiness checks must preserve held IDs and never grant release approval."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).parents[1] / "scripts/audit_avm_candidate_readiness.py"
SPEC = importlib.util.spec_from_file_location("candidate_readiness", PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def fixture_data() -> tuple:
    rows = [
        {
            "observation_id": str(i),
            "source_listing_id": f"listing-{i}",
            "property_cluster_id": f"cluster-{i}",
            "city": "Hanoi",
        }
        for i in range(3)
    ]
    cohort = {
        "eligible_rows": 3,
        "partitions": {
            p: {"b_ids": [str(i)], "a_ids": [str(i)], "city_counts": {"Hanoi": 1}}
            for i, p in enumerate(("train", "validation", "test"))
        },
    }
    return rows, copy.deepcopy(rows), cohort


def test_counts_and_partition_identity() -> None:
    result = MODULE.id_checks(*fixture_data())
    assert result["eligible_B"] == result["eligible_A"] == 3
    assert result["cluster_overlap"] == result["listing_overlap"] == 0


@pytest.mark.parametrize("field", ["property_cluster_id", "source_listing_id"])
def test_entity_overlap_rejected(field: str) -> None:
    rows, view, cohort = fixture_data()
    view[1][field] = view[0][field]
    rows[1][field] = rows[0][field]
    with pytest.raises(ValueError, match="crosses partitions"):
        MODULE.id_checks(rows, view, cohort)


def test_duplicate_observation_rejected() -> None:
    rows, view, cohort = fixture_data()
    rows.append(rows[0])
    with pytest.raises(ValueError, match="Duplicate observation_id"):
        MODULE.id_checks(rows, view, cohort)


@pytest.mark.parametrize("field", ["review_hold", "exclusion_labels"])
def test_held_rows_rejected(field: str) -> None:
    rows, view, cohort = fixture_data()
    view[0][field] = ["pending"]
    with pytest.raises(ValueError, match="Held observation"):
        MODULE.id_checks(rows, view, cohort)


def test_pending_decision_cannot_enter_cohort() -> None:
    rows, view, cohort = fixture_data()
    cohort["decision_merge"] = {"source_decision_pending_ids": ["0"]}
    with pytest.raises(ValueError, match="Pending/excluded"):
        MODULE.id_checks(rows, view, cohort)


def test_source_city_preserved() -> None:
    rows, view, cohort = fixture_data()
    view[0]["city"] = "Other"
    with pytest.raises(ValueError, match="source city mismatch"):
        MODULE.id_checks(rows, view, cohort)


def test_hash_mismatch_and_missing_are_not_pass(tmp_path: Path) -> None:
    (tmp_path / "x.json").write_text("{}")
    result = MODULE.verify_files(
        tmp_path,
        [
            {"path": "x.json", "sha256": "wrong"},
            {"path": "missing.json", "sha256": "wrong"},
        ],
    )
    assert [r["status"] for r in result] == ["FAIL", "BLOCKED"]


@pytest.mark.parametrize("path", ["../outside", ".env", "secrets/token"])
def test_forbidden_paths_rejected(tmp_path: Path, path: str) -> None:
    with pytest.raises(ValueError):
        MODULE.repo_path(tmp_path, path)


def test_parser_score_does_not_approve_development_sample(tmp_path: Path) -> None:
    result = MODULE.parser_review(
        tmp_path,
        {
            "reviews": [],
            "field_scores": {"land_area": "49/50"},
            "precision_pass_claim_allowed": False,
        },
    )
    assert result["status"] == "PENDING"
    assert result["precision_pass_claim_allowed"] is False


def test_count_change_needs_review() -> None:
    with pytest.raises(ValueError, match="ROW_COUNT_CHANGED_REVIEW_REQUIRED"):
        MODULE.id_checks(*fixture_data(), expected={})


def test_price_audit_exact_coverage_and_values() -> None:
    rows = [{"observation_id": "1", "asking_price_vnd": 100, "area_m2": 2}]
    record = {"observation_id": "1", "current": {"total_price_vnd": 100, "area_m2": 2}}
    assert MODULE.price_audit_coverage(rows, {"records": [record]})["values_match"]
    with pytest.raises(ValueError, match="exact candidate IDs"):
        MODULE.price_audit_coverage(rows, {"records": []})
    record["current"]["area_m2"] = 3
    with pytest.raises(ValueError, match="values differ"):
        MODULE.price_audit_coverage(rows, {"records": [record]})
