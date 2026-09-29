from __future__ import annotations

import csv
import json

import pytest

from scripts.run_batdongsan_uncertain_context_candidate import (
    build_candidate_comparison,
    build_candidate_rows,
    build_transition_review_queue,
    write_outputs,
)


def _quality(listing_id: str) -> dict:
    return {
        "listing_id": listing_id,
        "listing_semantics": "uncertain",
        "unit_extraction_status": "unextractable",
        "avm_eligibility": "quarantine",
    }


def _raw(listing_id: str, title: str) -> dict:
    return {
        "listing_id": listing_id,
        "city": "Hanoi",
        "url": f"https://example.test/pr{listing_id}",
        "title": title,
        "description": "",
        "asking_price_vnd": 4_800_000_000,
        "area_m2": 65,
        "bedrooms": 2,
        "multi_unit_listing": None,
        "multi_unit_evidence": [],
    }


def test_candidate_build_preserves_denominators_and_omits_listing_text() -> None:
    quality = [_quality("1"), _quality("2")]
    raw = [_raw("1", "Ban can nay 2PN"), _raw("2", "Mo ban du an")]
    review = [
        {
            "listing_id": "1",
            "assistant_review_class": "likely_single_unit",
            "confidence": "high",
        }
    ]

    rows, report = build_candidate_rows(quality, raw, review)

    assert len(rows) == report["uncertain_population_denominator"] == 2
    assert report["raw_join_missing_ids"] == 0
    assert report["assistant_review_holdout"]["ids_in_uncertain_population"] == 1
    assert all("title" not in row and "description" not in row for row in rows)
    assert all(row["candidate_unit_tuples"] == "[]" for row in rows)
    assert report["semantics_and_artifacts"]["production_parser_modified"] is False
    assert (
        report["candidate_rule_configuration"]["area_compatibility"][
            "absolute_tolerance_m2"
        ]
        == 0.75
    )
    assert (
        report["candidate_rule_configuration"]["area_compatibility"][
            "merge_requires_both_tolerances"
        ]
        is True
    )


def test_candidate_build_rejects_missing_raw_join_and_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="missing raw records"):
        build_candidate_rows([_quality("missing")], [], [])

    with pytest.raises(ValueError, match="duplicate listing IDs"):
        build_candidate_rows(
            [_quality("1"), _quality("1")],
            [_raw("1", "Ban can nay")],
            [],
        )


def test_v3_to_v4_review_queue_contains_only_changed_ids_and_no_text() -> None:
    previous = [
        {"listing_id": "1", "candidate_semantics": "multi_unit_candidate"},
        {"listing_id": "2", "candidate_semantics": "still_uncertain"},
    ]
    current = [
        {
            "listing_id": "1",
            "city": "Hanoi",
            "candidate_semantics": "single_unit_candidate",
            "candidate_reason_codes": "explicit_unit_identifier_present",
        },
        {
            "listing_id": "2",
            "city": "Da Nang",
            "candidate_semantics": "still_uncertain",
            "candidate_reason_codes": "inventory_wording_without_linked_unit_evidence",
        },
    ]

    queue = build_transition_review_queue(previous, current)
    comparison = build_candidate_comparison(previous, current)

    assert len(queue) == 1
    assert queue[0]["listing_id"] == "1"
    assert queue[0]["candidate_v3"] == "multi_unit_candidate"
    assert queue[0]["candidate_v4"] == "single_unit_candidate"
    assert all("title" not in row and "description" not in row for row in queue)
    assert comparison["changed_rows"] == 1
    assert comparison["transition_counts"] == {
        "multi_unit_candidate": {"single_unit_candidate": 1}
    }


def test_review_queue_comparison_rejects_different_id_population() -> None:
    with pytest.raises(ValueError, match="ID populations differ"):
        build_transition_review_queue(
            [{"listing_id": "1", "candidate_semantics": "single"}],
            [{
                "listing_id": "2",
                "candidate_semantics": "single_unit_candidate",
                "city": "Hanoi",
                "candidate_reason_codes": "",
            }],
        )


def test_candidate_artifacts_write_new_paths_and_refuse_overwrite(tmp_path) -> None:
    rows, report = build_candidate_rows(
        [_quality("1")], [_raw("1", "Ban can nay 2PN")], []
    )
    csv_path = tmp_path / "candidate.csv"
    report_path = tmp_path / "report.json"

    write_outputs(rows, report, csv_path, report_path)

    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        output_rows = list(csv.DictReader(handle))
    output_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(output_rows) == output_report["candidate_row_count"] == 1
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_outputs(rows, report, csv_path, report_path)
