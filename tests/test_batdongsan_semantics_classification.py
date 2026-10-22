from __future__ import annotations

import pytest

from scripts.build_batdongsan_quality_audit import _build_two_layer
from scripts.build_batdongsan_semantics_classification import build_classification


def _listing(listing_id: int, semantics: str, rule: str | None = None) -> dict:
    return {
        "listing_id": str(listing_id),
        "listing_semantics": semantics,
        "semantic_rule": rule,
        "multi_unit_evidence": ["multiple_distinct_prices"],
    }


def test_build_classification_keeps_label_and_pipeline_decision_separate() -> None:
    observations = [
        {
            "listing_id": str(index),
            "eligibility_reason": "listing_semantics_quarantined",
        }
        for index in range(1, 2303)
    ]
    queue = [_listing(index, "uncertain") for index in range(1, 2303)]
    v17 = [
        _listing(index, "single_unit" if index <= 162 else "uncertain", "old_rule")
        for index in range(1, 2303)
    ]
    v18 = [
        _listing(
            index,
            "single_unit" if index <= 229 else "uncertain",
            "new_rule" if 163 <= index <= 229 else None,
        )
        for index in range(1, 2303)
    ]
    llm = [
        {
            "listing_id": str(index),
            "label": "single_unit" if index <= 300 else "inventory_catalog",
            "confidence": "high",
            "root_cause": "prices",
            "evidence_codes": ["specific_title_target"],
        }
        for index in range(163, 2303)
    ]

    rows, report = build_classification(observations, queue, v17, v18, llm)

    assert report["classified_records"] == 2302
    assert report["classification_coverage"] == 1.0
    assert report["classification_source_counts"] == {
        "deterministic_rule_v17": 162,
        "deterministic_rule_v18": 67,
        "llm_review": 2073,
    }
    assert rows[228]["pipeline_disposition"] == "create_single_observation"
    assert rows[229]["final_classification"] == "single_unit"
    assert rows[229]["pipeline_disposition"] == "create_single_observation"
    assert rows[300]["pipeline_disposition"] == "split_into_unit_observations"


def test_build_classification_rejects_incomplete_llm_coverage() -> None:
    observations = [
        {
            "listing_id": str(index),
            "eligibility_reason": "listing_semantics_quarantined",
        }
        for index in range(1, 2303)
    ]
    listings = [_listing(index, "uncertain") for index in range(1, 2303)]

    with pytest.raises(ValueError, match="LLM review ID mismatch"):
        build_classification(observations, listings, listings, listings, [])


def test_reviewed_semantics_route_rows_before_field_quality() -> None:
    class FakeNormalizer:
        @staticmethod
        def normalize_record(record: dict, _snapshot_dir) -> dict:
            return {
                "normalized_classification": "uncertain",
                "extracted_units": [],
                "semantic_rule": None,
                "warnings": [],
            }

        @staticmethod
        def extract_explicit_units(record: dict, _snapshot_dir):
            return record.get("test_units", []), "primary_dom"

    records = [
        {"listing_id": "1", "asking_price_vnd": None, "area_m2": None},
        {
            "listing_id": "2",
            "test_units": [
                {
                    "price_vnd": 1_000_000_000,
                    "area_m2": 50.0,
                    "eligibility": "clean",
                },
                {
                    "price_vnd": 2_000_000_000,
                    "area_m2": 70.0,
                    "eligibility": "clean",
                },
            ],
        },
        {"listing_id": "3", "test_units": []},
        {"listing_id": "4"},
    ]
    decisions = {
        "1": {
            "final_classification": "single_unit",
            "classification_source": "llm_review",
            "classification_confidence": "high",
            "evidence_codes": ["specific_title_target"],
        },
        "2": {
            "final_classification": "multi_unit",
            "classification_source": "llm_review",
            "classification_confidence": "high",
            "evidence_codes": ["multiple_distinct_targets"],
        },
        "3": {
            "final_classification": "inventory_catalog",
            "classification_source": "llm_review",
            "classification_confidence": "high",
            "evidence_codes": ["inventory_terms"],
        },
        "4": {
            "final_classification": "insufficient_evidence",
            "classification_source": "llm_review",
            "classification_confidence": "low",
            "evidence_codes": ["insufficient_context"],
        },
    }

    listings, observations = _build_two_layer(records, FakeNormalizer(), decisions)

    assert listings[0]["listing_semantics"] == "single_unit"
    assert observations[0]["observation_type"] == "confirmed_unit"
    assert observations[0]["eligibility"] == "clean"
    assert [row["observation_type"] for row in observations[1:3]] == [
        "extracted_unit",
        "extracted_unit",
    ]
    assert listings[2]["listing_semantics"] == "multi_unit"
    assert observations[3]["observation_type"] == "listing_form_proxy"
    assert listings[3]["listing_semantics"] == "uncertain"
