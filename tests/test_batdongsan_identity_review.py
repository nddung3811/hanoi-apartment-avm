from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = (
    Path(__file__).parents[1] / "scripts/build_batdongsan_identity_review.py"
)
SPEC = importlib.util.spec_from_file_location(
    "build_batdongsan_identity_review", MODULE_PATH
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_review_requires_exact_queue_coverage() -> None:
    queue = [{"listing_ids": ["1", "2"]}, {"listing_ids": ["2", "3"]}]
    decisions = [
        {"listing_ids": ["2", "1"], "verdict": "MATCH", "reason": "same unit"},
        {
            "listing_ids": ["2", "3"],
            "verdict": "DISTINCT",
            "reason": "different floor",
        },
    ]

    rows, report = MODULE.build_review(queue, [decisions])

    assert [row["listing_ids"] for row in rows] == [["1", "2"], ["2", "3"]]
    assert report["reviewed_edges"] == 2
    assert report["verdict_counts"] == {"DISTINCT": 1, "MATCH": 1}
    assert report["matched_components"] == 1


def test_review_rejects_transitive_contradiction() -> None:
    queue = [
        {"listing_ids": ["1", "2"]},
        {"listing_ids": ["2", "3"]},
        {"listing_ids": ["1", "3"]},
    ]
    decisions = [
        {"listing_ids": ["1", "2"], "verdict": "MATCH", "reason": "same"},
        {"listing_ids": ["2", "3"], "verdict": "MATCH", "reason": "same"},
        {
            "listing_ids": ["1", "3"],
            "verdict": "POSSIBLE",
            "reason": "unclear",
        },
    ]

    try:
        MODULE.build_review(queue, [decisions])
    except ValueError as exc:
        assert "MATCH component" in str(exc)
    else:
        raise AssertionError("Expected a transitive identity contradiction")
