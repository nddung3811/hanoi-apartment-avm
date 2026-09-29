from __future__ import annotations

from scripts.build_batdongsan_uncertain_review_sample import (
    build_review_package,
    review_priority,
    select_stratified_sample,
)


def _record(
    listing_id: str,
    *,
    city: str = "Hanoi",
    evidence: list[str] | None = None,
    title: str = "",
    description: str = "",
) -> dict[str, object]:
    return {
        "listing_id": listing_id,
        "province_city": city,
        "multi_unit_evidence": evidence or [],
        "title": title,
        "description": description,
    }


def test_review_priority_is_a_queue_not_semantic_label() -> None:
    row = _record(
        "1",
        title="Chủ bán căn 73m2",
        description="Quỹ căn tham khảo, căn đang rao có một mức giá.",
    )

    assert review_priority(row) == "mixed_context_review"


def test_review_sample_is_deterministic_and_unique() -> None:
    rows = [
        _record(
            str(index),
            city="Da Nang" if index % 2 else "Hanoi",
            evidence=["multiple_distinct_areas"],
        )
        for index in range(10)
    ]

    first = select_stratified_sample(rows, limit=6, seed=42)
    second = select_stratified_sample(rows, limit=6, seed=42)

    assert [row["listing_id"] for row in first] == [row["listing_id"] for row in second]
    assert len({row["listing_id"] for row in first}) == 6
    assert {row["province_city"] for row in first} == {"Hanoi", "Da Nang"}


def test_review_package_keeps_manual_labels_blank_and_semantics_unchanged() -> None:
    quality = [
        {
            "listing_id": "1",
            "listing_semantics": "uncertain",
            "unit_extraction_status": "unextractable",
        },
        {"listing_id": "2", "listing_semantics": "single_unit"},
    ]
    raw = [
        _record("1", title="Bán căn 70m2", evidence=["multiple_distinct_areas"]),
        _record("2", title="Bán căn 60m2"),
    ]

    rows, report = build_review_package(quality, raw, limit=5)

    assert [row["listing_id"] for row in rows] == ["1"]
    assert rows[0]["manual_listing_kind"] == ""
    assert rows[0]["manual_unit_count"] == ""
    assert report["source_semantics_modified"] is False
    assert report["network_requests"] == 0
