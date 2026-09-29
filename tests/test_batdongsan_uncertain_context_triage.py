from __future__ import annotations

from scripts.build_batdongsan_uncertain_context_triage import (
    build_package,
    context_triage,
)


def test_context_triage_only_returns_review_bucket_not_listing_label() -> None:
    result = context_triage(
        {
            "title": "Bán căn 2PN mã căn A1",
            "description": "Diện tích 70m2 tim tường, 65m2 thông thủy.",
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert (
        result["review_bucket_only_not_label"]
        == "focal_listing_with_contextual_numbers"
    )
    assert "area_context:tim_tuong" in result["review_reason_codes"]
    assert result["source_semantics_modified"] is False
    assert "listing_semantics" not in result


def test_inventory_and_focal_cues_are_queued_as_conflicting_not_resolved() -> None:
    result = context_triage(
        {
            "title": "Chủ nhà bán căn 2PN",
            "description": "Quỹ căn nhiều lựa chọn, có các căn diện tích khác nhau.",
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert (
        result["review_bucket_only_not_label"]
        == "conflicting_inventory_and_focal_signals"
    )


def test_project_marketing_without_focal_unit_gets_separate_review_queue() -> None:
    result = context_triage(
        {
            "title": "Mở bán dự án căn hộ",
            "description": "Tổng số căn đa dạng, nhiều loại diện tích.",
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert result["review_bucket_only_not_label"] == "project_marketing_review"


def test_incidental_rental_or_commercial_description_is_not_scope_signal() -> None:
    result = context_triage(
        {
            "title": "Chính chủ bán căn hộ 2PN",
            "description": "Có thể cho thuê; tầng dưới có shophouse và văn phòng.",
            "multi_unit_evidence": [],
        }
    )

    assert result["review_bucket_only_not_label"] == "focal_listing_review"


def test_generic_project_launch_title_is_not_single_focal_evidence() -> None:
    result = context_triage(
        {
            "title": "Mở bán căn hộ 2PN tại dự án mới",
            "description": "Nhiều diện tích và phương án căn hộ.",
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
    )

    assert result["review_bucket_only_not_label"] == "project_marketing_review"


def test_explicit_non_apartment_title_is_queued_for_scope_review() -> None:
    result = context_triage(
        {
            "title": "Bán shophouse khối đế",
            "description": "Dự án có căn hộ 2PN.",
            "multi_unit_evidence": [],
        }
    )

    assert result["review_bucket_only_not_label"] == "scope_review"


def test_holdout_excludes_previous_ids_and_keeps_manual_fields_blank() -> None:
    quality = [
        {
            "listing_id": str(index),
            "listing_semantics": "uncertain",
            "unit_extraction_status": "unextractable",
        }
        for index in range(1, 5)
    ]
    raw = [
        {
            "listing_id": str(index),
            "url": f"https://example.test/pr{index}",
            "province_city": "Hanoi" if index % 2 else "HCMC",
            "title": "Bán căn 2PN",
            "description": "Thông tin diện tích 70m2 tim tường.",
            "multi_unit_evidence": ["multiple_distinct_areas"],
        }
        for index in range(1, 5)
    ]
    rows, report = build_package(
        quality,
        raw,
        previously_reviewed_ids={"1"},
        annotations=[],
        limit=3,
    )

    assert {row["listing_id"] for row in rows} == {"2", "3", "4"}
    assert all(row["manual_listing_kind"] == "" for row in rows)
    assert report["source_semantics_modified"] is False
    assert report["network_requests"] == 0
