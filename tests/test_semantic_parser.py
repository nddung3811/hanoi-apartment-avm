from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pytest
from bs4 import BeautifulSoup

from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import FetchOutcome, ResponseClassification, Snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.parsing.batch import build_mogi_semantic_batch
from avm.parsing.models import (
    AreaBasis,
    AreaSemantics,
    ComparisonResult,
    ListingSemanticClass,
    PriceSemantics,
)
from avm.parsing.mogi import PARSER_VERSION, parse_mogi_snapshot
from avm.parsing.normalization import normalize_area, normalize_price
from avm.parsing.quality import (
    AREA_ABSOLUTE_TOLERANCE_M2,
    AREA_RELATIVE_TOLERANCE,
    compare_area_with_text,
    compare_price_with_text,
)

FIXTURES = Path(__file__).parent / "fixtures"
FIXED_TIME = datetime(2026, 9, 14, 3, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("raw", "semantics", "value", "low", "high"),
    [
        ("5 tỷ 800 triệu", PriceSemantics.EXACT_TOTAL, 5_800_000_000, None, None),
        ("80 triệu/m²", PriceSemantics.UNIT_PRICE, 80_000_000, None, None),
        ("Giá thương lượng", PriceSemantics.NEGOTIABLE, None, None, None),
        ("Giá từ 4,5 tỷ", PriceSemantics.FROM_PRICE, 4_500_000_000, None, None),
        (
            "4,5 - 5 tỷ",
            PriceSemantics.PRICE_RANGE,
            None,
            4_500_000_000,
            5_000_000_000,
        ),
        (None, PriceSemantics.MISSING, None, None, None),
    ],
)
def test_price_semantics(
    raw: str | None,
    semantics: PriceSemantics,
    value: int | None,
    low: int | None,
    high: int | None,
) -> None:
    result = normalize_price(raw)
    assert (result.semantics, result.value_vnd) == (semantics, value)
    assert (result.range_min_vnd, result.range_max_vnd) == (low, high)


def test_price_context_distinguishes_approximation_revision_and_financing() -> None:
    structured = normalize_price("6 tỷ 200 triệu")

    assert (
        compare_price_with_text(structured, "Giá hơn 6 tỷ")
        is ComparisonResult.MATCH
    )
    assert (
        compare_price_with_text(structured, "Giảm từ 6,5 tỷ xuống 6,2 tỷ")
        is ComparisonResult.MATCH
    )
    assert (
        compare_price_with_text(structured, "Giá 6,2 tỷ, khoản vay 2 tỷ")
        is ComparisonResult.MATCH
    )
    assert (
        compare_price_with_text(structured, "Giá từ 6 tỷ")
        is ComparisonResult.CONFLICT
    )


@pytest.mark.parametrize(
    "text",
    ("Giá nhỉnh 5 tỷ", "Giá hơn 5 tỷ", "Giá khoảng 5 tỷ", "Giá tầm 5 tỷ"),
)
def test_approximate_price_phrases_are_compatible_but_not_exact(text: str) -> None:
    structured = normalize_price("5 tỷ 550 triệu")
    assert compare_price_with_text(structured, text) is ComparisonResult.MATCH


def test_obfuscated_decimal_price_is_compatible_only_with_same_billion_band() -> None:
    assert (
        compare_price_with_text(normalize_price("7 tỷ 999 triệu"), "8.x tỷ")
        is ComparisonResult.MATCH
    )
    assert (
        compare_price_with_text(normalize_price("6 tỷ 900 triệu"), "8.x tỷ")
        is ComparisonResult.CONFLICT
    )


def test_area_rounding_tolerance_is_bounded() -> None:
    structured = normalize_area("61 m²")
    assert (
        compare_area_with_text(structured, "Diện tích 61.2m²")
        is ComparisonResult.MATCH
    )
    assert (
        compare_area_with_text(structured, "Diện tích 66m²")
        is ComparisonResult.CONFLICT
    )
    assert AREA_ABSOLUTE_TOLERANCE_M2 == 0.75
    assert AREA_RELATIVE_TOLERANCE == 0.01


@pytest.mark.parametrize(
    ("raw", "semantics", "value", "low", "high"),
    [
        ("110 m²", AreaSemantics.EXACT, 110.0, None, None),
        ("65-80 m2", AreaSemantics.RANGE, None, 65.0, 80.0),
        (None, AreaSemantics.MISSING, None, None, None),
        ("không rõ", AreaSemantics.AMBIGUOUS, None, None, None),
    ],
)
def test_area_semantics(
    raw: str | None,
    semantics: AreaSemantics,
    value: float | None,
    low: float | None,
    high: float | None,
) -> None:
    result = normalize_area(raw)
    assert (result.semantics, result.value_m2) == (semantics, value)
    assert (result.range_min_m2, result.range_max_m2) == (low, high)


def test_exact_fixture_fields_and_structured_text_match() -> None:
    parsed = parse_fixture("mogi_semantic_single.html", "9001")

    assert parsed.parser_version == PARSER_VERSION
    assert parsed.source == "mogi"
    assert parsed.source_listing_id == "9001"
    assert parsed.url.endswith("-id9001")
    assert parsed.location_raw == "Quận Cầu Giấy, Hà Nội"
    assert ("Phòng ngủ", "3") in parsed.raw_attributes
    assert parsed.price.value_vnd == 5_800_000_000
    assert parsed.price.semantics is PriceSemantics.EXACT_TOTAL
    assert parsed.area.value_m2 == 110
    assert parsed.bedrooms == 3
    assert parsed.bathrooms == 2
    assert parsed.project_raw == "Dự án mẫu"
    assert parsed.published_at_raw == "14/09/2026"
    assert parsed.price_text_audit is ComparisonResult.MATCH
    assert parsed.area_text_audit is ComparisonResult.MATCH
    assert parsed.bedroom_text_audit is ComparisonResult.MATCH
    assert parsed.bathroom_text_audit is ComparisonResult.MATCH
    assert parsed.price_mentions_raw == ("5 tỷ 800 triệu",)
    assert parsed.area_mentions_raw == ("110 m²",)
    assert parsed.bedroom_mentions == (3,)
    assert parsed.bathroom_mentions == (2,)
    assert (
        parsed.listing_classification.predicted_class
        is ListingSemanticClass.SINGLE_UNIT
    )


def test_multi_unit_fixture_and_multiple_values() -> None:
    parsed = parse_fixture("mogi_semantic_multi.html", "9002")

    assert parsed.price.semantics is PriceSemantics.FROM_PRICE
    assert parsed.price_text_audit is ComparisonResult.MULTIPLE_VALUES
    assert parsed.area_text_audit is ComparisonResult.MULTIPLE_VALUES
    assert parsed.bedroom_text_audit is ComparisonResult.MULTIPLE_VALUES
    assert (
        parsed.listing_classification.predicted_class
        is ListingSemanticClass.MULTI_UNIT
    )
    assert "multiple_price_mentions" in parsed.listing_classification.reason_flags


def test_scoped_regions_project_coordinates_and_gross_net_area() -> None:
    parsed = parse_fixture("mogi_semantic_scoped.html", "9010")

    assert parsed.description_raw is not None
    assert "Quỹ căn khác" not in parsed.description_raw
    assert parsed.main_listing_text_raw is not None
    assert "Quỹ căn khác" not in parsed.main_listing_text_raw
    assert "55 m²" not in parsed.area_mentions_raw
    assert "2 tỷ" not in parsed.price_mentions_raw
    assert parsed.price_text_audit is ComparisonResult.MATCH
    assert parsed.area_text_audit is ComparisonResult.MATCH
    assert parsed.bedroom_text_audit is ComparisonResult.MATCH
    assert parsed.bathroom_text_audit is ComparisonResult.MATCH
    assert (
        parsed.listing_classification.predicted_class
        is ListingSemanticClass.SINGLE_UNIT
    )
    assert parsed.area.value_m2 == 115
    assert parsed.area.gross_m2 == 115
    assert parsed.area.net_m2 == 107
    assert parsed.area.basis is AreaBasis.GROSS
    assert parsed.project_name_raw == "Ecolife Capitol"
    assert parsed.project_url is not None
    assert parsed.project_url.endswith("ecolife-capitol-prj4778")
    assert parsed.project_id_raw == "prj4778"
    assert parsed.project_source == "MOGI_PROJECT_SECTION"
    assert parsed.developer_raw == "Nhà phát triển mẫu"
    assert parsed.project_location_raw == "Nam Từ Liêm, Hà Nội"
    assert parsed.project_year_raw == "2017"
    assert parsed.latitude == pytest.approx(21.0147853)
    assert parsed.longitude == pytest.approx(105.7878805)
    assert parsed.coordinate_source == "MOGI_GOOGLE_MAP_EMBED"
    assert parsed.coordinate_valid is True
    assert parsed.coordinate_hanoi_plausible is True


def test_missing_and_malformed_project_or_map_are_safe() -> None:
    missing = parse_fixture("mogi_semantic_missing.html", "9003")
    assert missing.project_name_raw is None
    assert missing.project_url is None
    assert missing.latitude is None
    assert missing.coordinate_source is None

    malformed_body = (FIXTURES / "mogi_semantic_missing.html").read_bytes().replace(
        b"</main>",
        (
            '<section data-role="project"><h2>Thông tin dự án</h2></section>'
            '<iframe data-src="https://www.google.com/maps/embed/v1/place?q=bad">'
            "</iframe></main>"
        ).encode(),
    )
    malformed = parse_body(malformed_body, "9003")
    assert malformed.project_name_raw is None
    assert malformed.project_id_raw is None
    assert malformed.latitude is None
    assert malformed.coordinate_source == "MOGI_GOOGLE_MAP_EMBED"
    assert malformed.coordinate_valid is False
    assert "invalid_map_coordinates" in malformed.failure_reasons


def test_project_can_come_from_explicit_prj_internal_link() -> None:
    soup = BeautifulSoup(
        (FIXTURES / "mogi_semantic_scoped.html").read_bytes(), "html.parser"
    )
    soup.select_one("[data-role='project']").decompose()

    parsed = parse_body(soup.encode(), "9010")

    assert parsed.project_name_raw == "Ecolife Capitol"
    assert parsed.project_id_raw == "prj4778"
    assert parsed.project_source == "MOGI_INTERNAL_PRJ_LINK"


def test_project_ad_and_weak_multi_keyword_rules_are_conservative() -> None:
    project_body = (FIXTURES / "mogi_semantic_single.html").read_bytes()
    project_body = project_body.replace(
        b"5 t\xe1\xbb\xb7 800 tri\xe1\xbb\x87u",
        b"T\xe1\xbb\xab 5 t\xe1\xbb\xb7",
    ).replace(
        "Căn hộ 110".encode(),
        "Mở bán từ chủ đầu tư 110".encode(),
    )
    project = parse_body(project_body, "9001")
    assert (
        project.listing_classification.predicted_class
        is ListingSemanticClass.PROJECT_AD
    )

    weak_body = (FIXTURES / "mogi_semantic_single.html").read_bytes().replace(
        "Căn hộ 110".encode(),
        "Quỹ căn, căn hộ 110".encode(),
    )
    weak = parse_body(weak_body, "9001")
    assert weak.listing_classification.predicted_class is ListingSemanticClass.UNCERTAIN


def test_potential_bedroom_layout_is_not_a_second_current_value() -> None:
    parsed = parse_fixture("mogi_semantic_v12_contexts.html", "9011")
    assert parsed.bedrooms == 2
    assert parsed.potential_bedrooms == 3
    assert parsed.bedroom_mentions == (2,)
    assert parsed.bedroom_text_audit is ComparisonResult.MATCH
    assert parsed.price_text_audit is ComparisonResult.MATCH
    assert parsed.area_text_audit is ComparisonResult.MATCH
    assert (
        parsed.listing_classification.predicted_class
        is ListingSemanticClass.SINGLE_UNIT
    )
    assert parsed.price_compatibility_reasons == ("approximate_price_compatible",)


def test_out_of_scope_large_commercial_candidate_is_not_multi_unit() -> None:
    body = (FIXTURES / "mogi_semantic_v12_contexts.html").read_bytes()
    body = body.replace("61 m²".encode(), "1686 m²".encode()).replace(
        "Căn hộ 61 m²".encode(), "Tài sản thương mại 1686 m²".encode()
    )
    parsed = parse_body(body, "9012")
    assert parsed.out_of_scope_candidate is True
    assert (
        parsed.listing_classification.predicted_class
        is ListingSemanticClass.UNCERTAIN
    )


def test_project_inventory_precedence_preserves_multi_unit_positive_control() -> None:
    project = parse_fixture("mogi_semantic_project.html", "9013")
    multi = parse_fixture("mogi_semantic_multi.html", "22751037")
    assert (
        project.listing_classification.predicted_class
        is ListingSemanticClass.PROJECT_AD
    )
    assert (
        multi.listing_classification.predicted_class
        is ListingSemanticClass.MULTI_UNIT
    )


def test_area_conflict_negative_control_remains_uncertain() -> None:
    parsed = parse_fixture("mogi_semantic_area_conflict.html", "22752905")
    assert parsed.area_text_audit is ComparisonResult.MULTIPLE_VALUES
    assert (
        parsed.listing_classification.predicted_class
        is ListingSemanticClass.UNCERTAIN
    )


def test_structured_text_conflict() -> None:
    body = (FIXTURES / "mogi_semantic_single.html").read_bytes().replace(
        b"5 t\xe1\xbb\xb7 800 tri\xe1\xbb\x87u.</div>",
        b"6 t\xe1\xbb\xb7.</div>",
    )
    parsed = parse_body(body, "9001")
    assert parsed.price_text_audit is ComparisonResult.CONFLICT


def test_missing_fields_do_not_crash_and_parsing_is_deterministic() -> None:
    first = parse_fixture("mogi_semantic_missing.html", "9003")
    second = parse_fixture("mogi_semantic_missing.html", "9003")

    assert first == second
    assert first.price.semantics is PriceSemantics.MISSING
    assert first.area.semantics is AreaSemantics.MISSING
    assert first.bedrooms is None
    assert first.bathrooms is None
    assert (
        first.listing_classification.predicted_class
        is ListingSemanticClass.UNCERTAIN
    )


def test_implausible_structured_values_are_flagged_not_silently_corrected() -> None:
    body = (FIXTURES / "mogi_semantic_single.html").read_bytes()
    body = body.replace(b"5 t\xe1\xbb\xb7 800 tri\xe1\xbb\x87u", b"12 tri\xe1\xbb\x87u")
    body = body.replace(b"110 m\xc2\xb2", b"1686 m\xc2\xb2")

    parsed = parse_body(body, "9001")

    assert parsed.price.value_vnd == 12_000_000
    assert parsed.area.value_m2 == 1686
    assert "implausible_exact_total_price" in parsed.failure_reasons
    assert "implausible_exact_area" in parsed.failure_reasons


def test_batch_writes_parquet_report_and_blank_manual_labels(tmp_path: Path) -> None:
    database = tmp_path / "metadata.duckdb"
    raw_store = RawPayloadStore(tmp_path / "raw")
    metadata = MetadataStore(database)
    metadata.initialize_schema()
    for index, fixture in enumerate(
        ("mogi_semantic_single.html", "mogi_semantic_multi.html"), start=1
    ):
        listing_id = str(9000 + index)
        body = (FIXTURES / fixture).read_bytes()
        stored = raw_store.store(body, source="mogi", fetched_at_utc=FIXED_TIME)
        metadata.insert_snapshot(
            Snapshot(
                snapshot_id=f"snapshot-{index}",
                source="mogi",
                fetched_at_utc=FIXED_TIME,
                request_url=f"https://mogi.vn/test/listing-id{listing_id}",
                final_url=f"https://mogi.vn/test/listing-id{listing_id}",
                source_listing_id_raw=listing_id,
                http_status=200,
                content_type="text/html",
                fetch_outcome=FetchOutcome.SUCCESS,
                error_type=None,
                payload_sha256=stored.sha256,
                body_storage_path=stored.storage_path,
                crawler_version="test",
                response_classification=ResponseClassification.VALID_LISTING,
            )
        )
    fixture_body = (FIXTURES / "mogi_listing.html").read_bytes()
    fixture_stored = raw_store.store(
        fixture_body,
        source="mogi",
        fetched_at_utc=FIXED_TIME + timedelta(days=1),
    )
    metadata.insert_snapshot(
        Snapshot(
            snapshot_id="snapshot-newer-fixture",
            source="mogi",
            fetched_at_utc=FIXED_TIME + timedelta(days=1),
            request_url="https://mogi.vn/test/listing-id9001",
            final_url="https://mogi.vn/test/listing-id9001",
            source_listing_id_raw="9001",
            http_status=200,
            content_type="text/html",
            fetch_outcome=FetchOutcome.SUCCESS,
            error_type=None,
            payload_sha256=fixture_stored.sha256,
            body_storage_path=fixture_stored.storage_path,
            crawler_version="test",
            response_classification=ResponseClassification.VALID_LISTING,
        )
    )

    result = build_mogi_semantic_batch(
        database_path=database,
        raw_store=raw_store,
        interim_dir=tmp_path / "interim",
        reports_dir=tmp_path / "reports",
        max_listings=10,
        audit_sample_size=2,
        batch_id="test-batch",
        clock=lambda: FIXED_TIME,
    )

    assert (result.raw_listings, result.parsed_listings, result.parse_errors) == (
        2,
        2,
        0,
    )
    with duckdb.connect() as connection:
        rows = connection.execute(
            "SELECT source_listing_id, parser_version FROM read_parquet(?)",
            [str(result.parquet_path)],
        ).fetchall()
    assert sorted(rows) == [("9001", PARSER_VERSION), ("9002", PARSER_VERSION)]
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["excluded_fixture_snapshots"] == 1
    assert report["metrics"]["parse_success_rate"] == 1.0
    assert report["metrics"]["semantic_class_counts"] == {
        "MULTI_UNIT": 1,
        "PROJECT_AD": 0,
        "SINGLE_UNIT": 1,
        "UNCERTAIN": 0,
    }
    with result.audit_sample_path.open(encoding="utf-8-sig", newline="") as file:
        audit_rows = list(csv.DictReader(file))
    assert len(audit_rows) == 2
    assert all(row["manual_listing_type"] == "" for row in audit_rows)
    assert all(row["manual_notes"] == "" for row in audit_rows)

    comparison_result = build_mogi_semantic_batch(
        database_path=database,
        raw_store=raw_store,
        interim_dir=tmp_path / "interim",
        reports_dir=tmp_path / "reports",
        max_listings=10,
        audit_sample_size=2,
        batch_id="test-comparison",
        baseline_report_path=result.report_path,
        clock=lambda: FIXED_TIME,
    )
    comparison_report = json.loads(
        comparison_result.report_path.read_text(encoding="utf-8")
    )
    comparison = comparison_report["before_after_comparison"]
    assert comparison["classification_changes"] == []
    assert all(item["delta"] == 0 for item in comparison["metrics"])


def test_batch_hard_limit() -> None:
    with pytest.raises(ValueError, match="between 1 and 800"):
        build_mogi_semantic_batch(
            database_path="unused.duckdb",
            raw_store=RawPayloadStore("unused"),
            max_listings=801,
        )


def parse_fixture(name: str, listing_id: str):
    return parse_body((FIXTURES / name).read_bytes(), listing_id)


def parse_body(body: bytes, listing_id: str):
    return parse_mogi_snapshot(
        body,
        snapshot_id="snapshot",
        payload_sha256="a" * 64,
        source_listing_id=listing_id,
        url=f"https://mogi.vn/test/listing-id{listing_id}",
        crawl_timestamp=FIXED_TIME,
    )
