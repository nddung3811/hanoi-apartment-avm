from datetime import UTC, datetime
from pathlib import Path

import duckdb

from avm.canonical import (
    build_canonical_rows,
    build_quality_report,
    normalize_district,
    write_canonical_parquet,
)


def _card(listing_id: str = "1", **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "source": "mogi",
        "source_listing_id": listing_id,
        "listing_url": f"https://mogi.vn/listing-{listing_id}",
        "title_raw": "Căn hộ Hà Nội",
        "asking_price_vnd": 5_000_000_000,
        "area_m2": 70.0,
        "bedrooms": 2,
        "bathrooms": 2,
        "location_raw": "Quận Cầu Giấy, Hà Nội",
        "published_at_raw": "01/01/2026",
        "crawl_timestamp_raw": "2026-09-14 15:00:00+07",
        "parser_version": "mogi-card-v1.1.0",
        "asking_price_per_m2": 5_000_000_000 / 70,
        "missing_price": False,
        "implausible_price": False,
        "missing_area": False,
        "implausible_area": False,
        "missing_bedrooms": False,
        "suspicious_bedrooms": False,
        "suspicious_bathrooms": False,
        "suspicious_price_per_m2": False,
        "duplicated_source_listing": False,
        "malformed_listing": False,
    }
    row.update(overrides)
    return row


def test_normalize_district_aliases() -> None:
    assert normalize_district("Quận Cầu Giấy, Hà Nội") == "Cầu Giấy"
    assert normalize_district("quan-cau-giay") == "Cầu Giấy"
    assert normalize_district("Huyện Gia Lâm, Hà Nội") == "Gia Lâm"


def test_canonical_includes_card_only_and_excludes_bad_target() -> None:
    rows = build_canonical_rows(
        [
            _card("good"),
            _card("bad", implausible_price=True, asking_price_vnd=90_000),
        ]
    )
    good, bad = rows
    assert good.included
    assert good.quality_status == "INCLUDED_CARD_ONLY"
    assert good.asking_price_log is not None
    assert good.district == "Cầu Giấy"
    assert not bad.included
    assert bad.primary_exclusion_reason == "PARSER_ERROR"


def test_detail_exclusion_does_not_infer_labels_for_other_cards() -> None:
    rows = build_canonical_rows(
        [_card("multi"), _card("unknown")],
        {
            "multi": {
                "parser_version": "mogi-v1.2.0",
                "predicted_listing_type": "MULTI_UNIT",
                "out_of_scope_candidate": False,
                "price_semantics": "EXACT_TOTAL",
                "area_semantics": "EXACT",
                "price_text_audit": "MULTIPLE_VALUES",
                "area_text_audit": "MULTIPLE_VALUES",
                "bedroom_text_audit": "MULTIPLE_VALUES",
                "bathroom_text_audit": "MATCH",
                "classification_reasons_json": "[]",
                "failure_reasons_json": "[]",
                "preliminarily_usable": False,
            }
        },
    )
    assert rows[0].primary_exclusion_reason == "MULTI_UNIT"
    assert rows[1].included
    assert not rows[1].has_detail_validation


def test_canonical_parquet_schema_and_audit_view(tmp_path: Path) -> None:
    rows = build_canonical_rows([_card()])
    path = tmp_path / "canonical.parquet"
    write_canonical_parquet(rows, path, included_only=True)
    with duckdb.connect() as connection:
        columns = [
            row[0]
            for row in connection.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]
            ).fetchall()
        ]
        count = connection.execute(
            "SELECT COUNT(*) FROM read_parquet(?)", [str(path)]
        ).fetchone()
    assert count == (1,)
    assert {"asking_price_log", "district", "quality_status"} <= set(columns)


def test_quality_report_has_funnel_and_exclusion_counts() -> None:
    rows = build_canonical_rows([_card("good"), _card("bad", missing_area=True)])
    report = build_quality_report(
        rows,
        source_cards=Path("cards.parquet"),
        source_quality=Path("quality.parquet"),
        source_detail=None,
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert report["row_counts"]["audit_rows"] == 2
    assert report["row_counts"]["canonical_rows"] == 1
    assert "PARSER_ERROR" in report["exclusion_reasons"]
    assert report["attrition_funnel"]["canonical_v0_1_rows"] == 1
