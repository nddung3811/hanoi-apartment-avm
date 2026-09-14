from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from bs4 import BeautifulSoup

from avm.parsing.detail_features import (
    DetailFeatureInput,
    audit_detail_features,
    build_v03_rows,
    extract_mogi_detail_features,
)

FIXTURE = Path(__file__).parent / "fixtures" / "mogi_detail_features.html"


def _fixture_input() -> DetailFeatureInput:
    soup = BeautifulSoup(FIXTURE.read_text(encoding="utf-8"), "html.parser")
    return DetailFeatureInput(
        source="mogi",
        source_listing_id="fixture-1",
        url="https://mogi.vn/fixture-1",
        crawl_timestamp=datetime(2026, 9, 14, tzinfo=UTC),
        title_raw=soup.find("h1").get_text(" ", strip=True),
        description_raw=soup.select_one("#introduction").get_text(" ", strip=True),
        raw_attributes=tuple(
            (node["data-key"], node.get_text(" ", strip=True))
            for node in soup.select("[data-key]")
        ),
    )


def test_feature_fixture_extracts_values_and_provenance() -> None:
    row = extract_mogi_detail_features(_fixture_input())
    assert row["floor_number"] == 25
    assert row["floor_band"] == "UNKNOWN"
    assert row["floor_source"] == "TITLE_EXPLICIT"
    assert row["tower_canonical_candidate"] == "CT2"
    assert row["tower_source"] == "TITLE_EXPLICIT"
    assert row["legal_status"] == "SO_HONG"
    assert row["legal_source"] == "STRUCTURED_ATTRIBUTE"
    assert row["furniture"] == "FULL"
    assert row["condition"] == "RENOVATED"
    assert row["door_direction"] == "SE"
    assert row["balcony_direction"] == "NW"
    assert row["view_category"] == "LAKE"
    assert row["corner_unit"] is True
    assert row["multiple_exposure"] is True


def test_missing_text_does_not_create_false_boolean_or_ambiguous_value() -> None:
    row = extract_mogi_detail_features(
        DetailFeatureInput(
            source="mogi",
            source_listing_id="missing",
            url="https://mogi.vn/missing",
            crawl_timestamp=datetime(2026, 9, 14, tzinfo=UTC),
            title_raw="Căn hộ cần bán",
            description_raw="View đẹp, nội thất cao cấp.",
            raw_attributes=(),
        )
    )
    assert row["floor_number"] is None
    assert row["legal_status"] == "UNKNOWN"
    assert row["furniture"] == "UNKNOWN"
    assert row["view_category"] == "UNKNOWN"
    assert row["corner_unit"] is None
    assert row["multiple_exposure"] is None


def test_explicit_conflict_is_unknown_and_reported() -> None:
    parsed = SimpleNamespace(
        source="mogi",
        source_listing_id="conflict",
        url="https://mogi.vn/conflict",
        crawl_timestamp=datetime(2026, 9, 14, tzinfo=UTC),
        title_raw="Căn hộ",
        description_raw="Full nội thất nhưng nội thất cơ bản, sổ đỏ và sổ hồng.",
        raw_attributes=(),
    )
    row = extract_mogi_detail_features(parsed)
    assert row["furniture"] == "UNKNOWN"
    assert row["legal_status"] == "UNKNOWN"
    assert "furniture" in row["feature_ambiguous_flags"]
    assert "legal" in row["feature_ambiguous_flags"]
    report = audit_detail_features([row])
    assert report["coverage"]["furniture"]["ambiguous_or_conflict_rows"] == 1


def test_v03_join_is_deterministic_and_preserves_missing_detail_as_unknown() -> None:
    base = {
        "source": "mogi",
        "source_listing_id": "1",
        "title_raw": "Căn hộ",
    }
    extracted = extract_mogi_detail_features(_fixture_input())
    extracted["source_listing_id"] = "1"
    first = build_v03_rows([base], [extracted])
    second = build_v03_rows([base], [extracted])
    assert first == second
    assert first[0]["legal_status"] == "SO_HONG"
    missing = build_v03_rows(
        [{**base, "source_listing_id": "missing"}], [extracted]
    )[0]
    assert missing["detail_feature_available"] is False
    assert missing["legal_status"] == "UNKNOWN"
    assert missing["corner_unit"] is None
