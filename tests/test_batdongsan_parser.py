from pathlib import Path

import pytest

from avm.parsing.batdongsan import BatdongsanDetailParser

FIXTURES = Path(__file__).parent / "fixtures"
URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu/test-pr12345678"


def test_normal_listing_ignores_recommendation_cards() -> None:
    record = BatdongsanDetailParser().parse(
        (FIXTURES / "batdongsan_detail_primary.html").read_bytes(), url=URL
    )

    assert record.listing_id == "12345678"
    assert record.asking_price_vnd == 7_600_000_000
    assert record.area_m2 == 80
    assert record.bedrooms == 3
    assert record.bathrooms == 2
    assert record.project == "Ecolife Capitol"
    assert record.district == "Quận Cầu Giấy"
    assert record.ward == "Phường Trung Hòa"
    assert record.floor == "25"
    assert record.legal_status == "Sổ hồng"
    assert record.furniture == "Full nội thất"
    assert record.balcony_orientation == "SE"
    assert record.latitude == 21.015
    assert record.longitude == 105.81
    assert record.posting_date == "2026-09-14"
    assert record.multi_unit_listing is False
    assert "3 tỷ" not in (record.description or "")


def test_multi_unit_listing_uses_only_primary_description() -> None:
    record = BatdongsanDetailParser().parse(
        (FIXTURES / "batdongsan_detail_multi.html").read_bytes(),
        url="https://batdongsan.com.vn/example-pr87654321",
    )

    assert record.multi_unit_listing is True
    assert "explicit:quy_can" in record.multi_unit_evidence
    assert "multiple_distinct_areas" in record.multi_unit_evidence
    assert "multiple_distinct_prices" in record.multi_unit_evidence


def test_missing_optional_fields_and_json_ld_fallback() -> None:
    html = """
    <div class='re__pr-container'>
      <div class='re__pr-info'><h1>Listing tối giản</h1></div>
    </div>
    """
    record = BatdongsanDetailParser().parse(html, url=URL)

    assert record.title == "Listing tối giản"
    assert record.asking_price_vnd is None
    assert record.project is None
    assert record.latitude is None
    assert "missing_price" in record.parser_warnings
    assert "missing_area" in record.parser_warnings


def test_malformed_or_missing_primary_data_fails_explicitly() -> None:
    with pytest.raises(ValueError, match="primary listing container"):
        BatdongsanDetailParser().parse("<html></html>", url=URL)


def test_parser_is_deterministic_and_records_sources() -> None:
    body = (FIXTURES / "batdongsan_detail_primary.html").read_bytes()
    parser = BatdongsanDetailParser()

    first = parser.parse(body, url=URL)
    second = parser.parse(body, url=URL)

    assert first == second
    assert first.source_fields["price"] == "primary_dom"
    assert first.source_fields["posting_date"] == "json_ld"
    assert first.source_fields["coordinates"] == "embedded_state"


@pytest.mark.parametrize(
    ("fixture_name", "district", "ward"),
    [
        (
            "batdongsan_detail_binh_duong_city_district.html",
            "Thành phố Thủ Dầu Một",
            "Phường Phú Cường",
        ),
        (
            "batdongsan_detail_khanh_hoa_city_district.html",
            "Thành phố Nha Trang",
            "Phường Vĩnh Hải",
        ),
        (
            "batdongsan_detail_hcm_city_district.html",
            "Thành phố Thủ Đức",
            "Phường Hiệp Bình Chánh",
        ),
    ],
)
def test_city_named_district_is_extracted_with_parent_city_context(
    fixture_name: str, district: str, ward: str
) -> None:
    record = BatdongsanDetailParser().parse(
        (FIXTURES / fixture_name).read_bytes(), url=URL
    )

    assert record.district == district
    assert record.ward == ward
    assert district in (record.full_location or "")
    assert record.parser_version == "batdongsan-detail-prototype-v0.1.5"


def test_ambiguous_thanh_pho_name_is_not_promoted_to_district() -> None:
    record = BatdongsanDetailParser().parse(
        (FIXTURES / "batdongsan_detail_ambiguous_city_district.html").read_bytes(),
        url=URL,
    )

    assert record.district is None
    assert record.full_location == "Phường Tân Phú, Thành phố Tân Phú"


def test_repeated_municipal_city_breadcrumb_is_not_promoted_to_district() -> None:
    record = BatdongsanDetailParser().parse(
        (
            FIXTURES
            / "batdongsan_detail_municipality_duplicate_context.html"
        ).read_bytes(),
        url=URL,
    )

    assert record.district is None


def test_city_named_after_its_province_is_supported_only_for_known_pair() -> None:
    record = BatdongsanDetailParser().parse(
        (FIXTURES / "batdongsan_detail_tay_ninh_same_name_city.html").read_bytes(),
        url=URL,
    )

    assert record.district == "Thành phố Tây Ninh"


def test_unverified_same_name_province_is_not_promoted_to_district() -> None:
    html = """
    <div class='re__pr-container'>
      <div class='re__pr-info'>
        <div class='re__pr-short-description'>
          Phường X, Thành phố Đồng Nai, Đồng Nai
        </div>
      </div>
    </div>
    """
    record = BatdongsanDetailParser().parse(html, url=URL)

    assert record.district is None


@pytest.mark.parametrize(
    ("fixture_name", "district"),
    [
        (
            "batdongsan_detail_binh_duong_parenthetical_context.html",
            "Thành phố Thuận An",
        ),
        (
            "batdongsan_detail_khanh_hoa_parenthetical_context.html",
            "Thành phố Nha Trang",
        ),
    ],
)
def test_city_district_allows_parenthetical_administrative_context(
    fixture_name: str, district: str
) -> None:
    record = BatdongsanDetailParser().parse(
        (FIXTURES / fixture_name).read_bytes(), url=URL
    )

    assert record.district == district


def test_multiple_city_candidates_and_ad_text_stay_unresolved() -> None:
    parser = BatdongsanDetailParser()
    ambiguous = parser.parse(
        (
            FIXTURES
            / "batdongsan_detail_city_district_ambiguous_candidates.html"
        ).read_bytes(),
        url=URL,
    )
    contaminated = parser.parse(
        (FIXTURES / "batdongsan_detail_city_district_ad_text.html").read_bytes(),
        url=URL,
    )

    assert ambiguous.district is None
    assert contaminated.district is None
