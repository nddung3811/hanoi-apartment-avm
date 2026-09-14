from datetime import UTC, datetime
from pathlib import Path

from avm.parsing.models import AreaSemantics, PriceSemantics
from avm.parsing.mogi_cards import CARD_PARSER_VERSION, MogiListingCardParser

FIXTURES = Path(__file__).parent / "fixtures"
FIXED_TIME = datetime(2026, 9, 14, 3, 0, tzinfo=UTC)


def test_card_parser_extracts_fields_and_provenance() -> None:
    parser = MogiListingCardParser()
    cards = parser.parse(
        (FIXTURES / "mogi_category_cards.html").read_bytes(),
        discovery_url="https://mogi.vn/ha-noi/mua-can-ho-chung-cu",
        discovery_snapshot_id="discovery-snapshot-1",
        page_or_cursor="1",
        crawl_timestamp=FIXED_TIME,
    )

    assert len(cards) == 2
    first, second = cards
    assert first.source == "mogi"
    assert first.discovery_snapshot_id == "discovery-snapshot-1"
    assert first.source_listing_id_raw == "22752905"
    assert first.rank_on_page == 1
    assert first.parser_version == CARD_PARSER_VERSION
    assert first.asking_price_raw == "5 tỷ 800 triệu"
    assert first.asking_price.value_vnd == 5_800_000_000
    assert first.asking_price.semantics is PriceSemantics.EXACT_TOTAL
    assert first.area_raw == "110 m²"
    assert first.area.value_m2 == 110
    assert first.area.semantics is AreaSemantics.EXACT
    assert first.bedrooms == 3
    assert first.bathrooms == 2
    assert first.location_raw == "Quận Cầu Giấy, Hà Nội"
    assert first.project_candidate_raw == "Dự án mẫu"
    assert first.published_at_raw == "Hôm qua"
    assert first.thumbnail_url == "https://mogi.vn/images/thumb-22752905.jpg"
    assert first.promoted_flag_raw == "true"

    assert second.source_listing_id_raw == "22750972"
    assert second.asking_price.semantics is PriceSemantics.NEGOTIABLE
    assert second.area.value_m2 is None
    assert second.bedrooms is None
    assert second.bathrooms is None
    assert second.rank_on_page == 2


def test_card_parser_is_deterministic_and_skips_malformed_cards() -> None:
    parser = MogiListingCardParser()
    body = (FIXTURES / "mogi_category_cards.html").read_bytes()
    kwargs = {
        "discovery_url": "https://mogi.vn/ha-noi/mua-can-ho-chung-cu",
        "crawl_timestamp": FIXED_TIME,
    }
    assert parser.parse(body, **kwargs) == parser.parse(body, **kwargs)


def test_card_parser_extracts_mogi_production_shape() -> None:
    parser = MogiListingCardParser()
    cards = parser.parse(
        (FIXTURES / "mogi_category_real_shape.html").read_bytes(),
        discovery_url="https://mogi.vn/ha-noi/mua-can-ho-chung-cu",
        page_or_cursor="1",
        crawl_timestamp=FIXED_TIME,
    )

    assert len(cards) == 2
    assert cards[0].source_listing_id_raw == "900001"
    assert cards[0].asking_price.value_vnd == 5_800_000_000
    assert cards[0].area.value_m2 == 70
    assert cards[0].bedrooms == 2
    assert cards[0].bathrooms == 2
    assert cards[0].location_raw == "Quận Cầu Giấy, Hà Nội"
    assert cards[0].published_at_raw == "Hôm nay"
    assert cards[0].thumbnail_url == "https://mogi.vn/images/example-1.jpg"
    assert cards[0].promoted_flag_raw is None
    assert cards[1].asking_price.value_vnd is None

    pagination = parser.parse_pagination(
        (FIXTURES / "mogi_category_real_shape.html").read_bytes(),
        discovery_url="https://mogi.vn/ha-noi/mua-can-ho-chung-cu",
    )
    assert pagination.page_size == 2
    assert pagination.next_url == "https://mogi.vn/ha-noi/mua-can-ho-chung-cu?cp=2"


def test_pagination_parser_reads_explicit_signals_without_following_links() -> None:
    parser = MogiListingCardParser()
    pagination = parser.parse_pagination(
        (FIXTURES / "mogi_category_cards.html").read_bytes(),
        discovery_url="https://mogi.vn/ha-noi/mua-can-ho-chung-cu",
    )

    assert pagination.current_page is None
    assert pagination.next_url == "https://mogi.vn/ha-noi/mua-can-ho-chung-cu?cp=2"
    assert pagination.total_pages == 9
    assert pagination.total_listings == 128
    assert pagination.page_size == 3


def test_pagination_parser_reads_cp_page_number() -> None:
    parser = MogiListingCardParser()
    pagination = parser.parse_pagination(
        (FIXTURES / "mogi_category_cards.html").read_bytes(),
        discovery_url="https://mogi.vn/ha-noi/mua-can-ho-chung-cu?cp=2",
    )
    assert pagination.current_page == 2
