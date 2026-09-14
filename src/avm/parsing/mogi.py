"""Mogi-specific extraction followed by portal-neutral semantic normalization."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from bs4 import BeautifulSoup

from avm.parsing.models import ParsedListing
from avm.parsing.normalization import normalize_area, normalize_count, normalize_price
from avm.parsing.quality import (
    classify_listing,
    compare_area_with_text,
    compare_bedrooms_with_text,
    compare_price_with_text,
    extract_area_mentions,
    extract_bedroom_mentions,
    extract_price_mentions,
    parser_failure_reasons,
)

PARSER_VERSION = "mogi-v1.0.0"

_AREA_KEYS = ("diện tích sử dụng", "diện tích", "diện tích căn hộ")
_BEDROOM_KEYS = ("phòng ngủ", "số phòng ngủ")
_BATHROOM_KEYS = ("nhà tắm", "phòng tắm", "toilet", "wc")
_PROJECT_KEYS = ("dự án", "tên dự án")
_PUBLISHED_KEYS = ("ngày đăng", "ngày cập nhật")


def parse_mogi_snapshot(
    body: bytes,
    *,
    snapshot_id: str,
    payload_sha256: str,
    source_listing_id: str | None,
    url: str,
    crawl_timestamp: datetime,
) -> ParsedListing:
    """Parse one replayed Mogi detail body without mutating raw evidence."""

    soup = BeautifulSoup(body, "html.parser")
    title = _text(soup.select_one(".main-info .title, h1.title, h1"))
    description = _text(
        soup.select_one(
            ".main-info .info-content-body, [data-role='description'], "
            "[itemprop='description']"
        ),
        separator="\n",
    )
    price_raw = _text(soup.select_one(".main-info > .price, [data-role='price']"))
    location = _text(soup.select_one(".main-info .address, [data-role='location']"))
    attributes = _extract_attributes(soup)
    attribute_map = {_key(key): value for key, value in attributes}

    area_raw = _first_attribute(attribute_map, _AREA_KEYS)
    bedrooms_raw = _first_attribute(attribute_map, _BEDROOM_KEYS)
    bathrooms_raw = _first_attribute(attribute_map, _BATHROOM_KEYS)
    project_raw = _first_attribute(attribute_map, _PROJECT_KEYS)
    published_at_raw = _first_attribute(attribute_map, _PUBLISHED_KEYS)

    price = normalize_price(price_raw)
    area = normalize_area(area_raw)
    bedrooms = normalize_count(bedrooms_raw)
    bathrooms = normalize_count(bathrooms_raw)
    searchable_text = "\n".join(part for part in (title, description) if part)
    price_audit = compare_price_with_text(price, searchable_text)
    area_audit = compare_area_with_text(area, searchable_text)
    bedroom_audit = compare_bedrooms_with_text(bedrooms, searchable_text)
    price_mentions = extract_price_mentions(searchable_text)
    area_mentions = extract_area_mentions(searchable_text)
    bedroom_mentions = extract_bedroom_mentions(searchable_text)
    classification = classify_listing(
        price=price,
        area=area,
        bedrooms=bedrooms,
        text=searchable_text,
        price_text_audit=price_audit,
        area_text_audit=area_audit,
        bedroom_text_audit=bedroom_audit,
    )
    failures = parser_failure_reasons(
        title=title,
        description=description,
        price=price,
        area=area,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        project=project_raw,
        classification=classification,
        price_text_audit=price_audit,
        area_text_audit=area_audit,
        bedroom_text_audit=bedroom_audit,
    )
    return ParsedListing(
        snapshot_id=snapshot_id,
        payload_sha256=payload_sha256,
        parser_version=PARSER_VERSION,
        source="mogi",
        source_listing_id=source_listing_id,
        url=url,
        crawl_timestamp=crawl_timestamp,
        published_at_raw=published_at_raw,
        title_raw=title,
        description_raw=description,
        price_raw=price_raw,
        area_raw=area_raw,
        bedrooms_raw=bedrooms_raw,
        bathrooms_raw=bathrooms_raw,
        project_raw=project_raw,
        location_raw=location,
        raw_attributes=attributes,
        price=price,
        area=area,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        listing_classification=classification,
        price_text_audit=price_audit,
        area_text_audit=area_audit,
        bedroom_text_audit=bedroom_audit,
        price_mentions_raw=price_mentions,
        area_mentions_raw=area_mentions,
        bedroom_mentions=bedroom_mentions,
        failure_reasons=failures,
    )


def _extract_attributes(soup: BeautifulSoup) -> tuple[tuple[str, str], ...]:
    attributes: list[tuple[str, str]] = []
    for node in soup.select(".info-attrs .info-attr, [data-role='attribute']"):
        name_node = node.select_one(".info-name, [data-role='attribute-name']")
        value_node = node.select_one(".info-value, [data-role='attribute-value']")
        if name_node is None or value_node is None:
            direct = node.find_all(["span", "div"], recursive=False)
            if len(direct) >= 2:
                name_node, value_node = direct[:2]
        name = _text(name_node)
        value = _text(value_node)
        if name and value:
            attributes.append((name, value))
    return tuple(attributes)


def _first_attribute(
    attributes: Mapping[str, str], aliases: tuple[str, ...]
) -> str | None:
    for alias in aliases:
        if alias in attributes:
            return attributes[alias]
    return None


def _key(value: str) -> str:
    return " ".join(value.lower().replace(":", "").split())


def _text(node: object | None, *, separator: str = " ") -> str | None:
    if node is None or not hasattr(node, "get_text"):
        return None
    value = node.get_text(separator, strip=True)  # type: ignore[union-attr]
    return value or None
