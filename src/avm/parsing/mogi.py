"""Mogi extraction with explicit primary, project, and location regions."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from urllib.parse import parse_qs, urljoin, urlparse

from bs4 import BeautifulSoup, Tag

from avm.parsing.models import ParsedListing
from avm.parsing.normalization import (
    enrich_area_from_text,
    normalize_area,
    normalize_count,
    normalize_price,
)
from avm.parsing.quality import (
    classify_listing,
    compare_area_with_text,
    compare_bathrooms_with_text,
    compare_bedrooms_with_text,
    compare_price_with_text,
    detect_out_of_scope_candidate,
    extract_area_mentions,
    extract_bathroom_mentions,
    extract_bedroom_mentions,
    extract_potential_bedrooms,
    extract_price_mentions,
    parser_failure_reasons,
    price_compatibility_reasons,
)

PARSER_VERSION = "mogi-v1.2.0"
COORDINATE_SOURCE = "MOGI_GOOGLE_MAP_EMBED"

_AREA_KEYS = ("diện tích sử dụng", "diện tích", "diện tích căn hộ")
_BEDROOM_KEYS = ("phòng ngủ", "số phòng ngủ")
_BATHROOM_KEYS = ("nhà tắm", "phòng tắm", "toilet", "wc")
_PROJECT_KEYS = ("dự án", "tên dự án")
_PUBLISHED_KEYS = ("ngày đăng", "ngày cập nhật")
_DEVELOPER_KEYS = ("chủ đầu tư", "đơn vị phát triển")
_PROJECT_LOCATION_KEYS = ("vị trí", "địa chỉ dự án", "khu vực")
_PROJECT_YEAR_KEYS = ("năm bàn giao", "năm hoàn thành", "năm xây dựng")
_PROJECT_ID = re.compile(r"-prj(\d+)(?:/|$|[?#])", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _ProjectFields:
    name: str | None = None
    url: str | None = None
    project_id: str | None = None
    source: str | None = None
    developer: str | None = None
    location: str | None = None
    year: str | None = None
    attributes: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class _CoordinateFields:
    latitude: float | None = None
    longitude: float | None = None
    source: str | None = None
    valid: bool = False
    hanoi_plausible: bool | None = None


def parse_mogi_snapshot(
    body: bytes,
    *,
    snapshot_id: str,
    payload_sha256: str,
    source_listing_id: str | None,
    url: str,
    crawl_timestamp: datetime,
) -> ParsedListing:
    """Parse one replayed Mogi detail body without crossing region boundaries."""

    soup = BeautifulSoup(body, "html.parser")
    main = _primary_listing_region(soup)
    title = _text(main.select_one(":scope > .title, h1.title, h1")) if main else None
    description = _introduction_text(main)
    price_raw = (
        _text(main.select_one(":scope > .price, [data-role='price']"))
        if main
        else None
    )
    location = (
        _text(main.select_one(":scope > .address, [data-role='location']"))
        if main
        else None
    )
    attributes = _extract_attributes(main)
    attribute_map = {_key(key): value for key, value in attributes}

    area_raw = _first_attribute(attribute_map, _AREA_KEYS)
    bedrooms_raw = _first_attribute(attribute_map, _BEDROOM_KEYS)
    bathrooms_raw = _first_attribute(attribute_map, _BATHROOM_KEYS)
    published_at_raw = _first_attribute(attribute_map, _PUBLISHED_KEYS)
    project = _extract_project(soup, page_url=url)
    if project.name is None:
        attribute_project = _first_attribute(attribute_map, _PROJECT_KEYS)
        project = replace(
            project,
            name=attribute_project,
            source="MOGI_PRIMARY_ATTRIBUTE" if attribute_project else project.source,
        )
    coordinates = _extract_coordinates(soup)

    main_listing_text = _main_listing_text(title, attributes, description)
    price = normalize_price(price_raw)
    area = enrich_area_from_text(normalize_area(area_raw), main_listing_text)
    bedrooms = normalize_count(bedrooms_raw)
    potential_bedrooms = max(
        extract_potential_bedrooms(main_listing_text), default=None
    )
    bathrooms = normalize_count(bathrooms_raw)
    price_audit = compare_price_with_text(price, main_listing_text)
    area_audit = compare_area_with_text(area, main_listing_text)
    bedroom_audit = compare_bedrooms_with_text(bedrooms, main_listing_text)
    bathroom_audit = compare_bathrooms_with_text(bathrooms, main_listing_text)
    price_mentions = extract_price_mentions(main_listing_text)
    area_mentions = extract_area_mentions(main_listing_text)
    bedroom_mentions = extract_bedroom_mentions(main_listing_text)
    bathroom_mentions = extract_bathroom_mentions(main_listing_text)
    out_of_scope_candidate, out_of_scope_reasons = detect_out_of_scope_candidate(
        area=area, text=main_listing_text
    )
    classification = classify_listing(
        price=price,
        area=area,
        text=main_listing_text,
        price_text_audit=price_audit,
        area_text_audit=area_audit,
        bedroom_text_audit=bedroom_audit,
        bathroom_text_audit=bathroom_audit,
        out_of_scope_candidate=out_of_scope_candidate,
        out_of_scope_reasons=out_of_scope_reasons,
    )
    failures = parser_failure_reasons(
        title=title,
        description=description,
        price=price,
        area=area,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        project=project.name,
        coordinate_source=coordinates.source,
        coordinate_valid=coordinates.valid,
        coordinate_hanoi_plausible=coordinates.hanoi_plausible,
        classification=classification,
        price_text_audit=price_audit,
        area_text_audit=area_audit,
        bedroom_text_audit=bedroom_audit,
        bathroom_text_audit=bathroom_audit,
        out_of_scope_candidate=out_of_scope_candidate,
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
        main_listing_text_raw=main_listing_text or None,
        price_raw=price_raw,
        area_raw=area_raw,
        bedrooms_raw=bedrooms_raw,
        bathrooms_raw=bathrooms_raw,
        project_raw=project.name,
        project_name_raw=project.name,
        project_url=project.url,
        project_id_raw=project.project_id,
        project_source=project.source,
        developer_raw=project.developer,
        project_location_raw=project.location,
        project_year_raw=project.year,
        project_attributes=project.attributes,
        location_raw=location,
        latitude=coordinates.latitude,
        longitude=coordinates.longitude,
        coordinate_source=coordinates.source,
        coordinate_valid=coordinates.valid,
        coordinate_hanoi_plausible=coordinates.hanoi_plausible,
        raw_attributes=attributes,
        price=price,
        area=area,
        bedrooms=bedrooms,
        potential_bedrooms=potential_bedrooms,
        bathrooms=bathrooms,
        listing_classification=classification,
        out_of_scope_candidate=out_of_scope_candidate,
        out_of_scope_reasons=out_of_scope_reasons,
        price_text_audit=price_audit,
        area_text_audit=area_audit,
        bedroom_text_audit=bedroom_audit,
        bathroom_text_audit=bathroom_audit,
        price_mentions_raw=price_mentions,
        area_mentions_raw=area_mentions,
        bedroom_mentions=bedroom_mentions,
        bathroom_mentions=bathroom_mentions,
        price_compatibility_reasons=price_compatibility_reasons(
            price, main_listing_text
        ),
        failure_reasons=failures,
    )


def _primary_listing_region(soup: BeautifulSoup) -> Tag | None:
    return soup.select_one(
        ".property-detail-main .main-info, .property-detail .main-info, .main-info"
    )


def _introduction_text(main: Tag | None) -> str | None:
    if main is None:
        return None
    introduction = main.select_one(
        ":scope > .info-content-body, [data-role='description'], "
        "[itemprop='description']"
    )
    return _text(introduction, separator="\n")


def _main_listing_text(
    title: str | None,
    attributes: tuple[tuple[str, str], ...],
    description: str | None,
) -> str:
    parts = [title] if title else []
    parts.extend(f"{key}: {value}" for key, value in attributes)
    if description:
        parts.append(description)
    return "\n".join(parts)


def _extract_attributes(root: Tag | None) -> tuple[tuple[str, str], ...]:
    if root is None:
        return ()
    attributes: list[tuple[str, str]] = []
    for node in root.select(".info-attrs .info-attr, [data-role='attribute']"):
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


def _extract_project(soup: BeautifulSoup, *, page_url: str) -> _ProjectFields:
    container = soup.select_one(".project-info, [data-role='project']")
    project_attributes = _extract_attributes(container)
    project_map = {_key(key): value for key, value in project_attributes}
    link = container.select_one("a[href]") if container else None
    source = "MOGI_PROJECT_SECTION" if link else None
    if link is None:
        link = soup.select_one(".internal-links a[href*='-prj']")
        if link is not None:
            source = "MOGI_INTERNAL_PRJ_LINK"
    href = str(link.get("href")) if link and link.get("href") else None
    project_url = urljoin(page_url, href) if href else None
    id_match = _PROJECT_ID.search(project_url or "")
    name = _project_name(_text(link)) if link else None
    if name is None and container is not None:
        name = _text(container.select_one(".project-name"))
    return _ProjectFields(
        name=name,
        url=project_url,
        project_id=f"prj{id_match.group(1)}" if id_match else None,
        source=source,
        developer=_first_attribute(project_map, _DEVELOPER_KEYS),
        location=_first_attribute(project_map, _PROJECT_LOCATION_KEYS),
        year=_first_attribute(project_map, _PROJECT_YEAR_KEYS),
        attributes=project_attributes,
    )


def _extract_coordinates(soup: BeautifulSoup) -> _CoordinateFields:
    for node in soup.find_all(["iframe", "embed"]):
        for attribute in ("src", "data-src"):
            raw_url = node.get(attribute)
            if not isinstance(raw_url, str) or "google.com/maps" not in raw_url:
                continue
            query = parse_qs(urlparse(raw_url).query).get("q", [])
            if not query:
                return _CoordinateFields(source=COORDINATE_SOURCE)
            coordinates = _coordinate_pair(query[0])
            if coordinates is None:
                return _CoordinateFields(source=COORDINATE_SOURCE)
            latitude, longitude = coordinates
            valid = -90 <= latitude <= 90 and -180 <= longitude <= 180
            plausible = (
                20.5 <= latitude <= 21.5 and 105.2 <= longitude <= 106.3
                if valid
                else None
            )
            return _CoordinateFields(
                latitude=latitude,
                longitude=longitude,
                source=COORDINATE_SOURCE,
                valid=valid,
                hanoi_plausible=plausible,
            )
    return _CoordinateFields()


def _coordinate_pair(value: str) -> tuple[float, float] | None:
    match = re.fullmatch(
        r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", value
    )
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2))


def _project_name(value: str | None) -> str | None:
    if value is None:
        return None
    return value.removeprefix("Căn hộ ").strip() or None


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
