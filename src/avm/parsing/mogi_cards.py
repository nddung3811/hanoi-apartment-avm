"""Conservative parsing of Mogi listing cards from discovery-page HTML."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import parse_qs, urljoin, urlparse

from bs4 import BeautifulSoup, Tag

from avm.parsing.models import AreaNormalization, PriceNormalization
from avm.parsing.normalization import normalize_area, normalize_price
from avm.parsing.quality import (
    extract_area_mentions,
    extract_bathroom_mentions,
    extract_bedroom_mentions,
    extract_price_mentions,
)

CARD_PARSER_VERSION = "mogi-card-v1.1.0"
_LISTING_ID_PATTERN = re.compile(r"-id(\d+)(?:/)?$", re.IGNORECASE)
_PAGE_PATTERN = re.compile(r"(?:page|trang|cp)[=/:\s]+(\d+)", re.IGNORECASE)
_TOTAL_PAGES_PATTERN = re.compile(
    r"(?:trang|page)\s*(?:\d+)\s*(?:/|trên|of)\s*(\d+)", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class MogiListingCard:
    """One card-level observation with discovery provenance."""

    source: str
    discovery_snapshot_id: str | None
    discovery_url: str
    page_or_cursor: str | None
    rank_on_page: int
    crawl_timestamp: datetime
    listing_url: str
    source_listing_id_raw: str | None
    parser_version: str
    title_raw: str | None
    asking_price_raw: str | None
    asking_price: PriceNormalization
    area_raw: str | None
    area: AreaNormalization
    bedrooms: int | None
    bathrooms: int | None
    location_raw: str | None
    project_candidate_raw: str | None
    published_at_raw: str | None
    thumbnail_url: str | None
    promoted_flag_raw: str | None


@dataclass(frozen=True, slots=True)
class MogiPagination:
    """Pagination signals visible in one discovery HTML snapshot."""

    current_page: int | None
    next_url: str | None
    total_pages: int | None
    total_listings: int | None
    page_size: int | None


class MogiListingCardParser:
    """Parse only listing-card fields and never invoke the detail parser."""

    _CARD_SELECTORS = (
        "[data-role='listing-card']",
        ".listing-card",
        ".property-card",
        ".list-item",
        ".property-listing > ul.props > li",
    )

    def parse(
        self,
        body: bytes,
        *,
        discovery_url: str,
        discovery_snapshot_id: str | None = None,
        page_or_cursor: str | None = None,
        crawl_timestamp: datetime | None = None,
    ) -> tuple[MogiListingCard, ...]:
        """Return cards with rank determined by DOM order."""

        soup = BeautifulSoup(body, "html.parser")
        timestamp = _utc(crawl_timestamp or datetime.now(UTC))
        cards = self._card_nodes(soup)
        parsed: list[MogiListingCard] = []
        seen_urls: set[str] = set()
        for node in cards:
            listing_url = _listing_url(node, discovery_url)
            if listing_url is None or listing_url in seen_urls:
                continue
            seen_urls.add(listing_url)
            text = _text(node)
            price_raw = _field_text(node, (".price", "[data-role='price']"))
            if price_raw is None:
                price_raw = _first_match(extract_price_mentions(text))
            area_raw = _field_text(
                node,
                (
                    ".area",
                    "[data-role='area']",
                    ".prop-attr > li:first-child",
                ),
            )
            if area_raw is None:
                area_raw = _first_match(extract_area_mentions(text))
            bedrooms = _first_value(extract_bedroom_mentions(text))
            bathrooms = _first_value(extract_bathroom_mentions(text))
            parsed.append(
                MogiListingCard(
                    source="mogi",
                    discovery_snapshot_id=discovery_snapshot_id,
                    discovery_url=discovery_url,
                    page_or_cursor=page_or_cursor,
                    rank_on_page=len(parsed) + 1,
                    crawl_timestamp=timestamp,
                    listing_url=listing_url,
                    source_listing_id_raw=_listing_id(listing_url),
                    parser_version=CARD_PARSER_VERSION,
                    title_raw=_field_text(
                        node, ("h2", "h3", ".title", "[data-role='title']")
                    )
                    or _link_text(node),
                    asking_price_raw=price_raw,
                    asking_price=normalize_price(price_raw),
                    area_raw=area_raw,
                    area=normalize_area(area_raw),
                    bedrooms=bedrooms,
                    bathrooms=bathrooms,
                    location_raw=_field_text(
                        node,
                        (
                            ".address",
                            ".location",
                            ".prop-addr",
                            "[data-role='location']",
                        ),
                    ),
                    project_candidate_raw=_field_text(
                        node,
                        (
                            ".project",
                            "[data-role='project']",
                        ),
                    ),
                    published_at_raw=_field_text(
                        node,
                        (
                            ".published",
                            ".date",
                            ".time",
                            ".prop-created",
                            "[data-role='published']",
                        ),
                    ),
                    thumbnail_url=_thumbnail_url(node, discovery_url),
                    promoted_flag_raw=_promoted_flag(node),
                )
            )
        return tuple(parsed)

    def parse_pagination(
        self, body: bytes, *, discovery_url: str
    ) -> MogiPagination:
        """Read explicit pagination links/attributes without following them."""

        soup = BeautifulSoup(body, "html.parser")
        current_page = _page_number(discovery_url)
        next_node = soup.select_one("a[rel='next'], [data-role='next'] a[href]")
        if next_node is None:
            current_page = current_page or 1
            next_node = next(
                (
                    link
                    for link in soup.select("a[href]")
                    if _is_next_page(link, discovery_url, current_page)
                ),
                None,
            )
        next_url = (
            urljoin(discovery_url, str(next_node.get("href")))
            if next_node is not None and next_node.get("href")
            else None
        )
        pagination = soup.select_one(
            "[data-role='pagination'], .pagination, nav[aria-label*='ag']"
        )
        page_text = _text(pagination) if pagination is not None else _text(soup)
        total_pages = _int_attr(
            pagination,
            ("data-total-pages", "data-pages"),
        )
        if total_pages is None and page_text:
            match = _TOTAL_PAGES_PATTERN.search(page_text)
            total_pages = int(match.group(1)) if match else None
        total_listings = _int_attr(
            soup.select_one("[data-role='listing-count'], [data-total-listings]"),
            ("data-total-listings", "data-count"),
        )
        page_size = len(self._card_nodes(soup)) or None
        return MogiPagination(
            current_page=current_page,
            next_url=next_url,
            total_pages=total_pages,
            total_listings=total_listings,
            page_size=page_size,
        )

    def _card_nodes(self, soup: BeautifulSoup) -> list[Tag]:
        for selector in self._CARD_SELECTORS:
            nodes = soup.select(selector)
            if nodes:
                return nodes
        return []


def _listing_url(node: Tag, base_url: str) -> str | None:
    for link in node.select("a[href]"):
        absolute = urljoin(base_url, str(link.get("href")))
        if _listing_id(absolute) is not None:
            return absolute.split("#", 1)[0]
    return None


def _listing_id(url: str) -> str | None:
    match = _LISTING_ID_PATTERN.search(urlparse(url).path)
    return match.group(1) if match else None


def _field_text(node: Tag, selectors: tuple[str, ...]) -> str | None:
    for selector in selectors:
        field = node.select_one(selector)
        value = _text(field)
        if value:
            return value
    return None


def _link_text(node: Tag) -> str | None:
    link = node.select_one("a[href]")
    return _text(link)


def _thumbnail_url(node: Tag, base_url: str) -> str | None:
    image = node.select_one("img[src], img[data-src]")
    if image is None:
        return None
    raw = image.get("data-src") or image.get("src")
    return urljoin(base_url, str(raw)) if raw else None


def _promoted_flag(node: Tag) -> str | None:
    for attribute in ("data-promoted", "data-sponsored", "data-priority"):
        value = node.get(attribute)
        if value is not None:
            return str(value)
    marker = node.select_one(
        ".promoted, .sponsored, [data-role='promoted'], [data-role='sponsored']"
    )
    return _text(marker) or None


def _text(node: object | None) -> str:
    if node is None or not hasattr(node, "get_text"):
        return ""
    return node.get_text(" ", strip=True)  # type: ignore[union-attr]


def _first_match(values: tuple[str, ...]) -> str | None:
    return values[0] if values else None


def _first_value(values: tuple[int, ...]) -> int | None:
    return values[0] if values else None


def _int_attr(node: Tag | None, attributes: tuple[str, ...]) -> int | None:
    if node is None:
        return None
    for attribute in attributes:
        raw = node.get(attribute)
        if raw is not None and str(raw).isdigit():
            return int(str(raw))
    return None


def _page_number(url: str) -> int | None:
    query = parse_qs(urlparse(url).query)
    for key in ("cp", "page"):
        value = query.get(key, [None])[0]
        if value and value.isdigit():
            return int(value)
    match = _PAGE_PATTERN.search(url)
    return int(match.group(1)) if match else None


def _is_next_page(node: Tag, discovery_url: str, current_page: int) -> bool:
    href = node.get("href")
    if not href:
        return False
    candidate = urljoin(discovery_url, str(href)).split("#", 1)[0]
    return (
        urlparse(candidate).path == urlparse(discovery_url).path
        and _page_number(candidate) == current_page + 1
    )


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
