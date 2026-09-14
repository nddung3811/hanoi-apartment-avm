"""Deliberately small Mogi.vn acquisition adapter.

Only listing-reference discovery and response-shape validation live here.
Business fields are intentionally left untouched for later parsing work.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urldefrag, urlencode, urljoin, urlparse, urlunparse

from avm.acquisition.fetcher import FetchResult, HttpFetcher
from avm.acquisition.models import (
    DiscoveryObservation,
    FetchOutcome,
    ResponseClassification,
    StructuralCompleteness,
)
from avm.sources.base import SourceAdapter


class MogiAdapter(SourceAdapter):
    """Conservative adapter for one Hanoi apartment-sale discovery page."""

    DEFAULT_SEARCH_URL = "https://mogi.vn/ha-noi/mua-can-ho-chung-cu"
    MAX_DISCOVERY_PAGES = 2
    MAX_MVP_DISCOVERY_PAGES = 20
    MAX_MVP_UNIQUE_LISTINGS = 300
    MAX_DETAIL_PAGES = 30

    _LISTING_ID_PATTERN = re.compile(r"-id(\d+)/?$", re.IGNORECASE)
    _BLOCK_MARKERS = (
        "<title>access denied",
        "<title>just a moment",
        "cf-chl-",
        "/cdn-cgi/challenge-platform",
        "verify you are human",
        "unusual traffic",
        "request blocked",
    )
    _SOFT_404_MARKERS = (
        "tin đăng không tồn tại",
        "tin đăng đã hết hạn",
        "tin đã hết hạn",
        "không tìm thấy tin đăng",
        "property not found",
        "404 - not found",
    )

    def __init__(
        self,
        *,
        search_url: str = DEFAULT_SEARCH_URL,
        fetcher: HttpFetcher | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.search_url = search_url
        self.fetcher = fetcher or HttpFetcher()
        self._clock = clock or (lambda: datetime.now(UTC))

    @property
    def source_name(self) -> str:
        return "mogi"

    def discover(
        self,
        *,
        max_pages: int = 1,
        fetcher: HttpFetcher | None = None,
    ) -> Iterable[DiscoveryObservation]:
        """Discover references from the single approved smoke page."""

        _validate_limit(max_pages, self.MAX_DISCOVERY_PAGES)
        active_fetcher = fetcher or self.fetcher
        for page in range(1, max_pages + 1):
            discovery_url = self.discovery_url_for_page(page)
            response = active_fetcher.fetch(discovery_url)
            if (
                response.fetch_outcome is not FetchOutcome.SUCCESS
                or self.classify_discovery_response(response)
                is not ResponseClassification.VALID_DISCOVERY_PAGE
            ):
                return
            yield from self.discover_from_html(
                response.body or b"",
                discovery_url=discovery_url,
                page=page,
                discovered_at=response.fetched_at_utc,
            )

    def discover_from_html(
        self,
        body: bytes,
        *,
        discovery_url: str,
        page: int = 1,
        discovered_at: datetime | None = None,
    ) -> tuple[DiscoveryObservation, ...]:
        """Extract listing references from captured HTML without business parsing."""

        _validate_limit(page, self.MAX_DISCOVERY_PAGES)
        return self._discover_from_html(
            body,
            discovery_url=discovery_url,
            page=page,
            discovered_at=discovered_at,
        )

    def _discover_from_html(
        self,
        body: bytes,
        *,
        discovery_url: str,
        page: int,
        discovered_at: datetime | None,
    ) -> tuple[DiscoveryObservation, ...]:
        parser = _LinkParser()
        parser.feed(body.decode("utf-8", errors="replace"))
        timestamp = _utc(discovered_at or self._clock())
        observations: list[DiscoveryObservation] = []
        seen_urls: set[str] = set()
        for href in parser.hrefs:
            listing_url = _canonical_url(discovery_url, href)
            if (
                listing_url is None
                or not self._is_listing_url(listing_url)
                or listing_url in seen_urls
            ):
                continue
            seen_urls.add(listing_url)
            observations.append(
                DiscoveryObservation(
                    source=self.source_name,
                    discovered_at=timestamp,
                    listing_url=listing_url,
                    source_listing_id_raw=self.extract_raw_listing_id(listing_url),
                    discovery_url=discovery_url,
                    search_filter_params={
                        "acquisition_frame": "hanoi_apartment_sale"
                    },
                    sort_order=None,
                    page_or_cursor=str(page),
                    rank_on_page=len(observations) + 1,
                    promoted_flag_raw=None,
                )
            )
        return tuple(observations)

    def discover_mvp_from_html(
        self,
        body: bytes,
        *,
        discovery_url: str,
        page: int = 1,
        discovered_at: datetime | None = None,
    ) -> tuple[DiscoveryObservation, ...]:
        """Extract references for the separately bounded MVP card run."""

        _validate_limit(page, self.MAX_MVP_DISCOVERY_PAGES)
        return self._discover_from_html(
            body,
            discovery_url=discovery_url,
            page=page,
            discovered_at=discovered_at,
        )

    def discovery_url_for_mvp_page(self, page: int) -> str:
        """Build a page URL within the hard-bounded MVP frame."""

        _validate_limit(page, self.MAX_MVP_DISCOVERY_PAGES)
        if page == 1:
            return self.search_url
        parsed = urlparse(self.search_url)
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        query["cp"] = str(page)
        return urlunparse(parsed._replace(query=urlencode(query)))

    def has_next_mvp_discovery_page(self, body: bytes, *, current_page: int) -> bool:
        """Return whether the captured page explicitly links to its next page."""

        if current_page >= self.MAX_MVP_DISCOVERY_PAGES:
            return False
        parser = _LinkParser()
        parser.feed(body.decode("utf-8", errors="replace"))
        expected = self.discovery_url_for_mvp_page(current_page + 1)
        return any(
            _canonical_url(self.search_url, href) == expected
            for href in parser.hrefs
        )

    def extract_raw_listing_id(self, listing_url: str) -> str | None:
        """Return Mogi's exposed numeric ``id`` suffix without interpretation."""

        match = self._LISTING_ID_PATTERN.search(urlparse(listing_url).path)
        return match.group(1) if match else None

    def fetch_detail(
        self,
        observation: DiscoveryObservation,
        fetcher: HttpFetcher | None = None,
    ) -> FetchResult:
        """Fetch one detail through the shared sequential fetcher."""

        return (fetcher or self.fetcher).fetch(observation.listing_url)

    def classify_response(
        self, response: FetchResult
    ) -> ResponseClassification | None:
        """Classify a detail response using conservative structural signals."""

        if response.fetch_outcome is not FetchOutcome.SUCCESS:
            return None
        text = (response.body or b"").decode("utf-8", errors="replace").lower()
        if _contains_any(text, self._BLOCK_MARKERS):
            return ResponseClassification.BLOCK_OR_INTERSTITIAL
        if _contains_any(text, self._SOFT_404_MARKERS):
            return ResponseClassification.SOFT_404
        if not _is_html(response):
            return ResponseClassification.UNEXPECTED_CONTENT
        listing_id = self.extract_raw_listing_id(
            response.final_url or response.request_url
        )
        has_semantic_html = (
            "<html" in text
            and "application/ld+json" in text
            and '<meta property="og:' in text
        )
        if listing_id and listing_id in text and has_semantic_html:
            return ResponseClassification.VALID_LISTING
        return ResponseClassification.UNEXPECTED_CONTENT

    def classify_discovery_response(
        self, response: FetchResult
    ) -> ResponseClassification | None:
        """Classify the category page before extracting references."""

        if response.fetch_outcome is not FetchOutcome.SUCCESS:
            return None
        text = (response.body or b"").decode("utf-8", errors="replace").lower()
        if _contains_any(text, self._BLOCK_MARKERS):
            return ResponseClassification.BLOCK_OR_INTERSTITIAL
        if _contains_any(text, self._SOFT_404_MARKERS):
            return ResponseClassification.SOFT_404
        if not _is_html(response):
            return ResponseClassification.UNEXPECTED_CONTENT
        parser = _LinkParser()
        parser.feed(text)
        if "<html" in text and any(
            self._is_listing_url(_canonical_url(self.search_url, href) or "")
            for href in parser.hrefs
        ):
            return ResponseClassification.VALID_DISCOVERY_PAGE
        return ResponseClassification.UNEXPECTED_CONTENT

    def limit_detail_observations(
        self,
        observations: Sequence[DiscoveryObservation],
        max_details: int = 5,
    ) -> tuple[DiscoveryObservation, ...]:
        """Apply the hard manual-smoke detail cap."""

        _validate_limit(max_details, self.MAX_DETAIL_PAGES)
        return tuple(observations[:max_details])

    def discovery_url_for_page(self, page: int) -> str:
        """Build one of the two explicitly bounded category-page URLs."""

        _validate_limit(page, self.MAX_DISCOVERY_PAGES)
        if page == 1:
            return self.search_url
        parsed = urlparse(self.search_url)
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        query["cp"] = str(page)
        return urlunparse(parsed._replace(query=urlencode(query)))

    def has_next_discovery_page(self, body: bytes, *, current_page: int) -> bool:
        """Return whether the captured page explicitly links to the next page."""

        if current_page >= self.MAX_DISCOVERY_PAGES:
            return False
        parser = _LinkParser()
        parser.feed(body.decode("utf-8", errors="replace"))
        expected = self.discovery_url_for_page(current_page + 1)
        return any(
            _canonical_url(self.search_url, href) == expected
            for href in parser.hrefs
        )

    def inspect_structure(
        self,
        body: bytes,
        *,
        expected_listing_id: str | None,
    ) -> StructuralCompleteness:
        """Return structural flags without extracting listing business fields."""

        text = body.decode("utf-8", errors="replace").lower()
        expected = (expected_listing_id or "").lower()
        return StructuralCompleteness(
            has_detail_container=_contains_any(
                text,
                (
                    "data-listing-id=",
                    "listing-detail",
                    "property-detail",
                    "application/ld+json",
                ),
            ),
            has_title_section=_contains_any(
                text,
                ("<h1", '<meta property="og:title"'),
            ),
            has_attribute_section=_contains_any(
                text,
                (
                    'data-role="attributes"',
                    'class="attributes"',
                    "info-attrs",
                    "additionalproperty",
                    "property-info",
                ),
            ),
            has_description_region=_contains_any(
                text,
                (
                    'data-role="description"',
                    'itemprop="description"',
                    'class="description"',
                    '"description"',
                ),
            ),
            listing_id_consistent=bool(expected)
            and _contains_any(
                text,
                (
                    f"-id{expected}",
                    f'data-listing-id="{expected}"',
                    f'"listingid":"{expected}"',
                ),
            ),
        )

    @staticmethod
    def _is_listing_url(listing_url: str) -> bool:
        parsed = urlparse(listing_url)
        host = (parsed.hostname or "").lower()
        return host in {"mogi.vn", "www.mogi.vn"} and bool(
            MogiAdapter._LISTING_ID_PATTERN.search(parsed.path)
        )


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def _canonical_url(base_url: str, href: str) -> str | None:
    absolute, _ = urldefrag(urljoin(base_url, href))
    return absolute if urlparse(absolute).scheme in {"http", "https"} else None


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker in text for marker in markers)


def _is_html(response: FetchResult) -> bool:
    content_type = (response.content_type or "").lower()
    return "html" in content_type and bool(response.body)


def _validate_limit(value: int, maximum: int) -> None:
    if not 1 <= value <= maximum:
        raise ValueError(f"value must be between 1 and {maximum}")


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
