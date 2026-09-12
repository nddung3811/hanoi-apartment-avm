"""Small, portal-specific Batdongsan.com.vn smoke adapter.

This module discovers listing references and classifies response shapes. It
does not interpret listing business fields.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlparse, urlunparse

from avm.acquisition.fetcher import FetchResult, HttpFetcher
from avm.acquisition.models import (
    DiscoveryObservation,
    FetchOutcome,
    ResponseClassification,
)
from avm.sources.base import SourceAdapter


class BatdongsanAdapter(SourceAdapter):
    """Conservative adapter for one Hanoi apartment sale search frame."""

    DEFAULT_SEARCH_URL = (
        "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
    )
    MAX_DISCOVERY_PAGES = 2
    MAX_DETAIL_PAGES = 10

    _LISTING_ID_PATTERN = re.compile(r"-pr(\d+)(?:\.html)?/?$", re.IGNORECASE)
    _BLOCK_MARKERS = (
        b"captcha",
        b"cloudflare",
        b"cf-chl-",
        b"access denied",
        b"verify you are human",
        b"just a moment",
        b"bot detection",
        b"unusual traffic",
    )
    _SOFT_404_MARKERS = (
        "tin đăng không tồn tại",
        "tin đã hết hạn",
        "bất động sản này không còn",
        "property not found",
        "404 - not found",
    )
    _LISTING_MARKERS = (
        b'data-testid="listing-detail"',
        b'class="re__pr-title"',
        b'id="listing-detail"',
        b'<meta property="og:url"',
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
        return "batdongsan"

    def discover(
        self,
        *,
        max_pages: int = 1,
        fetcher: HttpFetcher | None = None,
    ) -> Iterable[DiscoveryObservation]:
        """Discover listing references from at most two sequential pages."""

        _validate_max_pages(max_pages, self.MAX_DISCOVERY_PAGES)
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
        """Extract only listing references from a saved category-page fixture."""

        _validate_max_pages(page, self.MAX_DISCOVERY_PAGES)
        parser = _ListingLinkParser()
        parser.feed(body.decode("utf-8", errors="replace"))
        timestamp = _utc_now(discovered_at or self._clock())
        observations: list[DiscoveryObservation] = []
        seen_urls: set[str] = set()
        for href in parser.hrefs:
            listing_url = _canonical_url(discovery_url, href)
            if listing_url is None or not self._is_listing_url(listing_url):
                continue
            if listing_url in seen_urls:
                continue
            seen_urls.add(listing_url)
            rank = len(observations) + 1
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
                    rank_on_page=rank,
                    promoted_flag_raw=None,
                )
            )
        return tuple(observations)

    def extract_raw_listing_id(self, listing_url: str) -> str | None:
        """Extract the exposed numeric ``pr`` ID without normalizing the listing."""

        parsed = urlparse(listing_url)
        match = self._LISTING_ID_PATTERN.search(parsed.path)
        if match:
            return match.group(1)
        return None

    def fetch_detail(
        self,
        observation: DiscoveryObservation,
        fetcher: HttpFetcher | None = None,
    ) -> FetchResult:
        """Fetch one detail page through the shared conservative fetcher."""

        return (fetcher or self.fetcher).fetch(observation.listing_url)

    def classify_response(
        self, response: FetchResult
    ) -> ResponseClassification | None:
        """Classify a successful detail response using conservative markers."""

        if response.fetch_outcome is not FetchOutcome.SUCCESS:
            return None
        body = (response.body or b"").lower()
        if any(marker in body for marker in self._BLOCK_MARKERS):
            return ResponseClassification.BLOCK_OR_INTERSTITIAL
        text = body.decode("utf-8", errors="replace")
        if any(marker in text for marker in self._SOFT_404_MARKERS):
            return ResponseClassification.SOFT_404
        if b"<html" in body and any(marker in body for marker in self._LISTING_MARKERS):
            return ResponseClassification.VALID_LISTING
        return ResponseClassification.UNEXPECTED_CONTENT

    def classify_discovery_response(
        self, response: FetchResult
    ) -> ResponseClassification | None:
        """Classify the category response before extracting listing links."""

        if response.fetch_outcome is not FetchOutcome.SUCCESS:
            return None
        body = (response.body or b"").lower()
        if any(marker in body for marker in self._BLOCK_MARKERS):
            return ResponseClassification.BLOCK_OR_INTERSTITIAL
        text = body.decode("utf-8", errors="replace")
        if any(marker in text for marker in self._SOFT_404_MARKERS):
            return ResponseClassification.SOFT_404
        parser = _ListingLinkParser()
        parser.feed(text)
        if b"<html" in body and any(
            self._is_listing_url(_canonical_url(self.search_url, href) or "")
            for href in parser.hrefs
        ):
            return ResponseClassification.VALID_DISCOVERY_PAGE
        return ResponseClassification.UNEXPECTED_CONTENT

    def limit_detail_observations(
        self,
        observations: Sequence[DiscoveryObservation],
        max_details: int = 10,
    ) -> tuple[DiscoveryObservation, ...]:
        """Apply the small manual-run detail cap without concurrency."""

        _validate_max_pages(max_details, self.MAX_DETAIL_PAGES)
        return tuple(observations[:max_details])

    def discovery_url_for_page(self, page: int) -> str:
        """Build the bounded search URL for one page of the smoke frame."""

        _validate_max_pages(page, self.MAX_DISCOVERY_PAGES)
        if page == 1:
            return self.search_url
        parsed = urlparse(self.search_url)
        path = parsed.path.rstrip("/") + f"/p{page}"
        return urlunparse(parsed._replace(path=path))

    @staticmethod
    def _is_listing_url(listing_url: str) -> bool:
        parsed = urlparse(listing_url)
        host = (parsed.hostname or "").lower()
        return host.endswith("batdongsan.com.vn") and bool(
            BatdongsanAdapter._LISTING_ID_PATTERN.search(parsed.path)
        )


class _ListingLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        href = dict(attrs).get("href")
        if href:
            self.hrefs.append(href)


def _canonical_url(base_url: str, href: str) -> str | None:
    absolute = urljoin(base_url, href)
    if urlparse(absolute).scheme not in {"http", "https"}:
        return None
    without_fragment, _ = urldefrag(absolute)
    return without_fragment


def _validate_max_pages(value: int, maximum: int) -> None:
    if not 1 <= value <= maximum:
        raise ValueError(f"value must be between 1 and {maximum}")


def _utc_now(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
