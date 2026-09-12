"""Offline fixture source adapter for smoke tests."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from avm.acquisition.fetcher import FetchResult
from avm.acquisition.models import (
    DiscoveryObservation,
    FetchOutcome,
    ResponseClassification,
)
from avm.sources.base import SourceAdapter


class FixtureSourceAdapter(SourceAdapter):
    """Expose one local HTML fixture through the normal source contract."""

    def __init__(
        self,
        fixture_path: Path | str,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.fixture_path = Path(fixture_path)
        self._clock = clock or (lambda: datetime.now(UTC))

    @property
    def source_name(self) -> str:
        return "fixture"

    def discover(self) -> Iterable[DiscoveryObservation]:
        discovered_at = _utc_now(self._clock())
        listing_url = "https://fixture.invalid/listing/fixture-001"
        yield DiscoveryObservation(
            source=self.source_name,
            discovered_at=discovered_at,
            listing_url=listing_url,
            source_listing_id_raw="fixture-001",
            discovery_url="https://fixture.invalid/search?page=1",
            search_filter_params={"query": "hanoi apartment", "page": "1"},
            sort_order="relevance",
            page_or_cursor="1",
            rank_on_page=1,
            promoted_flag_raw="false",
        )

    def extract_raw_listing_id(self, listing_url: str) -> str | None:
        value = listing_url.rstrip("/").rsplit("/", maxsplit=1)[-1]
        return value or None

    def fetch_detail(
        self,
        observation: DiscoveryObservation,
        fetcher: object | None = None,
    ) -> FetchResult:
        del fetcher
        fetched_at = _utc_now(self._clock())
        try:
            body = self.fixture_path.read_bytes()
        except OSError:
            return FetchResult(
                request_url=observation.listing_url,
                final_url=None,
                fetched_at_utc=fetched_at,
                http_status=None,
                content_type=None,
                fetch_outcome=FetchOutcome.CONNECTION_ERROR,
                error_type="fixture_read_error",
                body=None,
            )
        return FetchResult(
            request_url=observation.listing_url,
            final_url=observation.listing_url,
            fetched_at_utc=fetched_at,
            http_status=200,
            content_type="text/html",
            fetch_outcome=FetchOutcome.SUCCESS,
            error_type=None,
            body=body,
        )

    def classify_response(
        self, response: FetchResult
    ) -> ResponseClassification | None:
        if response.fetch_outcome is not FetchOutcome.SUCCESS:
            return None
        if response.body is None:
            return ResponseClassification.UNEXPECTED_CONTENT
        lowered = response.body.lower()
        if b"<html" in lowered and b"fixture listing" in lowered:
            return ResponseClassification.VALID_LISTING
        return ResponseClassification.UNEXPECTED_CONTENT


def _utc_now(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
