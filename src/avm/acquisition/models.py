"""Typed acquisition and provenance models.

These models deliberately describe what was observed and fetched. They do not
interpret listing content into property, offer, price, or area fields.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class FetchOutcome(StrEnum):
    """High-level result of an acquisition attempt."""

    SUCCESS = "success"
    HTTP_ERROR = "http_error"
    TIMEOUT = "timeout"
    CONNECTION_ERROR = "connection_error"
    INVALID_CONTENT = "invalid_content"
    UNKNOWN_ERROR = "unknown_error"


class ResponseClassification(StrEnum):
    """Source-level classification of an otherwise captured response."""

    VALID_LISTING = "valid_listing"
    VALID_DISCOVERY_PAGE = "valid_discovery_page"
    SOFT_404 = "soft_404"
    BLOCK_OR_INTERSTITIAL = "block_or_interstitial"
    UNEXPECTED_CONTENT = "unexpected_content"


@dataclass(frozen=True, slots=True)
class DiscoveryObservation:
    """Provenance for a listing reference found during discovery."""

    source: str
    discovered_at: datetime
    listing_url: str
    source_listing_id_raw: str | None
    discovery_url: str
    search_filter_params: Mapping[str, Any]
    sort_order: str | None
    page_or_cursor: str | None
    rank_on_page: int | None
    promoted_flag_raw: Any | None
    run_id: str | None = None


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Provenance for one attempted fetch of a source listing."""

    snapshot_id: str
    source: str
    fetched_at_utc: datetime
    request_url: str
    final_url: str | None
    source_listing_id_raw: str | None
    http_status: int | None
    content_type: str | None
    fetch_outcome: FetchOutcome
    error_type: str | None
    payload_sha256: str | None
    body_storage_path: str | None
    crawler_version: str
    response_classification: ResponseClassification | None = None
    response_metadata: Mapping[str, str] | None = None
    run_id: str | None = None
    snapshot_kind: str = "DETAIL"
    page_or_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class AcquisitionRun:
    """Manifest for one bounded manual acquisition audit run."""

    run_id: str
    source: str
    started_at_utc: datetime
    configuration: Mapping[str, Any]
    discovery_urls: tuple[str, ...]
    discovery_pages_requested: int
    detail_limit: int
    request_delay_seconds: float


@dataclass(frozen=True, slots=True)
class StructuralCompleteness:
    """Non-semantic flags describing replayed detail-page structure."""

    has_detail_container: bool
    has_title_section: bool
    has_attribute_section: bool
    has_description_region: bool
    listing_id_consistent: bool

    @property
    def sufficient_for_future_parser(self) -> bool:
        """Return whether core structural evidence is present."""

        return all(
            (
                self.has_detail_container,
                self.has_title_section,
                self.has_description_region,
                self.listing_id_consistent,
            )
        )
