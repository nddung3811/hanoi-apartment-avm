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
