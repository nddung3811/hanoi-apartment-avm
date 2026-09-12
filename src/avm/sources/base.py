"""Abstract source adapter contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING

from avm.acquisition.fetcher import FetchResult
from avm.acquisition.models import DiscoveryObservation

if TYPE_CHECKING:
    from avm.acquisition.fetcher import HttpFetcher


class SourceAdapter(ABC):
    """Portal-neutral interface for discovery and detail acquisition."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Return the stable source identifier used in paths and metadata."""

    @abstractmethod
    def discover(self) -> Iterable[DiscoveryObservation]:
        """Yield listing references together with discovery provenance."""

    @abstractmethod
    def extract_raw_listing_id(self, listing_url: str) -> str | None:
        """Extract a source ID without normalizing or interpreting it."""

    @abstractmethod
    def fetch_detail(
        self,
        observation: DiscoveryObservation,
        fetcher: HttpFetcher | None = None,
    ) -> FetchResult:
        """Acquire a detail response for one discovered listing."""

    @abstractmethod
    def validate_response(self, response: FetchResult) -> bool:
        """Check only whether a response resembles the expected source content."""
