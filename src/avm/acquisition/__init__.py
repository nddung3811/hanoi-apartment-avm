"""Acquisition models, storage, metadata, and fetch orchestration."""

from avm.acquisition.fetcher import FetcherConfig, FetchResult, HttpFetcher
from avm.acquisition.models import DiscoveryObservation, FetchOutcome, Snapshot
from avm.acquisition.raw_store import RawPayloadStore, StoredPayload

__all__ = [
    "DiscoveryObservation",
    "FetchOutcome",
    "FetchResult",
    "FetcherConfig",
    "HttpFetcher",
    "RawPayloadStore",
    "Snapshot",
    "StoredPayload",
]
