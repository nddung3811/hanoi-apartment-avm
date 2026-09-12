"""Acquisition models, storage, metadata, and fetch orchestration."""

from avm.acquisition.fetcher import FetcherConfig, FetchResult, HttpFetcher
from avm.acquisition.models import (
    AcquisitionRun,
    DiscoveryObservation,
    FetchOutcome,
    ResponseClassification,
    Snapshot,
    StructuralCompleteness,
)
from avm.acquisition.raw_store import RawPayloadStore, StoredPayload

__all__ = [
    "AcquisitionRun",
    "DiscoveryObservation",
    "FetchOutcome",
    "FetchResult",
    "FetcherConfig",
    "HttpFetcher",
    "RawPayloadStore",
    "ResponseClassification",
    "Snapshot",
    "StoredPayload",
    "StructuralCompleteness",
]
