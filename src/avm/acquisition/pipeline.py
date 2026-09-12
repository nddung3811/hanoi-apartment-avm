"""Small acquisition orchestration helpers."""

from __future__ import annotations

import uuid

from avm.acquisition.fetcher import FetchResult
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import (
    DiscoveryObservation,
    FetchOutcome,
    Snapshot,
)
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.base import SourceAdapter


def capture_snapshot(
    adapter: SourceAdapter,
    observation: DiscoveryObservation,
    result: FetchResult,
    *,
    raw_store: RawPayloadStore,
    metadata_store: MetadataStore,
    crawler_version: str,
) -> Snapshot:
    """Store a fetch body, classify source validation, and append its metadata."""

    outcome = result.fetch_outcome
    error_type = result.error_type
    if outcome is FetchOutcome.SUCCESS and not adapter.validate_response(result):
        outcome = FetchOutcome.INVALID_CONTENT
        error_type = "unexpected_content"

    payload_sha256: str | None = None
    body_storage_path: str | None = None
    if result.body is not None:
        payload = raw_store.store(
            result.body,
            source=observation.source,
            fetched_at_utc=result.fetched_at_utc,
        )
        payload_sha256 = payload.sha256
        body_storage_path = payload.storage_path

    snapshot = Snapshot(
        snapshot_id=uuid.uuid4().hex,
        source=observation.source,
        fetched_at_utc=result.fetched_at_utc,
        request_url=result.request_url,
        final_url=result.final_url,
        source_listing_id_raw=(
            observation.source_listing_id_raw
            or adapter.extract_raw_listing_id(observation.listing_url)
        ),
        http_status=result.http_status,
        content_type=result.content_type,
        fetch_outcome=outcome,
        error_type=error_type,
        payload_sha256=payload_sha256,
        body_storage_path=body_storage_path,
        crawler_version=crawler_version,
    )
    metadata_store.insert_snapshot(snapshot)
    return snapshot
