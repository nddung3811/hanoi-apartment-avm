"""Bounded acquisition-audit orchestration."""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Protocol

from avm.acquisition.fetcher import FetchResult
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import (
    AcquisitionRun,
    DiscoveryObservation,
    FetchOutcome,
    ResponseClassification,
)
from avm.acquisition.pipeline import capture_snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.mogi import MogiAdapter


class FetchClient(Protocol):
    """Minimal fetch interface used by live and fixture audit runs."""

    def fetch(self, request_url: str) -> FetchResult:
        """Fetch one URL."""


@dataclass(frozen=True, slots=True)
class AuditConfig:
    """Hard-bounded configuration for one audit run."""

    max_pages: int = 1
    max_details: int = 20
    request_delay_seconds: float = 5.0
    user_agent: str = "hanoi-apartment-avm/0.1"
    timeout_seconds: float = 20.0
    crawler_version: str = "0.1.0"
    acquisition_mode: str = "live_manual"

    def validate(self) -> None:
        """Reject values outside the approved research frame."""

        if not 1 <= self.max_pages <= MogiAdapter.MAX_DISCOVERY_PAGES:
            raise ValueError(
                f"max_pages must be between 1 and "
                f"{MogiAdapter.MAX_DISCOVERY_PAGES}"
            )
        if not 0 <= self.max_details <= MogiAdapter.MAX_DETAIL_PAGES:
            raise ValueError(
                f"max_details must be between 0 and "
                f"{MogiAdapter.MAX_DETAIL_PAGES}"
            )
        if self.request_delay_seconds < 3:
            raise ValueError("request_delay_seconds must be at least 3")
        if not self.user_agent.strip():
            raise ValueError("user_agent must not be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.acquisition_mode not in {"live_manual", "offline_fixture"}:
            raise ValueError("acquisition_mode must be live_manual or offline_fixture")

    def as_mapping(self) -> Mapping[str, int | float | str]:
        """Return the serializable manifest configuration."""

        return {
            "acquisition_frame": "hanoi_apartment_sale",
            "max_pages": self.max_pages,
            "max_details": self.max_details,
            "request_delay_seconds": self.request_delay_seconds,
            "user_agent": self.user_agent,
            "timeout_seconds": self.timeout_seconds,
            "crawler_version": self.crawler_version,
            "concurrency": 1,
            "retries": 0,
            "acquisition_mode": self.acquisition_mode,
        }


@dataclass(frozen=True, slots=True)
class AuditRunResult:
    """Compact result returned to the manual runner."""

    run_id: str
    status: str
    listings_discovered: int
    details_attempted: int
    classification_counts: Mapping[str, int]


def run_mogi_acquisition_audit(
    *,
    adapter: MogiAdapter,
    fetcher: FetchClient,
    raw_store: RawPayloadStore,
    metadata_store: MetadataStore,
    config: AuditConfig,
    crawler_version: str,
    run_id: str | None = None,
    clock: Callable[[], datetime] | None = None,
) -> AuditRunResult:
    """Run one sequential audit and append all observations to existing stores."""

    config.validate()
    now = clock or (lambda: datetime.now(UTC))
    audit_run_id = run_id or uuid.uuid4().hex
    discovery_urls = tuple(
        adapter.discovery_url_for_page(page)
        for page in range(1, config.max_pages + 1)
    )
    metadata_store.insert_acquisition_run(
        AcquisitionRun(
            run_id=audit_run_id,
            source=adapter.source_name,
            started_at_utc=_utc(now()),
            configuration=config.as_mapping(),
            discovery_urls=discovery_urls,
            discovery_pages_requested=config.max_pages,
            detail_limit=config.max_details,
            request_delay_seconds=config.request_delay_seconds,
        )
    )

    counts: Counter[str] = Counter()
    unique_observations: dict[str, DiscoveryObservation] = {}
    details_attempted = 0
    status = "completed"
    try:
        for page, discovery_url in enumerate(discovery_urls, start=1):
            response = fetcher.fetch(discovery_url)
            classification = adapter.classify_discovery_response(response)
            counts[_classification_key(response, classification)] += 1
            category_observation = DiscoveryObservation(
                source=adapter.source_name,
                discovered_at=response.fetched_at_utc,
                listing_url=response.final_url or discovery_url,
                source_listing_id_raw=None,
                discovery_url=discovery_url,
                search_filter_params={
                    "acquisition_frame": "hanoi_apartment_sale"
                },
                sort_order=None,
                page_or_cursor=str(page),
                rank_on_page=None,
                promoted_flag_raw=None,
                run_id=audit_run_id,
            )
            capture_snapshot(
                adapter,
                category_observation,
                response,
                raw_store=raw_store,
                metadata_store=metadata_store,
                crawler_version=crawler_version,
                response_classification=classification,
                snapshot_kind="CATEGORY",
                page_or_cursor=str(page),
            )
            if _is_access_block(response, classification):
                status = "stopped_block_or_rate_control"
                break
            if classification is not ResponseClassification.VALID_DISCOVERY_PAGE:
                status = "stopped_invalid_discovery"
                break
            observations = adapter.discover_from_html(
                response.body or b"",
                discovery_url=response.final_url or discovery_url,
                page=page,
                discovered_at=response.fetched_at_utc,
            )
            for observation in observations:
                linked = replace(observation, run_id=audit_run_id)
                metadata_store.insert_discovery(linked)
                key = linked.source_listing_id_raw or linked.listing_url
                unique_observations.setdefault(key, linked)
            if page < config.max_pages and not adapter.has_next_discovery_page(
                response.body or b"", current_page=page
            ):
                break

        if status == "completed" and not unique_observations:
            status = "stopped_no_listings"

        if status == "completed":
            selected = tuple(unique_observations.values())[: config.max_details]
            for observation in selected:
                result = adapter.fetch_detail(observation, fetcher)
                details_attempted += 1
                classification = adapter.classify_response(result)
                counts[_classification_key(result, classification)] += 1
                capture_snapshot(
                    adapter,
                    observation,
                    result,
                    raw_store=raw_store,
                    metadata_store=metadata_store,
                    crawler_version=crawler_version,
                )
                if _is_access_block(result, classification):
                    status = "stopped_block_or_rate_control"
                    break
    except BaseException:
        status = "failed"
        raise
    finally:
        metadata_store.finish_acquisition_run(
            audit_run_id,
            ended_at_utc=_utc(now()),
            status=status,
            listings_discovered=len(unique_observations),
            details_attempted=details_attempted,
            classification_counts=dict(sorted(counts.items())),
        )

    return AuditRunResult(
        run_id=audit_run_id,
        status=status,
        listings_discovered=len(unique_observations),
        details_attempted=details_attempted,
        classification_counts=dict(sorted(counts.items())),
    )


def _classification_key(
    result: FetchResult,
    classification: ResponseClassification | None,
) -> str:
    if classification is not None:
        return classification.value
    if result.fetch_outcome is not FetchOutcome.SUCCESS:
        return "http_or_network_failure"
    return ResponseClassification.UNEXPECTED_CONTENT.value


def _is_access_block(
    result: FetchResult,
    classification: ResponseClassification | None,
) -> bool:
    return (
        classification is ResponseClassification.BLOCK_OR_INTERSTITIAL
        or result.http_status in {403, 429}
    )


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
