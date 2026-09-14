"""Bounded Mogi card-first MVP collection orchestration."""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Protocol

import duckdb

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
from avm.parsing.batch import is_preliminarily_usable
from avm.parsing.models import ParsedListing
from avm.parsing.mogi import parse_mogi_snapshot
from avm.parsing.mogi_cards import MogiListingCard, MogiListingCardParser
from avm.sources.mogi import MogiAdapter


class FetchClient(Protocol):
    """Minimal sequential fetch interface for the MVP runner."""

    def fetch(self, request_url: str) -> FetchResult:
        """Fetch one URL."""


@dataclass(frozen=True, slots=True)
class MvpCollectionConfig:
    """Hard limits for one manually invoked card-first collection."""

    max_pages: int = 20
    max_unique_listings: int = MogiAdapter.MAX_MVP_UNIQUE_LISTINGS
    max_new_detail_requests: int = 10
    request_delay_seconds: float = 5.0
    user_agent: str = "hanoi-apartment-avm/0.1"
    timeout_seconds: float = 20.0
    crawler_version: str = "0.1.0"
    acquisition_mode: str = "live_manual"

    def validate(self) -> None:
        """Reject values outside the approved MVP frame."""

        if not 1 <= self.max_pages <= MogiAdapter.MAX_MVP_DISCOVERY_PAGES:
            raise ValueError(
                "max_pages must be between 1 and "
                f"{MogiAdapter.MAX_MVP_DISCOVERY_PAGES}"
            )
        if not 1 <= self.max_unique_listings <= MogiAdapter.MAX_MVP_UNIQUE_LISTINGS:
            raise ValueError(
                "max_unique_listings must be between 1 and "
                f"{MogiAdapter.MAX_MVP_UNIQUE_LISTINGS}"
            )
        if not 0 <= self.max_new_detail_requests <= 10:
            raise ValueError("max_new_detail_requests must be between 0 and 10")
        if self.request_delay_seconds < 3:
            raise ValueError("request_delay_seconds must be at least 3")
        if not self.user_agent.strip():
            raise ValueError("user_agent must not be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.acquisition_mode not in {"live_manual", "offline_fixture"}:
            raise ValueError("acquisition_mode must be live_manual or offline_fixture")

    def as_mapping(self) -> Mapping[str, int | float | str]:
        """Return manifest configuration without secrets."""

        return {
            "acquisition_frame": "hanoi_apartment_sale",
            "collection_strategy": "category_card_first",
            "max_pages": self.max_pages,
            "max_unique_listings": self.max_unique_listings,
            "max_new_detail_requests": self.max_new_detail_requests,
            "request_delay_seconds": self.request_delay_seconds,
            "user_agent": self.user_agent,
            "timeout_seconds": self.timeout_seconds,
            "crawler_version": self.crawler_version,
            "concurrency": 1,
            "retries": 0,
            "acquisition_mode": self.acquisition_mode,
        }


@dataclass(frozen=True, slots=True)
class MvpCollectionResult:
    """Category collection result and per-page stop evidence."""

    run_id: str
    status: str
    pages_requested: int
    pages_succeeded: int
    total_card_observations: int
    unique_listing_ids: int
    duplicate_card_observations: int
    page_reports: tuple[Mapping[str, Any], ...]
    classification_counts: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class DetailValidationResult:
    """Detail validation results for a stratified card sample."""

    sample_size: int
    parsed_count: int
    existing_details_reused: int
    new_details_attempted: int
    status: str
    classification_counts: Mapping[str, int]
    card_vs_detail: Mapping[str, Mapping[str, int]]
    semantic_class_counts: Mapping[str, int]
    estimated_usable_rate: float
    rows: tuple[Mapping[str, object], ...]


def collect_mogi_card_pages(
    *,
    adapter: MogiAdapter,
    fetcher: FetchClient,
    raw_store: RawPayloadStore,
    metadata_store: MetadataStore,
    config: MvpCollectionConfig,
    run_id: str | None = None,
    clock: Any | None = None,
) -> MvpCollectionResult:
    """Collect category pages only, preserving each raw response and observation."""

    config.validate()
    now = clock or (lambda: datetime.now(UTC))
    active_run_id = run_id or uuid.uuid4().hex
    planned_urls = tuple(
        adapter.discovery_url_for_mvp_page(page)
        for page in range(1, config.max_pages + 1)
    )
    metadata_store.insert_acquisition_run(
        AcquisitionRun(
            run_id=active_run_id,
            source=adapter.source_name,
            started_at_utc=_utc(now()),
            configuration=config.as_mapping(),
            discovery_urls=planned_urls,
            discovery_pages_requested=config.max_pages,
            detail_limit=config.max_new_detail_requests,
            request_delay_seconds=config.request_delay_seconds,
        )
    )

    parser = MogiListingCardParser()
    counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    page_reports: list[Mapping[str, Any]] = []
    current_url = planned_urls[0]
    requested_urls: set[str] = set()
    pages_succeeded = 0
    total_cards = 0
    duplicate_cards = 0
    status = "completed"
    try:
        for page in range(1, config.max_pages + 1):
            if current_url in requested_urls:
                status = "stopped_pagination_loop"
                break
            requested_urls.add(current_url)
            response = fetcher.fetch(current_url)
            classification = adapter.classify_discovery_response(response)
            counts[_classification_key(response, classification)] += 1
            snapshot_observation = DiscoveryObservation(
                source=adapter.source_name,
                discovered_at=response.fetched_at_utc,
                listing_url=response.final_url or current_url,
                source_listing_id_raw=None,
                discovery_url=current_url,
                search_filter_params={
                    "acquisition_frame": "hanoi_apartment_sale"
                },
                sort_order=None,
                page_or_cursor=str(page),
                rank_on_page=None,
                promoted_flag_raw=None,
                run_id=active_run_id,
            )
            snapshot = capture_snapshot(
                adapter,
                snapshot_observation,
                response,
                raw_store=raw_store,
                metadata_store=metadata_store,
                crawler_version=config.crawler_version,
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

            body = response.body or b""
            discovery_url = response.final_url or current_url
            cards = parser.parse(
                body,
                discovery_url=discovery_url,
                discovery_snapshot_id=snapshot.snapshot_id,
                page_or_cursor=str(page),
                crawl_timestamp=response.fetched_at_utc,
            )
            observations = adapter.discover_mvp_from_html(
                body,
                discovery_url=discovery_url,
                page=page,
                discovered_at=response.fetched_at_utc,
            )
            observations_by_id = {
                item.source_listing_id_raw: item
                for item in observations
                if item.source_listing_id_raw is not None
            }
            if not cards:
                status = "stopped_no_cards"
                break

            page_unique_ids: set[str] = set()
            retained = 0
            for card in cards:
                listing_id = card.source_listing_id_raw
                if listing_id is None:
                    continue
                page_unique_ids.add(listing_id)
                if listing_id in seen_ids:
                    duplicate_cards += 1
                if (
                    listing_id in seen_ids
                    or len(seen_ids) >= config.max_unique_listings
                ):
                    continue
                observation = observations_by_id.get(listing_id)
                if observation is None:
                    continue
                metadata_store.insert_discovery(
                    replace(observation, run_id=active_run_id)
                )
                seen_ids.add(listing_id)
                retained += 1

            total_cards += len(cards)
            pages_succeeded += 1
            pagination = parser.parse_pagination(body, discovery_url=discovery_url)
            page_reports.append(
                {
                    "page": page,
                    "request_url": current_url,
                    "final_url": response.final_url,
                    "snapshot_id": snapshot.snapshot_id,
                    "payload_sha256": snapshot.payload_sha256,
                    "http_status": response.http_status,
                    "card_observations": len(cards),
                    "unique_ids_on_page": len(page_unique_ids),
                    "retained_unique_ids": retained,
                    "duplicate_ids_seen": len(cards) - len(page_unique_ids),
                    "next_url": pagination.next_url,
                    "page_size": pagination.page_size,
                }
            )
            if retained == 0 and len(seen_ids) < config.max_unique_listings:
                status = "stopped_abnormal_duplicates"
                break
            if len(seen_ids) >= config.max_unique_listings:
                status = "completed_target_reached"
                break
            if page >= config.max_pages:
                status = "completed_page_cap"
                break
            expected_next = adapter.discovery_url_for_mvp_page(page + 1)
            if pagination.next_url is None:
                status = "completed_no_next_page"
                break
            if pagination.next_url != expected_next:
                status = "stopped_unexpected_pagination"
                break
            if not adapter.has_next_mvp_discovery_page(body, current_page=page):
                status = "stopped_unconfirmed_pagination"
                break
            current_url = pagination.next_url
    except BaseException:
        status = "failed"
        raise
    finally:
        metadata_store.finish_acquisition_run(
            active_run_id,
            ended_at_utc=_utc(now()),
            status=status,
            listings_discovered=len(seen_ids),
            details_attempted=0,
            classification_counts=dict(sorted(counts.items())),
        )

    return MvpCollectionResult(
        run_id=active_run_id,
        status=status,
        pages_requested=config.max_pages,
        pages_succeeded=pages_succeeded,
        total_card_observations=total_cards,
        unique_listing_ids=len(seen_ids),
        duplicate_card_observations=duplicate_cards,
        page_reports=tuple(page_reports),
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


def select_detail_validation_sample(
    records: tuple[Any, ...],
    sample_size: int = 30,
    preferred_ids: set[str] | None = None,
) -> tuple[Any, ...]:
    """Select a deterministic round-robin sample across useful card strata."""

    if not 1 <= sample_size <= 30:
        raise ValueError("sample_size must be between 1 and 30")
    if preferred_ids is not None:
        preferred = tuple(
            item
            for item in records
            if item.card.source_listing_id_raw in preferred_ids
        )
        fallback = tuple(
            item
            for item in records
            if item.card.source_listing_id_raw not in preferred_ids
        )
        preferred_sample = select_detail_validation_sample(
            preferred, min(sample_size, len(preferred))
        ) if preferred else ()
        if len(preferred_sample) == sample_size:
            return preferred_sample
        fallback_sample = select_detail_validation_sample(
            fallback, sample_size - len(preferred_sample)
        ) if fallback else ()
        return preferred_sample + fallback_sample
    ordered = sorted(records, key=lambda item: item.card.source_listing_id_raw or "")
    buckets: dict[str, list[Any]] = {}
    for item in ordered:
        card = item.card
        keys = {
            f"location:{card.location_raw or '<missing>'}",
            f"price:{_price_band(card.asking_price.value_vnd, ordered)}",
            f"area:{_area_band(card.area.value_m2)}",
            f"bedrooms:{card.bedrooms if card.bedrooms is not None else '<missing>'}",
            "quality:suspicious"
            if any(item.quality_flags.values())
            else "quality:normal",
        }
        for key in sorted(keys):
            buckets.setdefault(key, []).append(item)
    selected: list[Any] = []
    selected_ids: set[str] = set()
    bucket_values = [buckets[key] for key in sorted(buckets)]
    while len(selected) < sample_size and any(bucket_values):
        for bucket in bucket_values:
            while bucket and (
                bucket[0].card.source_listing_id_raw in selected_ids
            ):
                bucket.pop(0)
            if not bucket:
                continue
            item = bucket.pop(0)
            listing_id = item.card.source_listing_id_raw
            if listing_id is not None:
                selected.append(item)
                selected_ids.add(listing_id)
            if len(selected) >= sample_size:
                break
    return tuple(selected)


def validate_mogi_card_sample(
    *,
    records: tuple[Any, ...],
    database_path: str,
    raw_store: RawPayloadStore,
    metadata_store: MetadataStore,
    adapter: MogiAdapter,
    fetcher: FetchClient,
    run_id: str,
    crawler_version: str = "0.1.0",
    sample_size: int = 30,
    max_new_detail_requests: int = 10,
) -> DetailValidationResult:
    """Reuse valid details first, then fetch at most the explicit new-detail cap."""

    with duckdb.connect(str(database_path), read_only=True) as connection:
        existing_ids = {
            str(row[0])
            for row in connection.execute(
                """
                SELECT DISTINCT source_listing_id_raw
                FROM snapshots
                WHERE source = 'mogi' AND snapshot_kind = 'DETAIL'
                  AND response_classification = 'valid_listing'
                  AND source_listing_id_raw IS NOT NULL
                """
            ).fetchall()
        }
    sample = select_detail_validation_sample(
        records, sample_size, preferred_ids=existing_ids
    )
    listing_ids = [item.card.source_listing_id_raw for item in sample]
    with duckdb.connect(str(database_path), read_only=True) as connection:
        rows = connection.execute(
            """
            SELECT source_listing_id_raw, snapshot_id,
                   COALESCE(final_url, request_url), epoch_us(fetched_at_utc),
                   payload_sha256, body_storage_path
            FROM snapshots
            WHERE source = 'mogi' AND snapshot_kind = 'DETAIL'
              AND response_classification = 'valid_listing'
              AND source_listing_id_raw IN (
                  SELECT * FROM UNNEST(?::VARCHAR[])
              )
            ORDER BY fetched_at_utc DESC, snapshot_id DESC
            """,
            [listing_ids],
        ).fetchall()
    existing: dict[str, tuple[object, ...]] = {}
    for row in rows:
        existing.setdefault(str(row[0]), row)

    parsed_items: list[tuple[Any, ParsedListing, str]] = []
    output_rows: list[Mapping[str, object]] = []
    counts: Counter[str] = Counter()
    semantic_counts: Counter[str] = Counter()
    new_attempts = 0
    reused = 0
    status = "completed"
    for record in sample:
        listing_id = record.card.source_listing_id_raw
        if listing_id is None:
            continue
        row = existing.get(listing_id)
        validation_source = "existing_snapshot"
        if row is None:
            if new_attempts >= max_new_detail_requests:
                output_rows.append(
                    {
                        "source_listing_id": listing_id,
                        "validation_source": "not_attempted_new_detail_cap",
                        "response_classification": None,
                    }
                )
                continue
            observation = DiscoveryObservation(
                source=record.card.source,
                discovered_at=record.last_seen,
                listing_url=record.card.listing_url,
                source_listing_id_raw=listing_id,
                discovery_url=record.card.discovery_url,
                search_filter_params={"acquisition_frame": "hanoi_apartment_sale"},
                sort_order=None,
                page_or_cursor=record.card.page_or_cursor,
                rank_on_page=record.card.rank_on_page,
                promoted_flag_raw=record.card.promoted_flag_raw,
                run_id=run_id,
            )
            fetched = adapter.fetch_detail(observation, fetcher)
            new_attempts += 1
            classification = adapter.classify_response(fetched)
            counts[_classification_key(fetched, classification)] += 1
            snapshot = capture_snapshot(
                adapter,
                observation,
                fetched,
                raw_store=raw_store,
                metadata_store=metadata_store,
                crawler_version=crawler_version,
                response_classification=classification,
                snapshot_kind="DETAIL",
            )
            if _is_access_block(fetched, classification):
                status = "stopped_block_or_rate_control"
                output_rows.append(
                    {
                        "source_listing_id": listing_id,
                        "validation_source": "new_snapshot",
                        "response_classification": classification.value
                        if classification is not None
                        else None,
                    }
                )
                break
            if classification is not ResponseClassification.VALID_LISTING:
                output_rows.append(
                    {
                        "source_listing_id": listing_id,
                        "validation_source": "new_snapshot",
                        "response_classification": classification.value
                        if classification is not None
                        else None,
                    }
                )
                continue
            body = fetched.body or b""
            detail = parse_mogi_snapshot(
                body,
                snapshot_id=snapshot.snapshot_id,
                payload_sha256=snapshot.payload_sha256 or "",
                source_listing_id=listing_id,
                url=snapshot.final_url or snapshot.request_url,
                crawl_timestamp=snapshot.fetched_at_utc,
            )
            validation_source = "new_snapshot"
            parsed_items.append((record, detail, validation_source))
        else:
            reused += 1
            snapshot_id, url, epoch, digest, storage_path = (
                str(row[1]),
                str(row[2]),
                int(row[3]),
                str(row[4]),
                str(row[5]),
            )
            detail = parse_mogi_snapshot(
                raw_store.read(storage_path),
                snapshot_id=snapshot_id,
                payload_sha256=digest,
                source_listing_id=listing_id,
                url=url,
                crawl_timestamp=datetime.fromtimestamp(epoch / 1_000_000, UTC),
            )
            parsed_items.append((record, detail, validation_source))
        counts["valid_listing"] += 1
        semantic_counts[detail.listing_classification.predicted_class.value] += 1

    for record, detail, validation_source in parsed_items:
        comparisons = _compare_card_to_detail(record.card, detail)
        output_rows.append(
            {
                "source_listing_id": record.card.source_listing_id_raw,
                "validation_source": validation_source,
                "response_classification": "valid_listing",
                "card_price_vnd": record.card.asking_price.value_vnd,
                "detail_price_vnd": detail.price.value_vnd,
                "card_area_m2": record.card.area.value_m2,
                "detail_area_m2": detail.area.value_m2,
                "card_bedrooms": record.card.bedrooms,
                "detail_bedrooms": detail.bedrooms,
                "card_bathrooms": record.card.bathrooms,
                "detail_bathrooms": detail.bathrooms,
                "detail_listing_class": (
                    detail.listing_classification.predicted_class.value
                ),
                "detail_out_of_scope": detail.out_of_scope_candidate,
                "detail_usable": is_preliminarily_usable(detail),
                **{
                    "comparison_" + field: value
                    for field, value in comparisons.items()
                },
            }
        )
    usable = sum(is_preliminarily_usable(detail) for _, detail, _ in parsed_items)
    return DetailValidationResult(
        sample_size=len(sample),
        parsed_count=len(parsed_items),
        existing_details_reused=reused,
        new_details_attempted=new_attempts,
        status=status,
        classification_counts=dict(sorted(counts.items())),
        card_vs_detail=_aggregate_comparisons(parsed_items),
        semantic_class_counts=dict(sorted(semantic_counts.items())),
        estimated_usable_rate=usable / len(parsed_items) if parsed_items else 0.0,
        rows=tuple(output_rows),
    )


def _compare_card_to_detail(
    card: MogiListingCard, detail: ParsedListing
) -> dict[str, str]:
    return {
        "price": _value_comparison(
            card.asking_price.value_vnd, detail.price.value_vnd, "price"
        ),
        "area": _value_comparison(
            card.area.value_m2, detail.area.value_m2, "area"
        ),
        "bedrooms": _value_comparison(
            card.bedrooms, detail.bedrooms, "count"
        ),
        "bathrooms": _value_comparison(
            card.bathrooms, detail.bathrooms, "count"
        ),
        "title": _text_comparison(card.title_raw, detail.title_raw),
    }


def _aggregate_comparisons(
    parsed_items: list[tuple[Any, ParsedListing, str]],
) -> dict[str, dict[str, int]]:
    result: dict[str, Counter[str]] = {}
    for record, detail, _ in parsed_items:
        for field, value in _compare_card_to_detail(record.card, detail).items():
            result.setdefault(field, Counter())[value] += 1
    return {field: dict(sorted(counts.items())) for field, counts in result.items()}


def _value_comparison(left: object, right: object, kind: str) -> str:
    if left is None or right is None:
        return "missing"
    if left == right:
        return "exact_match"
    price_difference = abs(float(left) - float(right))
    price_scale = max(float(left), float(right))
    if kind == "price" and price_difference / price_scale <= 0.01:
        return "compatible_match"
    if kind == "area":
        difference = abs(float(left) - float(right))
        relative = difference / max(abs(float(left)), abs(float(right)), 1.0)
        if difference <= 0.75 and relative <= 0.01:
            return "compatible_match"
    return "mismatch"


def _text_comparison(left: str | None, right: str | None) -> str:
    if left is None or right is None:
        return "missing"
    normalized_left = " ".join(left.split()).casefold()
    normalized_right = " ".join(right.split()).casefold()
    return "exact_match" if normalized_left == normalized_right else "mismatch"


def _price_band(value: int | None, records: list[Any]) -> str:
    values = sorted(
        item.card.asking_price.value_vnd
        for item in records
        if item.card.asking_price.value_vnd is not None
    )
    if value is None or not values:
        return "missing"
    index = values.index(value) if value in values else 0
    if index < len(values) / 3:
        return "low"
    if index >= 2 * len(values) / 3:
        return "high"
    return "middle"


def _area_band(value: float | None) -> str:
    if value is None:
        return "missing"
    return "small" if value < 70 else "large" if value >= 120 else "middle"
