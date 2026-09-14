"""Replay, deduplicate, and quality-audit Mogi listing cards."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

import duckdb

from avm.acquisition.raw_store import RawPayloadStore
from avm.parsing.mogi_cards import (
    CARD_PARSER_VERSION,
    MogiListingCard,
    MogiListingCardParser,
)

PRICE_MIN_VND = 200_000_000
PRICE_MAX_VND = 500_000_000_000
AREA_MIN_M2 = 10.0
AREA_MAX_M2 = 500.0
SUSPICIOUS_COUNT_MAX = 6
PRICE_PER_M2_MIN_VND = 5_000_000
PRICE_PER_M2_MAX_VND = 500_000_000


@dataclass(frozen=True, slots=True)
class CardRecord:
    """Canonical current card plus retained discovery-history summary."""

    card: MogiListingCard
    observation_count: int
    observed_pages: tuple[str, ...]
    observed_ranks: tuple[int, ...]
    first_seen: datetime
    last_seen: datetime
    asking_price_per_m2: float | None
    quality_flags: dict[str, bool]

    @property
    def core_complete(self) -> bool:
        """Return whether the card has the baseline target/features."""

        return not any(
            self.quality_flags[name]
            for name in (
                "missing_price",
                "implausible_price",
                "missing_area",
                "implausible_area",
                "missing_bedrooms",
                "suspicious_bedrooms",
                "suspicious_bathrooms",
                "malformed_listing",
            )
        )


def load_mogi_card_records(
    database_path: Path | str,
    *,
    raw_store: RawPayloadStore,
    run_id: str,
    parser: MogiListingCardParser | None = None,
) -> tuple[tuple[CardRecord, ...], tuple[str, ...]]:
    """Replay category snapshots from one run and deduplicate by source ID."""

    with duckdb.connect(str(database_path), read_only=True) as connection:
        rows = connection.execute(
            """
            SELECT snapshot_id, request_url, epoch_us(fetched_at_utc),
                   body_storage_path, page_or_cursor
            FROM snapshots
            WHERE run_id = ? AND snapshot_kind = 'CATEGORY'
              AND body_storage_path IS NOT NULL
            ORDER BY fetched_at_utc, snapshot_id
            """,
            [run_id],
        ).fetchall()
    active_parser = parser or MogiListingCardParser()
    grouped: dict[str, list[MogiListingCard]] = {}
    errors: list[str] = []
    for snapshot_id, discovery_url, epoch, storage_path, page in rows:
        try:
            body = raw_store.read(str(storage_path))
            timestamp = datetime.fromtimestamp(int(epoch) / 1_000_000, UTC)
            cards = active_parser.parse(
                body,
                discovery_url=str(discovery_url),
                discovery_snapshot_id=str(snapshot_id),
                page_or_cursor=str(page) if page is not None else None,
                crawl_timestamp=timestamp,
            )
        except (OSError, ValueError) as error:
            errors.append(f"{snapshot_id}:{type(error).__name__}")
            continue
        for card in cards:
            if card.source_listing_id_raw is None:
                errors.append(f"{snapshot_id}:missing_source_listing_id")
                continue
            grouped.setdefault(card.source_listing_id_raw, []).append(card)

    records: list[CardRecord] = []
    for _listing_id, observations in sorted(grouped.items()):
        current = max(
            observations,
            key=lambda item: (item.crawl_timestamp, item.discovery_snapshot_id or ""),
        )
        pages = tuple(
            dict.fromkeys(
                item.page_or_cursor for item in observations if item.page_or_cursor
            )
        )
        ranks = tuple(item.rank_on_page for item in observations)
        price = current.asking_price.value_vnd
        area = current.area.value_m2
        price_per_m2 = (
            price / area if _valid_price(price) and _valid_area(area) else None
        )
        flags = {
            "missing_price": price is None,
            "implausible_price": price is not None and not _valid_price(price),
            "missing_area": area is None,
            "implausible_area": area is not None and not _valid_area(area),
            "missing_bedrooms": current.bedrooms is None,
            "suspicious_bedrooms": _suspicious_count(current.bedrooms),
            "suspicious_bathrooms": _suspicious_count(current.bathrooms),
            "suspicious_price_per_m2": (
                price_per_m2 is not None
                and not PRICE_PER_M2_MIN_VND
                <= price_per_m2
                <= PRICE_PER_M2_MAX_VND
            ),
            "duplicated_source_listing": len(observations) > 1,
            "malformed_listing": not bool(current.listing_url and current.title_raw),
        }
        records.append(
            CardRecord(
                card=current,
                observation_count=len(observations),
                observed_pages=pages,
                observed_ranks=ranks,
                first_seen=min(item.crawl_timestamp for item in observations),
                last_seen=max(item.crawl_timestamp for item in observations),
                asking_price_per_m2=price_per_m2,
                quality_flags=flags,
            )
        )
    return tuple(records), tuple(errors)


def build_card_quality_report(
    records: tuple[CardRecord, ...],
    *,
    collection: MappingLike,
    parse_errors: tuple[str, ...],
) -> dict[str, object]:
    """Build reproducible card coverage, quality, and distribution metrics."""

    total_observations = sum(item.observation_count for item in records)
    unique = len(records)
    field_names = {
        "source_listing_id": lambda item: item.card.source_listing_id_raw,
        "listing_url": lambda item: item.card.listing_url,
        "title_raw": lambda item: item.card.title_raw,
        "asking_price_raw": lambda item: item.card.asking_price_raw,
        "asking_price_vnd": lambda item: item.card.asking_price.value_vnd,
        "area_raw": lambda item: item.card.area_raw,
        "area_m2": lambda item: item.card.area.value_m2,
        "bedrooms": lambda item: item.card.bedrooms,
        "bathrooms": lambda item: item.card.bathrooms,
        "location_raw": lambda item: item.card.location_raw,
        "project_candidate_raw": lambda item: item.card.project_candidate_raw,
        "published_at_raw": lambda item: item.card.published_at_raw,
        "thumbnail_url": lambda item: item.card.thumbnail_url,
        "promoted_flag_raw": lambda item: item.card.promoted_flag_raw,
    }
    coverage = {
        name: {
            "count": sum(value(item) is not None for item in records),
            "rate": _rate(
                sum(value(item) is not None for item in records), unique
            ),
        }
        for name, value in field_names.items()
    }
    prices = [
        item.card.asking_price.value_vnd
        for item in records
        if _valid_price(item.card.asking_price.value_vnd)
    ]
    areas = [
        item.card.area.value_m2
        for item in records
        if _valid_area(item.card.area.value_m2)
    ]
    price_per_m2 = [
        item.asking_price_per_m2
        for item in records
        if item.asking_price_per_m2 is not None
        and PRICE_PER_M2_MIN_VND <= item.asking_price_per_m2 <= PRICE_PER_M2_MAX_VND
    ]
    flags = Counter(
        name
        for item in records
        for name, enabled in item.quality_flags.items()
        if enabled
    )
    return {
        "parser_version": CARD_PARSER_VERSION,
        "card_observations": total_observations,
        "unique_listing_ids": unique,
        "duplicate_card_observations": total_observations - unique,
        "duplicate_rate": _rate(total_observations - unique, total_observations),
        "cross_page_repeat_listing_count": sum(
            len(item.observed_pages) > 1 for item in records
        ),
        "parse_error_count": len(parse_errors),
        "field_coverage": coverage,
        "asking_price_distribution": _distribution(prices),
        "area_distribution": _distribution(areas),
        "asking_price_per_m2_distribution": _distribution(price_per_m2),
        "bedroom_distribution": _frequency(
            item.card.bedrooms for item in records
        ),
        "bathroom_distribution": _frequency(
            item.card.bathrooms for item in records
        ),
        "location_distribution": _frequency(
            item.card.location_raw for item in records
        ),
        "published_at_distribution": _frequency(
            item.card.published_at_raw for item in records
        ),
        "quality_flag_counts": {
            name: flags[name]
            for name in (
                "missing_price",
                "implausible_price",
                "missing_area",
                "implausible_area",
                "missing_bedrooms",
                "suspicious_bedrooms",
                "suspicious_bathrooms",
                "suspicious_price_per_m2",
                "duplicated_source_listing",
                "malformed_listing",
            )
        },
        "attrition": {
            "card_observations": total_observations,
            "unique_ids": unique,
            "valid_price": len(prices),
            "valid_area": len(areas),
            "core_feature_complete": sum(item.core_complete for item in records),
        },
        "collection": dict(collection),
        "parse_errors": list(parse_errors),
    }


MappingLike = dict[str, object]


def write_card_parquet(
    records: tuple[CardRecord, ...], path: Path, *, quality: bool
) -> None:
    """Write canonical cards or their quality view as Parquet."""

    columns = _columns(quality=quality)
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE cards ("
            + ", ".join(f"{name} {kind}" for name, kind in columns)
            + ")"
        )
        if records:
            placeholders = ", ".join("?" for _ in columns)
            connection.executemany(
                f"INSERT INTO cards VALUES ({placeholders})",
                [_row(item, quality=quality) for item in records],
            )
        connection.execute(
            "COPY cards TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
            [str(path.resolve())],
        )


def _columns(*, quality: bool) -> tuple[tuple[str, str], ...]:
    base = (
        ("source", "VARCHAR"),
        ("source_listing_id", "VARCHAR"),
        ("listing_url", "VARCHAR"),
        ("title_raw", "VARCHAR"),
        ("asking_price_raw", "VARCHAR"),
        ("asking_price_vnd", "BIGINT"),
        ("area_raw", "VARCHAR"),
        ("area_m2", "DOUBLE"),
        ("bedrooms", "INTEGER"),
        ("bathrooms", "INTEGER"),
        ("location_raw", "VARCHAR"),
        ("project_candidate_raw", "VARCHAR"),
        ("published_at_raw", "VARCHAR"),
        ("thumbnail_url", "VARCHAR"),
        ("promoted_flag_raw", "VARCHAR"),
        ("discovery_page", "VARCHAR"),
        ("rank_on_page", "INTEGER"),
        ("crawl_timestamp", "TIMESTAMPTZ"),
        ("parser_version", "VARCHAR"),
        ("observation_count", "INTEGER"),
        ("observed_pages_json", "VARCHAR"),
        ("observed_ranks_json", "VARCHAR"),
        ("first_seen", "TIMESTAMPTZ"),
        ("last_seen", "TIMESTAMPTZ"),
    )
    if not quality:
        return base
    return base + (
        ("asking_price_per_m2", "DOUBLE"),
        ("missing_price", "BOOLEAN"),
        ("implausible_price", "BOOLEAN"),
        ("missing_area", "BOOLEAN"),
        ("implausible_area", "BOOLEAN"),
        ("missing_bedrooms", "BOOLEAN"),
        ("suspicious_bedrooms", "BOOLEAN"),
        ("suspicious_bathrooms", "BOOLEAN"),
        ("suspicious_price_per_m2", "BOOLEAN"),
        ("duplicated_source_listing", "BOOLEAN"),
        ("malformed_listing", "BOOLEAN"),
        ("quality_flags_json", "VARCHAR"),
        ("core_feature_complete", "BOOLEAN"),
    )


def _row(item: CardRecord, *, quality: bool) -> tuple[object, ...]:
    card = item.card
    row: list[object] = [
        card.source,
        card.source_listing_id_raw,
        card.listing_url,
        card.title_raw,
        card.asking_price_raw,
        card.asking_price.value_vnd,
        card.area_raw,
        card.area.value_m2,
        card.bedrooms,
        card.bathrooms,
        card.location_raw,
        card.project_candidate_raw,
        card.published_at_raw,
        card.thumbnail_url,
        card.promoted_flag_raw,
        card.page_or_cursor,
        card.rank_on_page,
        card.crawl_timestamp,
        card.parser_version,
        item.observation_count,
        json.dumps(item.observed_pages, ensure_ascii=False),
        json.dumps(item.observed_ranks, ensure_ascii=False),
        item.first_seen,
        item.last_seen,
    ]
    if quality:
        row.extend(
            [
                item.asking_price_per_m2,
                *[item.quality_flags[name] for name in _flag_names()],
                json.dumps(item.quality_flags, ensure_ascii=False, sort_keys=True),
                item.core_complete,
            ]
        )
    return tuple(row)


def _flag_names() -> tuple[str, ...]:
    return (
        "missing_price",
        "implausible_price",
        "missing_area",
        "implausible_area",
        "missing_bedrooms",
        "suspicious_bedrooms",
        "suspicious_bathrooms",
        "suspicious_price_per_m2",
        "duplicated_source_listing",
        "malformed_listing",
    )


def _valid_price(value: int | None) -> bool:
    return value is not None and PRICE_MIN_VND <= value <= PRICE_MAX_VND


def _valid_area(value: float | None) -> bool:
    return value is not None and AREA_MIN_M2 <= value <= AREA_MAX_M2


def _suspicious_count(value: int | None) -> bool:
    return value is not None and not 1 <= value <= SUSPICIOUS_COUNT_MAX


def _distribution(values: list[float | int]) -> dict[str, float | int | None]:
    if not values:
        return {
            name: None
            for name in (
                "min",
                "p10",
                "p25",
                "median",
                "mean",
                "p75",
                "p90",
                "max",
            )
        }
    ordered = sorted(float(value) for value in values)
    return {
        "min": _number(ordered[0]),
        "p10": _number(_percentile(ordered, 0.10)),
        "p25": _number(_percentile(ordered, 0.25)),
        "median": _number(_percentile(ordered, 0.50)),
        "mean": _number(mean(ordered)),
        "p75": _number(_percentile(ordered, 0.75)),
        "p90": _number(_percentile(ordered, 0.90)),
        "max": _number(ordered[-1]),
    }


def _percentile(values: list[float], fraction: float) -> float:
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] + (values[upper] - values[lower]) * weight


def _number(value: float) -> float | int:
    return int(value) if value.is_integer() else round(value, 3)


def _frequency(values: Any) -> dict[str, int]:
    normalized = (
        str(value) if value is not None else "<missing>" for value in values
    )
    return dict(sorted(Counter(normalized).items()))


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0
