"""Offline project/spatial enrichment and bounded Mogi detail acquisition."""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import duckdb

from avm.acquisition.fetcher import FetchResult
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import (
    AcquisitionRun,
    DiscoveryObservation,
    ResponseClassification,
)
from avm.acquisition.pipeline import capture_snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.parsing.models import ParsedListing
from avm.parsing.mogi import parse_mogi_snapshot
from avm.sources.mogi import MogiAdapter

HANOI_REFERENCE_LATITUDE = 21.028511
HANOI_REFERENCE_LONGITUDE = 105.804817
PROJECT_DICTIONARY_VERSION = "mogi-project-v0.1"
MAX_NEW_DETAIL_REQUESTS = 80


class FetchClient(Protocol):
    def fetch(self, request_url: str) -> FetchResult:
        """Fetch one detail URL."""


@dataclass(frozen=True, slots=True)
class EnrichmentRunResult:
    run_id: str
    status: str
    attempted: int
    valid: int
    selected_ids: tuple[str, ...]
    response_counts: dict[str, int]
    request_urls: tuple[str, ...]


_PROJECT_ALIASES = {
    "vinhomes d'capitale": "Vinhomes D'Capitale",
    "vinhomes d'capital": "Vinhomes D'Capitale",
    "d'capitale": "Vinhomes D'Capitale",
    "ecolife capitol": "Ecolife Capitol",
    "imperial garden": "IMPERIA GARDEN",
    "imperia garden": "IMPERIA GARDEN",
    "mulberry lane": "Mulberry Lane",
    "seasons avenue": "Seasons Avenue",
    "phuong dong green park": "Phương Đông Green Park",
    "phương đông green park": "Phương Đông Green Park",
    "him lam thach ban 2": "Chung cư Him Lam Thạch Bàn 2",
    "ban dao linh dam": "Chung Cư Bán Đảo Linh Đàm",
    "tttm hoang quoc viet": "TTTM Hoàng Quốc Việt",
    "bac ha trung van": "Bắc Hà Trung Văn",
}
_PROJECT_ID_PATTERN = re.compile(r"-prj(\d+)(?:[/?#]|$)", re.IGNORECASE)


def select_detail_enrichment_ids(
    rows: Iterable[Mapping[str, Any]],
    *,
    existing_detail_ids: set[str],
    max_requests: int = MAX_NEW_DETAIL_REQUESTS,
) -> tuple[str, ...]:
    """Select a deterministic, stratified subset without using target values."""

    if not 0 <= max_requests <= MAX_NEW_DETAIL_REQUESTS:
        raise ValueError(
            f"max_requests must be between 0 and {MAX_NEW_DETAIL_REQUESTS}"
        )
    candidates = [
        dict(row)
        for row in rows
        if str(row.get("source_listing_id")) not in existing_detail_ids
    ]
    candidates.sort(key=lambda row: str(row.get("source_listing_id")))
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        price = _number(row.get("asking_price_vnd"))
        area = _float(row.get("area_m2"))
        keys = {
            f"district:{row.get('district') or '<missing>'}",
            f"price:{_price_band(price, candidates)}",
            f"area:{_area_band(area)}",
            "project:missing",
        }
        for key in sorted(keys):
            buckets[key].append(row)
    selected: list[str] = []
    selected_ids: set[str] = set()
    bucket_values = [buckets[key] for key in sorted(buckets)]
    while len(selected) < max_requests and any(bucket_values):
        for bucket in bucket_values:
            while bucket and str(bucket[0].get("source_listing_id")) in selected_ids:
                bucket.pop(0)
            if not bucket:
                continue
            listing_id = str(bucket.pop(0)["source_listing_id"])
            selected.append(listing_id)
            selected_ids.add(listing_id)
            if len(selected) >= max_requests:
                break
    return tuple(selected)


def load_latest_detail_parses(
    database_path: Path | str,
    *,
    raw_store: RawPayloadStore,
    source_listing_ids: set[str] | None = None,
) -> dict[str, ParsedListing]:
    """Replay the latest valid detail snapshot for each requested ID."""

    with duckdb.connect(str(database_path), read_only=True) as connection:
        rows = connection.execute(
            """
            SELECT source_listing_id_raw, snapshot_id,
                   COALESCE(final_url, request_url), epoch_us(fetched_at_utc),
                   payload_sha256, body_storage_path
            FROM snapshots
            WHERE source = 'mogi' AND snapshot_kind = 'DETAIL'
              AND response_classification = 'valid_listing'
              AND source_listing_id_raw IS NOT NULL
            ORDER BY fetched_at_utc DESC, snapshot_id DESC
            """
        ).fetchall()
    result: dict[str, ParsedListing] = {}
    for listing_id, snapshot_id, url, epoch, digest, storage_path in rows:
        key = str(listing_id)
        if source_listing_ids is not None and key not in source_listing_ids:
            continue
        if key in result:
            continue
        try:
            result[key] = parse_mogi_snapshot(
                raw_store.read(str(storage_path)),
                snapshot_id=str(snapshot_id),
                payload_sha256=str(digest),
                source_listing_id=key,
                url=str(url),
                crawl_timestamp=datetime.fromtimestamp(int(epoch) / 1_000_000, UTC),
            )
        except (OSError, ValueError):
            continue
    return result


def extract_project_evidence(
    *,
    title: str | None,
    listing_url: str | None,
    description: str | None = None,
    explicit_name: str | None = None,
    explicit_id: str | None = None,
    explicit_source: str | None = None,
) -> dict[str, Any]:
    """Extract conservative project evidence without reading price or area."""

    if explicit_name:
        source = {
            "MOGI_INTERNAL_PRJ_LINK": "MOGI_INTERNAL_PRJ_LINK",
            "MOGI_PROJECT_SECTION": "PROJECT_SECTION",
        }.get(explicit_source or "", "PROJECT_SECTION")
        return _project_result(
            raw=explicit_name,
            source=source,
            confidence=0.98 if explicit_id or explicit_source else 0.90,
            project_id=explicit_id,
        )
    for source, text, confidence in (
        ("TITLE_EXPLICIT", title, 0.88),
        ("URL_EXPLICIT", listing_url, 0.92),
        ("DESCRIPTION_EXPLICIT", description, 0.80),
    ):
        folded = _fold(text)
        for alias, canonical in sorted(
            _PROJECT_ALIASES.items(), key=lambda item: -len(item[0])
        ):
            if _fold(alias) in folded:
                project_id = None
                if source == "URL_EXPLICIT":
                    match = _PROJECT_ID_PATTERN.search(text or "")
                    project_id = f"prj{match.group(1)}" if match else None
                return _project_result(
                    raw=canonical,
                    source=source,
                    confidence=confidence,
                    project_id=project_id,
                )
    match = _PROJECT_ID_PATTERN.search(listing_url or "")
    if match:
        return _project_result(
            raw=None,
            source="URL_EXPLICIT",
            confidence=0.90,
            project_id=f"prj{match.group(1)}",
        )
    return _project_result()


def build_v02_rows(
    canonical_rows: Iterable[Mapping[str, Any]],
    detail_parses: Mapping[str, ParsedListing],
) -> list[dict[str, Any]]:
    """Add project and spatial evidence to v0.1 rows without changing target."""

    enriched: list[dict[str, Any]] = []
    for source_row in canonical_rows:
        row = dict(source_row)
        listing_id = str(row["source_listing_id"])
        detail = detail_parses.get(listing_id)
        evidence = extract_project_evidence(
            title=(detail.title_raw if detail else row.get("title_raw")),
            listing_url=(detail.url if detail else row.get("listing_url")),
            description=detail.description_raw if detail else None,
            explicit_name=detail.project_name_raw if detail else None,
            explicit_id=detail.project_id_raw if detail else None,
            explicit_source=detail.project_source if detail else None,
        )
        latitude = detail.latitude if detail else None
        longitude = detail.longitude if detail else None
        distance = haversine_km(
            latitude,
            longitude,
            HANOI_REFERENCE_LATITUDE,
            HANOI_REFERENCE_LONGITUDE,
        )
        row.update(
            {
                "project_name_raw": evidence["project_name_raw"],
                "project_name_candidate": evidence["project_name_candidate"],
                "project_canonical": evidence["project_canonical"],
                "project_id_raw": evidence["project_id_raw"],
                "project_source": evidence["project_source"],
                "project_confidence": evidence["project_confidence"],
                "latitude": latitude,
                "longitude": longitude,
                "coordinate_source": detail.coordinate_source if detail else None,
                "coordinate_hanoi_plausible": (
                    detail.coordinate_hanoi_plausible if detail else None
                ),
                "distance_to_hanoi_center_km": distance,
                "project_missing": evidence["project_canonical"] is None,
                "coordinates_missing": distance is None,
                "project_dictionary_version": PROJECT_DICTIONARY_VERSION,
                "has_detail_validation": bool(row.get("has_detail_validation"))
                or detail is not None,
            }
        )
        enriched.append(row)
    return enriched


def haversine_km(
    latitude: float | None,
    longitude: float | None,
    reference_latitude: float,
    reference_longitude: float,
) -> float | None:
    """Return distance in kilometres, or null for missing/invalid coordinates."""

    if latitude is None or longitude is None:
        return None
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return None
    radius = 6371.0088
    lat1, lat2 = math.radians(reference_latitude), math.radians(latitude)
    delta_lat = math.radians(latitude - reference_latitude)
    delta_lon = math.radians(longitude - reference_longitude)
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return radius * 2 * math.asin(math.sqrt(value))


def write_v02_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    """Write v0.2 rows with explicit, stable column types."""

    base = (
        ("source", "VARCHAR"),
        ("source_listing_id", "VARCHAR"),
        ("listing_url", "VARCHAR"),
        ("crawl_timestamp", "TIMESTAMPTZ"),
        ("published_at", "VARCHAR"),
        ("title_raw", "VARCHAR"),
        ("asking_price_vnd", "BIGINT"),
        ("asking_price_log", "DOUBLE"),
        ("area_m2", "DOUBLE"),
        ("bedrooms", "INTEGER"),
        ("bathrooms", "INTEGER"),
        ("location_raw", "VARCHAR"),
        ("district", "VARCHAR"),
        ("asking_price_per_m2", "DOUBLE"),
        ("card_parser_version", "VARCHAR"),
        ("detail_parser_version", "VARCHAR"),
        ("has_detail_validation", "BOOLEAN"),
        ("listing_type", "VARCHAR"),
        ("out_of_scope_candidate", "BOOLEAN"),
        ("quality_status", "VARCHAR"),
        ("exclusion_reasons", "VARCHAR"),
        ("primary_exclusion_reason", "VARCHAR"),
        ("quality_flags", "VARCHAR"),
        ("detail_quality_flags", "VARCHAR"),
    )
    extras = (
        ("project_name_raw", "VARCHAR"),
        ("project_name_candidate", "VARCHAR"),
        ("project_canonical", "VARCHAR"),
        ("project_id_raw", "VARCHAR"),
        ("project_source", "VARCHAR"),
        ("project_confidence", "DOUBLE"),
        ("latitude", "DOUBLE"),
        ("longitude", "DOUBLE"),
        ("coordinate_source", "VARCHAR"),
        ("coordinate_hanoi_plausible", "BOOLEAN"),
        ("distance_to_hanoi_center_km", "DOUBLE"),
        ("project_missing", "BOOLEAN"),
        ("coordinates_missing", "BOOLEAN"),
        ("project_dictionary_version", "VARCHAR"),
    )
    columns = base + extras
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE enriched ("
            + ", ".join(f"{name} {kind}" for name, kind in columns)
            + ")"
        )
        if rows:
            placeholders = ", ".join("?" for _ in columns)
            connection.executemany(
                f"INSERT INTO enriched VALUES ({placeholders})",
                [tuple(row.get(name) for name, _ in columns) for row in rows],
            )
        connection.execute(
            "COPY enriched TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
            [str(path.resolve())],
        )


def load_canonical_rows(path: Path | str) -> list[dict[str, Any]]:
    """Load v0.1 rows without requesting timezone objects from DuckDB."""

    columns = (
        "source, source_listing_id, listing_url, published_at, title_raw, "
        "asking_price_vnd, asking_price_log, area_m2, bedrooms, bathrooms, "
        "location_raw, district, asking_price_per_m2, card_parser_version, "
        "detail_parser_version, has_detail_validation, listing_type, "
        "out_of_scope_candidate, quality_status, exclusion_reasons, "
        "primary_exclusion_reason, quality_flags, detail_quality_flags"
    )
    with duckdb.connect() as connection:
        rows = connection.execute(
            f"""
            SELECT {columns}, CAST(crawl_timestamp AS VARCHAR)
            FROM read_parquet(?)
            ORDER BY source_listing_id
            """,
            [str(path)],
        ).fetchall()
    names = tuple(item.split(",")[0].strip() for item in columns.split(",")) + (
        "crawl_timestamp_raw",
    )
    result = []
    for values in rows:
        row = dict(zip(names, values, strict=True))
        row["crawl_timestamp"] = _parse_timestamp(row.pop("crawl_timestamp_raw"))
        result.append(row)
    return result


def build_v02_report(
    rows: list[dict[str, Any]],
    *,
    before_rows: list[dict[str, Any]] | None = None,
    enrichment: EnrichmentRunResult | None = None,
) -> dict[str, Any]:
    """Summarize project support and coordinate coverage."""

    def coverage(values: Iterable[Any]) -> dict[str, Any]:
        values = list(values)
        count = sum(value is not None for value in values)
        return {"count": count, "rate": count / len(values) if values else 0.0}

    project_values = [row.get("project_canonical") for row in rows]
    project_counts = Counter(value for value in project_values if value is not None)
    support = Counter(project_counts.values())
    high_confidence_project_count = sum(
        value is not None
        for value, confidence in zip(
            project_values,
            (row.get("project_confidence") for row in rows),
            strict=True,
        )
        if value is not None and confidence is not None and float(confidence) >= 0.90
    )
    coords = [
        row
        for row in rows
        if row.get("latitude") is not None and row.get("longitude") is not None
    ]
    report: dict[str, Any] = {
        "dataset_version": "0.2",
        "row_count": len(rows),
        "project_coverage": coverage(project_values),
        "high_confidence_project_coverage": {
            "count": high_confidence_project_count,
            "rate": (
                high_confidence_project_count / len(rows) if rows else 0.0
            ),
            "threshold": 0.90,
        },
        "project_candidate_coverage": coverage(
            row.get("project_name_candidate") for row in rows
        ),
        "coordinate_coverage": {
            "count": len(coords),
            "rate": len(coords) / len(rows) if rows else 0.0,
        },
        "project_unique_count": len(project_counts),
        "project_support_distribution": {
            "at_least_2": sum(value >= 2 for value in project_counts.values()),
            "at_least_3": sum(value >= 3 for value in project_counts.values()),
            "at_least_5": sum(value >= 5 for value in project_counts.values()),
            "histogram": dict(sorted(Counter(support).items())),
        },
        "coordinate_reference": {
            "latitude": HANOI_REFERENCE_LATITUDE,
            "longitude": HANOI_REFERENCE_LONGITUDE,
            "meaning": "fixed engineering reference point, not an official CBD",
        },
        "detail_enrichment_run": _run_dict(enrichment),
        "limitations": [
            (
                "Coordinates may represent a project/building or representative "
                "location, not the exact apartment."
            ),
            "Project identity is source-listing evidence, not full entity resolution.",
            "No project price aggregate or target-derived mapping is used.",
            "Missing coordinates are not replaced by district centroids.",
        ],
    }
    if before_rows is not None:
        before = build_v02_report(before_rows)
        report["before_network"] = {
            "project_coverage": before["project_coverage"],
            "high_confidence_project_coverage": before[
                "high_confidence_project_coverage"
            ],
            "project_candidate_coverage": before["project_candidate_coverage"],
            "coordinate_coverage": before["coordinate_coverage"],
            "project_unique_count": before["project_unique_count"],
        }
    return report


def start_detail_enrichment_run(
    metadata_store: MetadataStore,
    *,
    max_requests: int,
    request_delay_seconds: float,
    configuration: Mapping[str, Any],
) -> str:
    """Create a manifest for a detail-only enrichment run."""

    run_id = uuid.uuid4().hex
    now = datetime.now(UTC)
    metadata_store.insert_acquisition_run(
        AcquisitionRun(
            run_id=run_id,
            source="mogi",
            started_at_utc=now,
            configuration=dict(configuration),
            discovery_urls=(),
            discovery_pages_requested=0,
            detail_limit=max_requests,
            request_delay_seconds=request_delay_seconds,
        )
    )
    return run_id


def fetch_detail_enrichment(
    *,
    database_path: Path | str,
    metadata_store: MetadataStore,
    raw_store: RawPayloadStore,
    adapter: MogiAdapter,
    fetcher: FetchClient,
    canonical_rows: list[dict[str, Any]],
    selected_ids: tuple[str, ...],
    run_id: str,
    crawler_version: str,
) -> EnrichmentRunResult:
    """Fetch a sequential bounded detail sample and stop on access signals."""

    provenance = _load_discovery_provenance(database_path, set(selected_ids))
    attempted = 0
    valid = 0
    counts: Counter[str] = Counter()
    urls: list[str] = []
    status = "completed"
    by_id = {str(row["source_listing_id"]): row for row in canonical_rows}
    for listing_id in selected_ids:
        row = by_id[listing_id]
        detail_provenance = provenance.get(listing_id, {})
        observation = DiscoveryObservation(
            source="mogi",
            discovered_at=detail_provenance.get("discovered_at", datetime.now(UTC)),
            listing_url=str(row["listing_url"]),
            source_listing_id_raw=listing_id,
            discovery_url=str(
                detail_provenance.get("discovery_url", MogiAdapter.DEFAULT_SEARCH_URL)
            ),
            search_filter_params={"acquisition_frame": "hanoi_apartment_sale"},
            sort_order=None,
            page_or_cursor=detail_provenance.get("page_or_cursor"),
            rank_on_page=detail_provenance.get("rank_on_page"),
            promoted_flag_raw=None,
            run_id=run_id,
        )
        fetched = adapter.fetch_detail(observation, fetcher)
        attempted += 1
        urls.append(observation.listing_url)
        classification = adapter.classify_response(fetched)
        key = (
            classification.value
            if classification is not None
            else "http_or_network_failure"
        )
        counts[key] += 1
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
        if (
            fetched.http_status in {403, 429}
            or classification is ResponseClassification.BLOCK_OR_INTERSTITIAL
        ):
            status = "stopped_block_or_rate_control"
            break
        if (
            classification is ResponseClassification.VALID_LISTING
            and snapshot.body_storage_path
        ):
            valid += 1
    metadata_store.finish_acquisition_run(
        run_id,
        ended_at_utc=datetime.now(UTC),
        status=status,
        listings_discovered=0,
        details_attempted=attempted,
        classification_counts=dict(sorted(counts.items())),
    )
    return EnrichmentRunResult(
        run_id=run_id,
        status=status,
        attempted=attempted,
        valid=valid,
        selected_ids=selected_ids,
        response_counts=dict(sorted(counts.items())),
        request_urls=tuple(urls),
    )


def _load_discovery_provenance(
    database_path: Path | str, listing_ids: set[str]
) -> dict[str, dict[str, Any]]:
    if not listing_ids:
        return {}
    with duckdb.connect(str(database_path), read_only=True) as connection:
        rows = connection.execute(
            """
            SELECT source_listing_id_raw, discovery_url, page_or_cursor,
                   rank_on_page, epoch_us(discovered_at)
            FROM discoveries
            WHERE source = 'mogi' AND source_listing_id_raw IS NOT NULL
            ORDER BY discovered_at DESC, discovery_id DESC
            """
        ).fetchall()
    result: dict[str, dict[str, Any]] = {}
    for listing_id, url, page, rank, epoch in rows:
        key = str(listing_id)
        if key in listing_ids and key not in result:
            result[key] = {
                "discovery_url": str(url),
                "page_or_cursor": str(page) if page is not None else None,
                "rank_on_page": int(rank) if rank is not None else None,
                "discovered_at": datetime.fromtimestamp(int(epoch) / 1_000_000, UTC),
            }
    return result


def _project_result(
    *,
    raw: str | None = None,
    source: str | None = None,
    confidence: float | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    canonical = _canonical_project(raw) if raw else None
    return {
        "project_name_raw": raw,
        "project_name_candidate": raw,
        "project_canonical": canonical,
        "project_id_raw": project_id,
        "project_source": source,
        "project_confidence": confidence,
    }


def _canonical_project(value: str) -> str | None:
    cleaned = " ".join(value.replace("’", "'").split()).strip()
    if not cleaned:
        return None
    folded = _fold(cleaned)
    for alias, canonical in sorted(
        _PROJECT_ALIASES.items(), key=lambda item: -len(item[0])
    ):
        folded_alias = _fold(alias)
        if folded == folded_alias or folded_alias in folded:
            return canonical
    return cleaned


def _fold(value: str | None) -> str:
    import unicodedata

    text = unicodedata.normalize("NFKD", value or "").lower()
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(text.replace("đ", "d").replace("’", "'").split())


def _parse_timestamp(value: Any) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace(" ", "T"))
    return parsed.astimezone(UTC)


def _number(value: Any) -> int | None:
    return int(value) if value is not None else None


def _float(value: Any) -> float | None:
    return float(value) if value is not None else None


def _price_band(value: int | None, rows: list[dict[str, Any]]) -> str:
    values = sorted(
        int(row["asking_price_vnd"])
        for row in rows
        if row.get("asking_price_vnd") is not None
    )
    if value is None or not values:
        return "missing"
    index = values.index(value) if value in values else 0
    return (
        "low"
        if index < len(values) / 3
        else "high"
        if index >= 2 * len(values) / 3
        else "middle"
    )


def _area_band(value: float | None) -> str:
    if value is None:
        return "missing"
    return "small" if value < 70 else "large" if value >= 120 else "middle"


def _run_dict(run: EnrichmentRunResult | None) -> dict[str, Any] | None:
    if run is None:
        return None
    return {
        "run_id": run.run_id,
        "status": run.status,
        "attempted": run.attempted,
        "valid": run.valid,
        "selected_ids": list(run.selected_ids),
        "response_counts": run.response_counts,
        "request_urls": list(run.request_urls),
    }
