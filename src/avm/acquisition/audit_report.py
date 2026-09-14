"""Metrics for bounded acquisition audits."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import duckdb

from avm.acquisition.models import FetchOutcome, ResponseClassification
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.mogi import MogiAdapter


class PayloadHistoryState(StrEnum):
    """Hash-only comparison state for repeated listing snapshots."""

    INSUFFICIENT_HISTORY = "insufficient_history"
    UNCHANGED = "unchanged"
    CHANGED = "changed"


@dataclass(frozen=True, slots=True)
class TurnoverTransition:
    """Observed ID-set transition between two adjacent audit runs."""

    run_id: str
    new_ids: tuple[str, ...]
    disappeared_ids: tuple[str, ...]
    reappeared_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StructuralSummary:
    """Aggregated non-semantic structure flags for valid stored snapshots."""

    checked_snapshots: int
    missing_payloads: int
    detail_container_count: int
    title_section_count: int
    attribute_section_count: int
    description_region_count: int
    listing_id_consistent_count: int
    sufficient_count: int


@dataclass(frozen=True, slots=True)
class AuditMetrics:
    """Source-level metrics derived only from linked acquisition audit runs."""

    source: str
    total_runs: int
    unique_listing_ids: int
    repeated_listing_ids: int
    transitions: tuple[TurnoverTransition, ...]
    listing_ids_with_url_changes: int
    url_changed_listing_ids: tuple[str, ...]
    manifest_details_attempted: int
    snapshot_count: int
    snapshot_persistence_rate: float
    payload_observation_count: int
    unique_payload_count: int
    referenced_physical_payload_count: int
    payload_dedup_ratio: float
    physical_payload_dedup_ratio: float
    listings_with_changed_payload: int
    listings_with_unchanged_payload: int
    payload_change_rate: float
    changed_payload_listing_ids: tuple[str, ...]
    unchanged_payload_listing_ids: tuple[str, ...]
    response_counts: dict[str, int]
    response_rates: dict[str, float]
    structural: StructuralSummary


def classify_payload_history(hashes: list[str | None]) -> PayloadHistoryState:
    """Classify repeated content solely by raw payload hashes."""

    observed = [value for value in hashes if value is not None]
    if len(observed) < 2:
        return PayloadHistoryState.INSUFFICIENT_HISTORY
    if len(set(observed)) == 1:
        return PayloadHistoryState.UNCHANGED
    return PayloadHistoryState.CHANGED


def build_audit_metrics(
    database_path: Path | str,
    *,
    source: str,
    raw_store: RawPayloadStore,
    adapter: MogiAdapter,
) -> AuditMetrics:
    """Build observation metrics without interpreting listing business content."""

    with duckdb.connect(str(database_path), read_only=True) as connection:
        snapshot_columns = {
            str(row[0])
            for row in connection.execute(
                "DESCRIBE snapshots"
            ).fetchall()
        }
        detail_filter = (
            "AND COALESCE(s.snapshot_kind, 'DETAIL') = 'DETAIL'"
            if "snapshot_kind" in snapshot_columns
            else ""
        )
        runs = connection.execute(
            """
            SELECT run_id, details_attempted
            FROM acquisition_runs
            WHERE source = ?
            ORDER BY started_at_utc, run_id
            """,
            [source],
        ).fetchall()
        discoveries = connection.execute(
            """
            SELECT d.run_id, d.source_listing_id_raw, d.listing_url
            FROM discoveries AS d
            JOIN acquisition_runs AS r ON r.run_id = d.run_id
            WHERE r.source = ?
            ORDER BY r.started_at_utc, d.discovered_at, d.discovery_id
            """,
            [source],
        ).fetchall()
        snapshots = connection.execute(
            f"""
            SELECT s.run_id, s.source_listing_id_raw, s.payload_sha256,
                   s.body_storage_path, s.fetch_outcome,
                   s.response_classification
            FROM snapshots AS s
            JOIN acquisition_runs AS r ON r.run_id = s.run_id
            WHERE r.source = ?
              {detail_filter}
            ORDER BY r.started_at_utc, s.fetched_at_utc, s.snapshot_id
            """,
            [source],
        ).fetchall()

    run_ids = [str(row[0]) for row in runs]
    manifest_details_attempted = sum(int(row[1]) for row in runs)
    ids_by_run: dict[str, set[str]] = {run_id: set() for run_id in run_ids}
    runs_by_id: dict[str, set[str]] = defaultdict(set)
    urls_by_id: dict[str, set[str]] = defaultdict(set)
    for run_id, listing_id, listing_url in discoveries:
        if listing_id is None:
            continue
        normalized_id = str(listing_id)
        ids_by_run[str(run_id)].add(normalized_id)
        runs_by_id[normalized_id].add(str(run_id))
        urls_by_id[normalized_id].add(str(listing_url))

    transitions = _build_transitions(run_ids, ids_by_run)
    hashes_by_id: dict[str, list[str | None]] = defaultdict(list)
    payload_hashes: list[str] = []
    payload_paths: set[str] = set()
    response_counts: Counter[str] = Counter()
    structural_counts: Counter[str] = Counter()
    structural_checked = 0
    missing_payloads = 0

    for (
        _run_id,
        listing_id,
        payload_hash,
        storage_path,
        fetch_outcome,
        response_classification,
    ) in snapshots:
        if listing_id is not None:
            hashes_by_id[str(listing_id)].append(
                str(payload_hash) if payload_hash is not None else None
            )
        if payload_hash is not None:
            payload_hashes.append(str(payload_hash))
        if storage_path is not None:
            payload_paths.add(str(storage_path))

        response_key = _response_key(fetch_outcome, response_classification)
        response_counts[response_key] += 1
        if response_key != ResponseClassification.VALID_LISTING.value:
            continue
        if storage_path is None:
            missing_payloads += 1
            continue
        try:
            body = raw_store.read(str(storage_path))
        except (FileNotFoundError, OSError, ValueError):
            missing_payloads += 1
            continue
        flags = adapter.inspect_structure(
            body,
            expected_listing_id=str(listing_id) if listing_id is not None else None,
        )
        structural_checked += 1
        structural_counts["detail_container"] += int(flags.has_detail_container)
        structural_counts["title_section"] += int(flags.has_title_section)
        structural_counts["attribute_section"] += int(flags.has_attribute_section)
        structural_counts["description_region"] += int(flags.has_description_region)
        structural_counts["listing_id_consistent"] += int(
            flags.listing_id_consistent
        )
        structural_counts["sufficient"] += int(
            flags.sufficient_for_future_parser
        )

    history_states = {
        listing_id: classify_payload_history(hashes)
        for listing_id, hashes in hashes_by_id.items()
    }
    changed_payload_ids = tuple(
        sorted(
            listing_id
            for listing_id, state in history_states.items()
            if state is PayloadHistoryState.CHANGED
        )
    )
    unchanged_payload_ids = tuple(
        sorted(
            listing_id
            for listing_id, state in history_states.items()
            if state is PayloadHistoryState.UNCHANGED
        )
    )
    url_changed_ids = tuple(
        sorted(listing_id for listing_id, urls in urls_by_id.items() if len(urls) > 1)
    )
    payload_observation_count = len(payload_hashes)
    unique_payload_count = len(set(payload_hashes))
    dedup_ratio = (
        0.0
        if payload_observation_count == 0
        else 1.0 - (unique_payload_count / payload_observation_count)
    )
    snapshot_count = len(snapshots)
    canonical_response_keys = (
        ResponseClassification.VALID_LISTING.value,
        ResponseClassification.SOFT_404.value,
        ResponseClassification.BLOCK_OR_INTERSTITIAL.value,
        ResponseClassification.UNEXPECTED_CONTENT.value,
        "http_or_network_failure",
    )
    normalized_counts = {
        key: response_counts.get(key, 0) for key in canonical_response_keys
    }
    response_rates = {
        key: (count / snapshot_count if snapshot_count else 0.0)
        for key, count in normalized_counts.items()
    }

    return AuditMetrics(
        source=source,
        total_runs=len(runs),
        unique_listing_ids=len(runs_by_id),
        repeated_listing_ids=sum(
            len(observed_runs) >= 2 for observed_runs in runs_by_id.values()
        ),
        transitions=transitions,
        listing_ids_with_url_changes=len(url_changed_ids),
        url_changed_listing_ids=url_changed_ids,
        manifest_details_attempted=manifest_details_attempted,
        snapshot_count=snapshot_count,
        snapshot_persistence_rate=(
            snapshot_count / manifest_details_attempted
            if manifest_details_attempted
            else 0.0
        ),
        payload_observation_count=payload_observation_count,
        unique_payload_count=unique_payload_count,
        referenced_physical_payload_count=len(payload_paths),
        payload_dedup_ratio=dedup_ratio,
        physical_payload_dedup_ratio=(
            0.0
            if payload_observation_count == 0
            else 1.0 - (len(payload_paths) / payload_observation_count)
        ),
        listings_with_changed_payload=len(changed_payload_ids),
        listings_with_unchanged_payload=len(unchanged_payload_ids),
        payload_change_rate=(
            len(changed_payload_ids)
            / (len(changed_payload_ids) + len(unchanged_payload_ids))
            if changed_payload_ids or unchanged_payload_ids
            else 0.0
        ),
        changed_payload_listing_ids=changed_payload_ids,
        unchanged_payload_listing_ids=unchanged_payload_ids,
        response_counts=normalized_counts,
        response_rates=response_rates,
        structural=StructuralSummary(
            checked_snapshots=structural_checked,
            missing_payloads=missing_payloads,
            detail_container_count=structural_counts["detail_container"],
            title_section_count=structural_counts["title_section"],
            attribute_section_count=structural_counts["attribute_section"],
            description_region_count=structural_counts["description_region"],
            listing_id_consistent_count=structural_counts[
                "listing_id_consistent"
            ],
            sufficient_count=structural_counts["sufficient"],
        ),
    )


def format_audit_report(metrics: AuditMetrics) -> str:
    """Render a compact human-readable audit report."""

    lines = [
        f"source={metrics.source}",
        f"total_runs={metrics.total_runs}",
        f"unique_listing_ids={metrics.unique_listing_ids}",
        f"repeated_listing_ids={metrics.repeated_listing_ids}",
        f"listing_ids_with_url_changes={metrics.listing_ids_with_url_changes}",
        "url_changed_listing_ids=" + _format_ids(metrics.url_changed_listing_ids),
        f"manifest_details_attempted={metrics.manifest_details_attempted}",
        f"snapshot_count={metrics.snapshot_count}",
        f"snapshot_persistence_rate={metrics.snapshot_persistence_rate:.3f}",
        f"payload_observation_count={metrics.payload_observation_count}",
        f"unique_payload_count={metrics.unique_payload_count}",
        "referenced_physical_payload_count="
        f"{metrics.referenced_physical_payload_count}",
        f"payload_dedup_ratio={metrics.payload_dedup_ratio:.3f}",
        "physical_payload_dedup_ratio="
        f"{metrics.physical_payload_dedup_ratio:.3f}",
        "listings_with_changed_payload="
        f"{metrics.listings_with_changed_payload}",
        "listings_with_unchanged_payload="
        f"{metrics.listings_with_unchanged_payload}",
        f"payload_change_rate={metrics.payload_change_rate:.3f}",
        "changed_payload_listing_ids="
        + _format_ids(metrics.changed_payload_listing_ids),
        "unchanged_payload_listing_ids="
        + _format_ids(metrics.unchanged_payload_listing_ids),
    ]
    for transition in metrics.transitions:
        lines.append(
            f"run={transition.run_id} new_ids={len(transition.new_ids)} "
            f"disappeared_ids={len(transition.disappeared_ids)} "
            f"reappeared_ids={len(transition.reappeared_ids)} "
            f"new_id_values={_format_ids(transition.new_ids)} "
            f"disappeared_id_values={_format_ids(transition.disappeared_ids)} "
            f"reappeared_id_values={_format_ids(transition.reappeared_ids)}"
        )
    for key, count in metrics.response_counts.items():
        lines.append(
            f"response_{key}={count} rate={metrics.response_rates[key]:.3f}"
        )
    structural = metrics.structural
    lines.extend(
        (
            f"structure_checked_snapshots={structural.checked_snapshots}",
            f"structure_missing_payloads={structural.missing_payloads}",
            f"structure_detail_container={structural.detail_container_count}",
            f"structure_title_section={structural.title_section_count}",
            f"structure_attribute_section={structural.attribute_section_count}",
            f"structure_description_region={structural.description_region_count}",
            "structure_listing_id_consistent="
            f"{structural.listing_id_consistent_count}",
            f"structure_sufficient={structural.sufficient_count}",
        )
    )
    return "\n".join(lines)


def _build_transitions(
    run_ids: list[str],
    ids_by_run: dict[str, set[str]],
) -> tuple[TurnoverTransition, ...]:
    transitions: list[TurnoverTransition] = []
    previous: set[str] | None = None
    ever_seen: set[str] = set()
    for run_id in run_ids:
        current = ids_by_run[run_id]
        new_ids = current - ever_seen
        disappeared = set() if previous is None else previous - current
        reappeared = set() if previous is None else (current & ever_seen) - previous
        transitions.append(
            TurnoverTransition(
                run_id=run_id,
                new_ids=tuple(sorted(new_ids)),
                disappeared_ids=tuple(sorted(disappeared)),
                reappeared_ids=tuple(sorted(reappeared)),
            )
        )
        ever_seen.update(current)
        previous = current
    return tuple(transitions)


def _format_ids(values: tuple[str, ...]) -> str:
    return ",".join(values) if values else "-"


def _response_key(fetch_outcome: str, classification: str | None) -> str:
    if classification in {
        item.value
        for item in (
            ResponseClassification.VALID_LISTING,
            ResponseClassification.SOFT_404,
            ResponseClassification.BLOCK_OR_INTERSTITIAL,
            ResponseClassification.UNEXPECTED_CONTENT,
        )
    }:
        return str(classification)
    if fetch_outcome in {
        item.value
        for item in (
            FetchOutcome.HTTP_ERROR,
            FetchOutcome.TIMEOUT,
            FetchOutcome.CONNECTION_ERROR,
            FetchOutcome.UNKNOWN_ERROR,
        )
    }:
        return "http_or_network_failure"
    return ResponseClassification.UNEXPECTED_CONTENT.value
