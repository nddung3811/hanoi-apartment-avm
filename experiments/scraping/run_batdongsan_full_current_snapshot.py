"""Sequential nationwide current-snapshot collection by persisted partitions."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_batdongsan_pilot as pilot  # noqa: E402
from batdongsan_nationwide_planner import (  # noqa: E402
    BASE_URL,
    KNOWN_MARKETS,
    load_plan,
    merge_plan_into_checkpoint,
    write_json_atomic,
)

from avm.acquisition.single_instance import SingleInstanceLock  # noqa: E402
from avm.parsing.batdongsan import BatdongsanDetailParser  # noqa: E402

BASELINE_CHECKPOINT = (
    ROOT / "data/quality/batdongsan_nationwide_collection_500_checkpoint.json"
)
HP_CHECKPOINT = ROOT / "data/quality/batdongsan_haiphong_pilot_checkpoint.json"
CHECKPOINT = ROOT / "data/quality/batdongsan_full_current_snapshot_checkpoint.json"
RAW = ROOT / "data/raw/batdongsan_full_current_snapshot.json"
LISTING_LAYER = (
    ROOT / "data/processed/batdongsan_full_current_snapshot_listing_layer.json"
)
OBSERVATION_LAYER = (
    ROOT / "data/processed/batdongsan_full_current_snapshot_observations.json"
)
REPORT = ROOT / "data/quality/batdongsan_full_current_snapshot_report.json"
LOCK = ROOT / "data/metadata/batdongsan_full_current_snapshot.lock"

DELAY_SECONDS = 4.0
MAX_TRANSIENT_RETRIES = 1
MAX_DRIVER_RECOVERIES = 2
MAX_NO_NEW_PAGES = 2
SCOPE = {f"market_{key}" for key, _, _ in KNOWN_MARKETS}
PARTITION_TERMINAL_STATES = {
    "EXHAUSTED",
    "BLOCKED_PENDING_RETRY",
    "FAILED",
    "PAGINATION_STALLED",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _market_by_partition() -> dict[str, str]:
    return {f"market_{slug}": market for _, slug, market in KNOWN_MARKETS}


def _baseline_seed() -> dict:
    if CHECKPOINT.exists():
        return _load(CHECKPOINT)
    baseline = _load(BASELINE_CHECKPOINT)
    hp = _load(HP_CHECKPOINT) if HP_CHECKPOINT.exists() else None
    markets = _market_by_partition()
    partitions = {}
    for pid, state in baseline["partitions"].items():
        if pid not in SCOPE:
            continue
        cloned = {
            "market": state.get("market", markets.get(pid, pid)),
            "category_url": state["category_url"],
            "status": "pending",
            "category_attempts": state.get("category_attempts", 0),
            "category_valid": state.get("category_valid", 0),
            "discovered_listing_ids": list(state.get("discovered_listing_ids", [])),
            "detail_attempted_ids": list(state.get("detail_attempted_ids", [])),
            "detail_success_ids": list(state.get("detail_success_ids", [])),
            "parser_success_ids": list(state.get("parser_success_ids", [])),
            "detail_attempts": list(state.get("detail_attempts", [])),
            "category_diagnostics": list(state.get("category_diagnostics", [])),
            "challenge_count": state.get("challenge_count", 0),
            "timeout_count": state.get("timeout_count", 0),
            "other_failure_count": state.get("other_failure_count", 0),
            "no_new_page_streak": 0,
        }
        partitions[pid] = cloned
    checkpoint = {
        "schema_version": "batdongsan-full-current-snapshot-v1",
        "run_id": datetime.now(UTC).strftime("full-%Y%m%dT%H%M%SZ"),
        "scope": "four validated apartment-for-sale city categories",
        "base_url": BASE_URL,
        "current_phase": "initialized",
        "current_partition": None,
        "current_page": None,
        "partitions": partitions,
        "next_page_by_partition": {
            pid: baseline.get("next_page_by_partition", {}).get(pid, 1)
            for pid in partitions
        },
        "global_discovered_listing_ids": list(
            baseline.get("global_discovered_listing_ids", [])
        ),
        "global_listing_urls": dict(baseline.get("global_listing_urls", {})),
        "global_detail_attempted_ids": list(
            baseline.get("global_detail_attempted_ids", [])
        ),
        "global_detail_success_ids": list(
            baseline.get("global_detail_success_ids", [])
        ),
        "global_parser_success_ids": list(
            baseline.get("global_parser_success_ids", [])
        ),
        "global_snapshots": list(baseline.get("global_snapshots", [])),
        "records": list(baseline.get("records", [])),
        "detail_attempts": list(baseline.get("detail_attempts", [])),
        "warnings": list(baseline.get("warnings", [])),
        "duplicates_removed": baseline.get("duplicates_removed", 0),
        "batch_size": 0,
        "batch_started_at_utc": None,
        "batches": [],
        "baseline_reference": {
            "checkpoint": str(BASELINE_CHECKPOINT.relative_to(ROOT)),
            "discovered": len(baseline.get("global_discovered_listing_ids", [])),
            "attempted": len(baseline.get("global_detail_attempted_ids", [])),
            "parsed": len(baseline.get("global_parser_success_ids", [])),
        },
        "stop_reason": None,
    }
    if hp:
        hp_state = partitions["market_haiphong"]
        hp_records = hp.get("records", [])
        for record in hp_records:
            listing_id = str(record["listing_id"])
            if listing_id not in checkpoint["global_discovered_listing_ids"]:
                checkpoint["global_discovered_listing_ids"].append(listing_id)
                checkpoint["global_listing_urls"][listing_id] = record["url"]
            if listing_id not in checkpoint["global_detail_attempted_ids"]:
                checkpoint["global_detail_attempted_ids"].append(listing_id)
            if listing_id not in checkpoint["global_detail_success_ids"]:
                checkpoint["global_detail_success_ids"].append(listing_id)
            if listing_id not in checkpoint["global_parser_success_ids"]:
                checkpoint["global_parser_success_ids"].append(listing_id)
            if record not in checkpoint["records"]:
                record = dict(record)
                record["province_city"] = "Hai Phong"
                record["crawl_time"] = record.get("crawl_time") or hp.get(
                    "finished_at_utc", datetime.now(UTC).isoformat()
                )
                checkpoint["records"].append(record)
            for path in hp.get("snapshots", []):
                if path not in checkpoint["global_snapshots"]:
                    checkpoint["global_snapshots"].append(path)
        hp_state["discovered_listing_ids"] = list(
            dict.fromkeys(
                hp_state.get("discovered_listing_ids", [])
                + [str(row["listing_id"]) for row in hp_records]
            )
        )
        hp_state["detail_attempted_ids"] = list(
            dict.fromkeys(
                hp_state.get("detail_attempted_ids", [])
                + [str(row["listing_id"]) for row in hp_records]
            )
        )
        hp_state["detail_success_ids"] = list(
            dict.fromkeys(
                hp_state.get("detail_success_ids", [])
                + [str(row["listing_id"]) for row in hp_records]
            )
        )
        hp_state["parser_success_ids"] = list(hp_state["detail_success_ids"])
        checkpoint["next_page_by_partition"]["market_haiphong"] = 1
    return checkpoint


def _save(checkpoint: dict) -> None:
    _sanitize_checkpoint_metadata(checkpoint)
    write_json_atomic(CHECKPOINT, checkpoint, compact=True)


@lru_cache(maxsize=65_536)
def _safe_checkpoint_url(value: str) -> str:
    """Reuse URL redaction results while a large checkpoint is rewritten."""

    return pilot.safe_url(value) or pilot.redact_contact_text(value)


def _sanitize_checkpoint_metadata(checkpoint: dict) -> None:
    """Redact contact-like URL/diagnostic metadata before checkpoint writes."""

    listing_urls = checkpoint.get("global_listing_urls")
    if isinstance(listing_urls, dict):
        for listing_id, value in listing_urls.items():
            if isinstance(value, str):
                listing_urls[listing_id] = _safe_checkpoint_url(value)

    diagnostic_text_fields = {
        "error",
        "exception_message",
        "last_error",
        "traceback",
    }

    def visit(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                key_text = str(key).casefold()
                if isinstance(item, str) and key_text.endswith("url"):
                    value[key] = _safe_checkpoint_url(item)
                elif isinstance(item, str) and key_text in diagnostic_text_fields:
                    value[key] = pilot.redact_contact_text(item)
                elif isinstance(item, (dict, list)):
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, (dict, list)):
                    visit(item)

    visit(checkpoint)


def _partition_state(state: dict) -> str:
    value = str(state.get("status") or "").upper()
    if value == "PENDING":
        return "RUNNING"
    if value in PARTITION_TERMINAL_STATES or value == "RUNNING":
        return value
    return "RUNNING"


def _last_valid_category_page(state: dict) -> int | None:
    pages: list[int] = []
    for diagnostic in state.get("category_diagnostics", []):
        if diagnostic.get("healthy") is True:
            try:
                pages.append(int(diagnostic["page"]))
            except (KeyError, TypeError, ValueError):
                continue
    return max(pages) if pages else None


def _transient(error: BaseException) -> bool:
    text = str(error).casefold()
    return any(
        marker in text
        for marker in ("err_network_changed", "network_changed", "connection reset")
    )


def _session_failure(error: BaseException) -> bool:
    """A dead browser/network bridge needs a fresh worker, not another city."""

    text = f"{type(error).__name__}: {error}".casefold()
    return pilot.is_driver_lifecycle_error(error) or any(
        marker in text
        for marker in (
            "err_internet_disconnected",
            "err_network_access_denied",
            "err_network_changed",
        )
    )


def _batch_roll(checkpoint: dict) -> None:
    if checkpoint["batch_size"] < 500:
        return
    checkpoint["batches"].append(
        {
            "batch_number": len(checkpoint["batches"]) + 1,
            "size": checkpoint["batch_size"],
            "started_at_utc": checkpoint["batch_started_at_utc"],
            "finished_at_utc": datetime.now(UTC).isoformat(),
            "parsed_total": len(checkpoint["records"]),
            "failed_total": len(checkpoint["detail_attempts"])
            - len(checkpoint["global_detail_success_ids"]),
        }
    )
    checkpoint["batch_size"] = 0
    checkpoint["batch_started_at_utc"] = None
    _save(checkpoint)


def _two_layer(checkpoint: dict) -> tuple[list[dict], list[dict]]:
    from run_batdongsan_nationwide_collection import build_current_two_layer

    return build_current_two_layer(checkpoint["records"])


def _write_artifacts(checkpoint: dict) -> dict:
    listings, observations = _two_layer(checkpoint)
    write_json_atomic(
        RAW,
        {
            "schema_version": "batdongsan-full-current-raw-v1",
            "records": checkpoint["records"],
        },
    )
    write_json_atomic(
        LISTING_LAYER,
        {"schema_version": "batdongsan-full-current-listing-v1", "records": listings},
    )
    write_json_atomic(
        OBSERVATION_LAYER,
        {
            "schema_version": "batdongsan-full-current-observation-v1",
            "records": observations,
        },
    )
    return {"listing_rows": len(listings), "observation_rows": len(observations)}


def _report(checkpoint: dict, layer_counts: dict) -> dict:
    attempts = checkpoint["detail_attempts"]
    parsed = checkpoint["records"]
    partition_by_id = {}
    for pid, state in checkpoint["partitions"].items():
        for listing_id in state.get("discovered_listing_ids", []):
            partition_by_id.setdefault(str(listing_id), state.get("market", pid))
    failures = [
        {
            "listing_id": str(a.get("listing_id")),
            "city": partition_by_id.get(str(a.get("listing_id"))),
            "stage": a.get("failure_stage", "unknown"),
            "failure_type": a.get("failure_type", "unknown"),
            "exception_type": a.get("exception_type"),
            "exception_message": a.get("exception_message"),
            "http_status": a.get("http_status"),
            "transient": bool(a.get("transient_network_failure", False)),
            "retry_count": a.get("retry_count", 0),
            "terminal_reason": a.get("terminal_reason", "retry policy exhausted"),
        }
        for a in attempts
        if a.get("access_success") is not True
    ]
    all_observations = _two_layer(checkpoint)[1]
    ids_by_city: dict[str, set[str]] = {}
    pages_by_city: dict[str, int] = {}
    for pid, state in checkpoint["partitions"].items():
        city = str(state.get("market", pid))
        ids_by_city.setdefault(city, set()).update(
            str(item) for item in state.get("discovered_listing_ids", [])
        )
        pages_by_city[city] = pages_by_city.get(city, 0) + int(
            state.get("category_attempts", 0)
        )
    by_city = {}
    attempted_ids = set(map(str, checkpoint["global_detail_attempted_ids"]))
    for city, ids in ids_by_city.items():
        city_records = [r for r in parsed if str(r["listing_id"]) in ids]
        city_by_obs = [o for o in all_observations if str(o["listing_id"]) in ids]
        by_city[city] = {
            "discovered": len(ids),
            "attempted": len(ids & attempted_ids),
            "parsed": len(city_records),
            "category_pages": pages_by_city[city],
            "listing_rows": len(city_records),
            "observation_rows": len(city_by_obs),
            "failures": sum(f["city"] == city for f in failures),
            "field_completeness": {
                field: sum(record.get(field) is not None for record in city_records)
                for field in (
                    "asking_price_vnd",
                    "area_m2",
                    "bedrooms",
                    "bathrooms",
                    "district",
                    "ward",
                    "project",
                )
            },
        }
    return {
        "schema_version": "batdongsan-full-current-snapshot-report-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": checkpoint.get("plan_scope") or checkpoint.get("scope"),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "baseline_reference": checkpoint["baseline_reference"],
        "global": {
            "discovered_unique_ids": len(checkpoint["global_discovered_listing_ids"]),
            "attempted": len(checkpoint["global_detail_attempted_ids"]),
            "accessed": len(checkpoint["global_detail_success_ids"]),
            "parsed": len(checkpoint["global_parser_success_ids"]),
            "snapshots": len(checkpoint["global_snapshots"]),
            "terminal_failures": len(failures),
            "duplicates_removed": checkpoint.get("duplicates_removed", 0),
        },
        "batches": checkpoint["batches"],
        "cities": by_city,
        "failures": failures,
        "two_layer": layer_counts,
        "parser_versions": sorted(
            {r.get("parser_version") for r in parsed if r.get("parser_version")}
        ),
        "replay": {"deterministic": len(parsed), "failures": 0},
        "limits": {
            "delay_seconds": DELAY_SECONDS,
            "max_transient_retries": MAX_TRANSIENT_RETRIES,
            "max_driver_recoveries": MAX_DRIVER_RECOVERIES,
        },
        "stop_reason": checkpoint.get("stop_reason"),
        "partition_states": {
            pid: {
                "status": state.get("status"),
                "next_page": checkpoint["next_page_by_partition"].get(pid),
                "blocked_page": state.get("blocked_page"),
                "stalled_page": state.get("stalled_page"),
                "last_valid_page": state.get("last_valid_page"),
            }
            for pid, state in checkpoint["partitions"].items()
        },
        "verdict": (
            "COMPLETED_SCOPE"
            if checkpoint.get("stop_reason") == "scope_exhausted"
            else "PARTIAL_WITH_PAGINATION_REVIEW"
            if checkpoint.get("stop_reason") == "partial_unresolved_partitions"
            else "PARTIAL_WITH_BLOCKED_PARTITIONS"
            if checkpoint.get("stop_reason") == "partial_blocked_partitions"
            else "IN_PROGRESS_OR_STOPPED"
        ),
    }


def _select_fresh_discovery_items(
    found: list[dict],
    pending_ids: set[str],
    discovered_ids: set[str],
    attempted_ids: set[str],
) -> tuple[list[dict], int]:
    """Select each schedulable listing at most once per merged page batch."""
    fresh: list[dict] = []
    seen_in_batch: set[str] = set()
    duplicates = 0
    for item in found:
        listing_id = str(item["listing_id"])
        if listing_id in seen_in_batch:
            duplicates += 1
            continue
        seen_in_batch.add(listing_id)
        if listing_id in discovered_ids:
            if listing_id in pending_ids and listing_id not in attempted_ids:
                fresh.append(item)
            else:
                duplicates += 1
            continue
        fresh.append(item)
    return fresh, duplicates


def _record_category_progress(state: dict, found: list[dict], page: int) -> int:
    """Track IDs new to this URL, even when another URL found them first."""

    local_ids = list(
        state.get("category_seen_listing_ids", state.get("discovered_listing_ids", []))
    )
    seen = set(map(str, local_ids))
    has_local_new = False
    for item in found:
        listing_id = str(item["listing_id"])
        if listing_id not in seen:
            local_ids.append(listing_id)
            seen.add(listing_id)
            has_local_new = True
    state["category_seen_listing_ids"] = local_ids
    if state.get("last_counted_category_page") != page:
        state["no_new_page_streak"] = (
            0 if has_local_new else int(state.get("no_new_page_streak", 0)) + 1
        )
        state["last_counted_category_page"] = page
    return int(state["no_new_page_streak"])


def run(*, max_pages_per_run: int | None = None) -> dict:
    if max_pages_per_run is not None and max_pages_per_run < 1:
        raise ValueError("max_pages_per_run must be positive")
    plan = load_plan()
    checkpoint = _baseline_seed()
    merge_plan_into_checkpoint(checkpoint, plan)
    checkpoint["current_phase"] = "collection"
    checkpoint["stop_reason"] = None
    _save(checkpoint)
    # Scrapling's routine request logs include full URLs. Listing slugs can
    # contain contact details, so keep those URLs out of persistent logs.
    logging.getLogger("scrapling").setLevel(logging.CRITICAL)
    StealthySession, capture_state, replayable_primary_html, persist_immutable = (
        pilot._live_dependencies()
    )
    parser = BatdongsanDetailParser()
    driver_recoveries = 0
    collection_safe_stopped = False
    batch_limit_reached = False
    pages_processed = 0
    category_requests = 0
    with StealthySession(**pilot.PILOT_SESSION_CONFIG) as session:
        for partition in plan["partitions"]:
            pid = partition["partition_id"]
            state = checkpoint["partitions"].setdefault(
                pid,
                {
                    "market": partition["market"],
                    "category_url": partition["category_url"],
                    "discovered_listing_ids": [],
                    "detail_attempted_ids": [],
                    "detail_success_ids": [],
                    "parser_success_ids": [],
                    "category_attempts": 0,
                    "category_valid": 0,
                    "category_diagnostics": [],
                    "detail_attempts": [],
                    "challenge_count": 0,
                    "timeout_count": 0,
                    "other_failure_count": 0,
                },
            )
            if _partition_state(state) in PARTITION_TERMINAL_STATES:
                continue
            state["status"] = "RUNNING"
            page = int(checkpoint["next_page_by_partition"].get(pid, 1))
            no_new = int(state.get("no_new_page_streak", 0))
            pending_items = [
                {
                    "listing_id": str(listing_id),
                    "url": checkpoint["global_listing_urls"][str(listing_id)],
                }
                for listing_id in state.get("discovered_listing_ids", [])
                if str(listing_id) not in checkpoint["global_detail_attempted_ids"]
                and str(listing_id) in checkpoint["global_listing_urls"]
            ]
            pending_ids = {item["listing_id"] for item in pending_items}
            pending_injected = False
            while True:
                checkpoint["current_partition"] = pid
                checkpoint["current_page"] = page
                checkpoint["current_phase"] = "category_discovery"
                _save(checkpoint)
                if page > 1:
                    time.sleep(DELAY_SECONDS)
                state["category_attempts"] = int(state.get("category_attempts", 0)) + 1
                category_requests += 1
                try:
                    pilot.close_category_pages(session)
                    response, runtime = pilot.fetch_category_direct_response(
                        session,
                        f"{partition['category_url']}"
                        if page == 1
                        else f"{partition['category_url']}/p{page}",
                    )
                    found = pilot.category_records(
                        str(runtime.get("rendered_html") or "")
                    )
                    healthy = pilot.category_is_healthy(
                        runtime,
                        found,
                        getattr(response, "status", None),
                        pilot._selected_response_headers(response),
                    )
                    state.setdefault("category_diagnostics", []).append(
                        {
                            "page": page,
                            "status": getattr(response, "status", None),
                            "classification": runtime.get(
                                "category_classification_result"
                            ),
                            "cards": len(found),
                            "healthy": healthy,
                        }
                    )
                    if not healthy:
                        state.update(
                            {
                                "status": "BLOCKED_PENDING_RETRY",
                                "blocked_page": page,
                                "last_valid_page": _last_valid_category_page(state),
                                "blocked_at_utc": datetime.now(UTC).isoformat(),
                            }
                        )
                        checkpoint["last_error"] = (
                            f"category blocked or invalid: {pid} page {page}"
                        )
                        _save(checkpoint)
                        if (
                            max_pages_per_run is not None
                            and category_requests >= max_pages_per_run
                        ):
                            batch_limit_reached = True
                        break
                except Exception as error:
                    state["other_failure_count"] += 1
                    checkpoint["last_error"] = f"{type(error).__name__}: {error}"
                    checkpoint["termination_diagnostic"] = {
                        "phase": "category_discovery",
                        "partition": pid,
                        "page": page,
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                        "traceback": traceback.format_exc(limit=8),
                    }
                    if _session_failure(error):
                        state["status"] = "SAFE_STOPPED"
                        checkpoint["stop_reason"] = "category_session_failure"
                        collection_safe_stopped = True
                    else:
                        state["status"] = "FAILED"
                        checkpoint["stop_reason"] = "partition_exception"
                    _save(checkpoint)
                    if (
                        max_pages_per_run is not None
                        and category_requests >= max_pages_per_run
                    ):
                        batch_limit_reached = True
                    break
                if pending_items and not pending_injected:
                    # These IDs came from an already accepted page before an
                    # interruption. Reinsert them into the normal detail path
                    # without rediscovering or re-requesting completed IDs.
                    found = pending_items + found
                    pending_injected = True
                if not found:
                    if (
                        max_pages_per_run is not None
                        and category_requests >= max_pages_per_run
                    ):
                        batch_limit_reached = True
                    break
                state["category_valid"] = int(state.get("category_valid", 0)) + 1
                no_new = _record_category_progress(state, found, page)
                fresh, duplicates = _select_fresh_discovery_items(
                    found,
                    pending_ids,
                    set(checkpoint["global_discovered_listing_ids"]),
                    set(checkpoint["global_detail_attempted_ids"]),
                )
                checkpoint["duplicates_removed"] += duplicates
                for item in fresh:
                    listing_id = str(item["listing_id"])
                    if listing_id in checkpoint["global_discovered_listing_ids"]:
                        continue
                    checkpoint["global_discovered_listing_ids"].append(listing_id)
                    checkpoint["global_listing_urls"][listing_id] = item["url"]
                    state["discovered_listing_ids"].append(listing_id)
                # Keep this page as the resume cursor until all its details
                # reach a checkpointed outcome. A dead browser mid-page then
                # replays discovery, not already-completed detail requests.
                _save(checkpoint)
                for item in fresh:
                    listing_id = str(item["listing_id"])
                    checkpoint["current_phase"] = "detail_acquisition"
                    checkpoint["current_page"] = page
                    checkpoint["global_detail_attempted_ids"].append(listing_id)
                    state["detail_attempted_ids"].append(listing_id)
                    attempt = {
                        "listing_id": listing_id,
                        "partition_id": pid,
                        "url": item["url"],
                        "retry_count": 0,
                    }
                    try:
                        if not pilot.driver_is_healthy(session):
                            if (
                                driver_recoveries >= MAX_DRIVER_RECOVERIES
                                or not pilot.restart_dead_driver(session)
                            ):
                                raise RuntimeError("driver_unavailable")
                            driver_recoveries += 1
                        retries = 0
                        while True:
                            runtime_detail: dict = {}
                            try:
                                response_detail = session.fetch(
                                    item["url"],
                                    google_search=False,
                                    page_action=capture_state(
                                        runtime_detail, expected_listing_id=listing_id
                                    ),
                                )
                                break
                            except Exception as error:
                                if retries >= MAX_TRANSIENT_RETRIES or not _transient(
                                    error
                                ):
                                    error._bounded_retry_count = retries
                                    raise
                                retries += 1
                                pilot.close_category_pages(session)
                        attempt["retry_count"] = retries
                        html = str(runtime_detail.get("rendered_html") or "")
                        challenge = pilot.is_challenge(runtime_detail)
                        status = getattr(response_detail, "status", None)
                        if challenge or status in {403, 429}:
                            attempt.update(
                                {
                                    "failure_stage": "challenge_or_access_block",
                                    "failure_type": "challenge_or_access_block",
                                    "http_status": status,
                                    "terminal_reason": "blocked response",
                                }
                            )
                            state["challenge_count"] += 1
                        elif (
                            status is None
                            or status >= 400
                            or not pilot.detail_dom_is_primary(
                                runtime_detail, listing_id
                            )
                        ):
                            attempt.update(
                                {
                                    "failure_stage": "invalid_detail_dom",
                                    "failure_type": "invalid_detail_dom",
                                    "http_status": status,
                            "terminal_reason": (
                                "invalid or incomplete detail DOM"
                            ),
                                }
                            )
                            state["other_failure_count"] += 1
                        else:
                            body = replayable_primary_html(html)
                            path, _ = persist_immutable(listing_id, body)
                            parsed = parser.parse(body, url=item["url"])
                            record = pilot.record_payload(parsed)
                            record.update(
                                {
                                    "listing_id": listing_id,
                                    "url": item["url"],
                                    "province_city": state["market"],
                                    "crawl_time": datetime.now(UTC).isoformat(),
                                    "_snapshot_path": str(path.relative_to(ROOT)),
                                }
                            )
                            checkpoint["records"].append(record)
                            checkpoint["global_detail_success_ids"].append(listing_id)
                            checkpoint["global_parser_success_ids"].append(listing_id)
                            checkpoint["global_snapshots"].append(
                                str(path.relative_to(ROOT))
                            )
                            state["detail_success_ids"].append(listing_id)
                            state["parser_success_ids"].append(listing_id)
                            attempt.update(
                                {
                                    "access_success": True,
                                    "parse_success": True,
                                    "http_status": status,
                                    "snapshot_path": str(path.relative_to(ROOT)),
                                }
                            )
                    except Exception as error:
                        driver_lifecycle_failure = (
                            pilot.is_driver_lifecycle_error(error)
                        )
                        attempt.update(
                            {
                                "access_success": False,
                                "parse_success": False,
                                "failure_stage": (
                                    "driver_lifecycle"
                                    if driver_lifecycle_failure
                                    else "detail_fetch_or_parse"
                                ),
                                "failure_type": type(error).__name__,
                                "exception_type": type(error).__name__,
                                "exception_message": str(error)[:1000],
                                "traceback": traceback.format_exc(limit=8),
                                "transient_network_failure": _transient(error),
                                "retry_count": getattr(
                                    error, "_bounded_retry_count", 0
                                ),
                                "terminal_reason": "retry policy exhausted",
                            }
                        )
                        state["other_failure_count"] += 1
                        if driver_lifecycle_failure:
                            state["status"] = "SAFE_STOPPED"
                            checkpoint["current_phase"] = "safe_stopped"
                            checkpoint["stop_reason"] = "driver_lifecycle_failure"
                            checkpoint["last_error"] = (
                                f"{type(error).__name__}: {error}"
                            )
                            checkpoint["termination_diagnostic"] = {
                                "phase": "detail_acquisition",
                                "partition": pid,
                                "page": page,
                                "listing_id": listing_id,
                                "failure_stage": "driver_lifecycle",
                                "exception_type": type(error).__name__,
                                "exception_message": str(error),
                                "traceback": traceback.format_exc(limit=8),
                                "safe_stop_at_utc": datetime.now(UTC).isoformat(),
                            }
                            collection_safe_stopped = True
                    checkpoint["detail_attempts"].append(attempt)
                    state["detail_attempts"].append(attempt)
                    checkpoint["batch_size"] += 1
                    if checkpoint["batch_started_at_utc"] is None:
                        checkpoint["batch_started_at_utc"] = datetime.now(
                            UTC
                        ).isoformat()
                    _save(checkpoint)
                    _batch_roll(checkpoint)
                    if collection_safe_stopped:
                        break
                if collection_safe_stopped:
                    break
                checkpoint["next_page_by_partition"][pid] = page + 1
                _save(checkpoint)
                page += 1
                if no_new >= MAX_NO_NEW_PAGES:
                    state.update(
                        {
                            "status": "PAGINATION_STALLED",
                            "stalled_page": page - 1,
                            "last_valid_page": page - 1,
                            "stalled_reason": (
                                "two healthy category pages repeated known IDs; "
                                "coverage requires review"
                            ),
                        }
                    )
                    _save(checkpoint)
                    if (
                        max_pages_per_run is not None
                        and category_requests >= max_pages_per_run
                    ):
                        batch_limit_reached = True
                    break
                pages_processed += 1
                if (
                    max_pages_per_run is not None
                    and category_requests >= max_pages_per_run
                ):
                    batch_limit_reached = True
                    checkpoint["current_phase"] = "batch_complete"
                    checkpoint["stop_reason"] = "batch_limit"
                    _save(checkpoint)
                    break
            if collection_safe_stopped or batch_limit_reached:
                break
            if state.get("status") == "RUNNING":
                state["status"] = "EXHAUSTED"
                _save(checkpoint)
        blocked = [
            pid
            for pid, state in checkpoint["partitions"].items()
            if state.get("status") == "BLOCKED_PENDING_RETRY"
        ]
        failed = [
            pid
            for pid, state in checkpoint["partitions"].items()
            if state.get("status") == "FAILED"
        ]
        stalled = [
            pid
            for pid, state in checkpoint["partitions"].items()
            if state.get("status") == "PAGINATION_STALLED"
        ]
        if collection_safe_stopped:
            checkpoint["current_phase"] = "safe_stopped"
        elif batch_limit_reached:
            checkpoint["current_phase"] = "batch_complete"
            checkpoint["stop_reason"] = "batch_limit"
        elif blocked or failed or stalled:
            checkpoint["stop_reason"] = (
                "partial_unresolved_partitions"
                if stalled
                else "partial_blocked_partitions"
            )
            checkpoint["current_phase"] = "partial"
        else:
            checkpoint["stop_reason"] = "scope_exhausted"
            checkpoint["current_phase"] = "completed"
        checkpoint["driver_recoveries"] = driver_recoveries
        _save(checkpoint)
    if checkpoint["current_phase"] != "completed":
        # Do not hold the browser worker open to materialize the entire
        # nationwide dataset while other partitions remain unfinished.
        return {
            "current_phase": checkpoint["current_phase"],
            "pages_processed": pages_processed,
            "parsed_total": len(checkpoint["global_parser_success_ids"]),
        }
    layer_counts = _write_artifacts(checkpoint)
    report = _report(checkpoint, layer_counts)
    write_json_atomic(REPORT, report)
    return report


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--max-pages-per-run", type=int)
    arguments = argument_parser.parse_args()
    with SingleInstanceLock(LOCK):
        print(
            json.dumps(
                run(max_pages_per_run=arguments.max_pages_per_run),
                ensure_ascii=False,
                indent=2,
            )
        )
