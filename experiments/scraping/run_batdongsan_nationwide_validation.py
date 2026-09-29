"""Small bounded live validation for the offline nationwide planner."""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_batdongsan_pilot as pilot  # noqa: E402
from batdongsan_nationwide_planner import (  # noqa: E402
    PLAN_PATH,
    build_plan,
    merge_discovery,
    new_checkpoint,
    write_json_atomic,
)

from avm.acquisition.single_instance import SingleInstanceLock  # noqa: E402
from avm.parsing.batdongsan import BatdongsanDetailParser  # noqa: E402

CHECKPOINT_PATH = (
    ROOT / "data/quality/batdongsan_out_of_hanoi_validation_checkpoint.json"
)
REPORT_PATH = ROOT / "data/quality/batdongsan_out_of_hanoi_validation_report.json"
SOURCE_VALIDATION_REPORT_PATH = (
    ROOT / "data/quality/batdongsan_nationwide_validation_report.json"
)
SOURCE_RECORDS_PATH = ROOT / "data/raw/batdongsan_pilot_100.json"
LOCK_PATH = ROOT / "data/metadata/batdongsan_nationwide_validation.lock"
VALIDATION_MARKETS = {"market_hcm", "market_danang"}
VALIDATION_MAX_DETAILS_PER_MARKET = 3
VALIDATION_MAX_DETAILS = 6
VALIDATION_DELAY_SECONDS = 4.0
VALIDATION_TIMEOUT_SECONDS = 120.0
MAX_DRIVER_RECOVERIES = 1


def reusable_detail_candidates(
    checkpoint: dict, partitions: list[dict[str, str]]
) -> dict[str, list[dict]]:
    """Return candidates already persisted by a valid category pass."""

    result: dict[str, list[dict]] = {}
    for partition in partitions:
        state = checkpoint["partitions"].get(partition["partition_id"], {})
        candidates = state.get("detail_candidates")
        if state.get("status") == "valid" and candidates:
            result[partition["partition_id"]] = list(candidates)
    return result


def restore_candidates_from_existing_artifacts(checkpoint: dict) -> dict[str, int]:
    """Restore URL candidates offline from the prior report and raw records."""

    if not SOURCE_VALIDATION_REPORT_PATH.exists() or not SOURCE_RECORDS_PATH.exists():
        return {}
    report = json.loads(SOURCE_VALIDATION_REPORT_PATH.read_text(encoding="utf-8"))
    raw = json.loads(SOURCE_RECORDS_PATH.read_text(encoding="utf-8"))
    records = raw.get("records", raw) if isinstance(raw, (dict, list)) else []
    by_id = {str(record["listing_id"]): record for record in records}
    restored: dict[str, int] = {}
    for partition in report.get("partitions", []):
        partition_id = partition.get("category_diagnostics", [{}])[0].get(
            "partition_id"
        )
        if partition_id not in VALIDATION_MARKETS:
            continue
        state = checkpoint["partitions"][partition_id]
        attempted = {str(value) for value in partition.get("detail_attempted_ids", [])}
        candidates = []
        for rank, listing_id in enumerate(partition.get("discovered_listing_ids", [])):
            listing_id = str(listing_id)
            record = by_id.get(listing_id)
            if listing_id in attempted or not record or not record.get("url"):
                continue
            candidates.append(
                {"listing_id": listing_id, "url": record["url"], "rank": rank}
            )
        if candidates:
            state["status"] = "valid"
            state["category_valid"] = 1
            state["detail_candidates"] = candidates
            state["discovered_listing_ids"] = [
                item["listing_id"] for item in candidates
            ]
            restored[partition_id] = len(candidates)
    return restored


def _load_or_create(plan: dict) -> dict:
    if CHECKPOINT_PATH.exists():
        checkpoint = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        if checkpoint.get("plan_sha256") == new_checkpoint(plan)["plan_sha256"]:
            return checkpoint
    return new_checkpoint(plan)


def _save(checkpoint: dict) -> None:
    write_json_atomic(CHECKPOINT_PATH, checkpoint)


def _response_status(response: object) -> int | None:
    value = getattr(response, "status", None)
    return value if isinstance(value, int) else None


def is_transient_network_failure(error: BaseException) -> bool:
    message = str(error).casefold()
    return any(
        marker in message
        for marker in ("err_network_changed", "network_changed", "connection reset")
    )


def fetch_detail_with_bounded_retry(
    session: object,
    url: str,
    capture_state: object,
    listing_id: str,
) -> tuple[object, dict, int]:
    """Retry one transient navigation once with a fresh tab in same context."""

    retry_count = 0
    while True:
        runtime: dict = {}
        try:
            response = session.fetch(
                url,
                google_search=False,
                page_action=capture_state(runtime, expected_listing_id=listing_id),
            )
            return response, runtime, retry_count
        except Exception as error:
            if retry_count >= 1 or not is_transient_network_failure(error):
                try:
                    error._bounded_retry_count = retry_count
                except Exception:
                    pass
                raise
            retry_count += 1
            # The session/context remains alive; completed page handles are
            # discarded so the next session.fetch allocates a fresh tab.
            pilot.close_category_pages(session)


def _category_diagnostic(
    partition: dict[str, str], response: object, runtime: dict, found: list[dict]
) -> dict:
    state = runtime.get("category_classification") or {}
    return {
        "partition_id": partition["partition_id"],
        "market": partition["market"],
        "category_url": partition["category_url"],
        "http_status": _response_status(response),
        "category_valid": runtime.get("category_classification_result")
        in {
            "VALID",
            "VALID_WITH_CHALLENGE_METADATA",
            "VALID_WITH_HTTP_WARNING",
        },
        "classifier_result": runtime.get("category_classification_result"),
        "card_count": state.get("card_count", 0),
        "listing_urls": len(found),
        "visible_challenge": bool(state.get("visible_blocking_challenge")),
        "visible_access_denied": bool(state.get("visible_access_denied")),
        "challenge_metadata_present": bool(state.get("challenge_metadata_present")),
    }


def _finish_report(checkpoint: dict, plan: dict, started_at: str) -> dict:
    partitions = list(checkpoint["partitions"].values())
    detail_request_count = sum(
        sum(
            1 + int(attempt.get("retry_count", 0))
            for attempt in p.get("detail_attempts", [])
        )
        for p in partitions
    )
    retry_count = sum(
        sum(
            int(attempt.get("retry_count", 0))
            for attempt in p.get("detail_attempts", [])
        )
        for p in partitions
    )
    report = {
        "schema_version": "batdongsan-nationwide-validation-report-v1",
        "mode": "bounded_live_detail_only_validation",
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "planner": {
            "plan_path": str(PLAN_PATH.relative_to(ROOT)),
            "checkpoint_path": str(CHECKPOINT_PATH.relative_to(ROOT)),
            "partition_strategy": plan["partition_strategy"],
            "distribution_policy": plan["distribution_policy"],
            "planned_partitions": len(plan["partitions"]),
            "validated_partitions": len(partitions),
            "registry_partitions": plan.get(
                "registry_partition_count", len(plan["partitions"])
            ),
        },
        "validation_limits": {
            "category_pages_per_partition": 1,
            "max_detail_attempts": VALIDATION_MAX_DETAILS,
            "max_detail_attempts_per_market": VALIDATION_MAX_DETAILS_PER_MARKET,
            "max_new_detail_requests_excluding_retries": VALIDATION_MAX_DETAILS,
            "delay_seconds": VALIDATION_DELAY_SECONDS,
            "category_retries": 0,
            "stop_on": ["challenge", "403", "429", "timeout", "structure_abnormality"],
        },
        "partitions": partitions,
        "global": {
            "discovered_unique_listing_ids": len(
                checkpoint["global_discovered_listing_ids"]
            ),
            "category_requests": sum(p["category_attempts"] for p in partitions),
            "detail_attempts": len(checkpoint["global_detail_attempted_ids"]),
            "detail_request_count": detail_request_count,
            "transient_retries": retry_count,
            "detail_access_successes": len(checkpoint["global_detail_success_ids"]),
            "parser_successes": len(checkpoint["global_parser_success_ids"]),
            "snapshot_count": len(checkpoint["global_snapshots"]),
            "challenge_count": sum(p.get("challenge_count", 0) for p in partitions),
            "timeout_count": sum(p.get("timeout_count", 0) for p in partitions),
            "other_failure_count": sum(
                p.get("other_failure_count", 0) for p in partitions
            ),
            "driver_recoveries": checkpoint.get("driver_recoveries", 0),
        },
        "stop_reason": checkpoint.get("stop_reason"),
        "pii_policy": "IDs, URLs, status metadata, posting_date/crawl_time only; "
        "no contact fields persisted",
        "verdict": "NATIONWIDE CRAWLER NOT READY",
    }
    return report


def run() -> dict:
    full_plan = build_plan()
    selected_partitions = [
        partition
        for partition in full_plan["partitions"]
        if partition["partition_id"] in VALIDATION_MARKETS
    ]
    checkpoint_plan = {
        **full_plan,
        "partitions": selected_partitions,
    }
    checkpoint = _load_or_create(checkpoint_plan)
    restored = restore_candidates_from_existing_artifacts(checkpoint)
    for partition_id in restored:
        state = checkpoint["partitions"][partition_id]
        for item in state["detail_candidates"]:
            listing_id = item["listing_id"]
            if listing_id not in checkpoint["global_discovered_listing_ids"]:
                checkpoint["global_discovered_listing_ids"].append(listing_id)
            checkpoint["global_listing_urls"][listing_id] = item["url"]
    plan = {
        **checkpoint_plan,
        "registry_partition_count": len(full_plan["partitions"]),
    }
    started_at = datetime.now(UTC).isoformat()
    checkpoint["current_phase"] = "detail_only_validation"
    checkpoint["validation_started_at_utc"] = started_at
    checkpoint["validation_limits"] = {
        "category_pages_per_partition": 1,
        "max_detail_attempts": VALIDATION_MAX_DETAILS,
        "max_detail_attempts_per_market": VALIDATION_MAX_DETAILS_PER_MARKET,
        "delay_seconds": VALIDATION_DELAY_SECONDS,
        "mode": "reuse_existing_category_candidates",
    }
    _save(checkpoint)
    StealthySession, capture_state, replayable_primary_html, persist_immutable = (
        pilot._live_dependencies()
    )
    parser = BatdongsanDetailParser()
    candidate_by_partition: dict[str, list[dict]] = {}
    checkpoint["stop_reason"] = None
    _save(checkpoint)
    driver_recoveries = 0
    with StealthySession(**pilot.PILOT_SESSION_CONFIG) as session:
        category_runtime_by_partition: dict[str, dict] = {}
        category_response_by_partition: dict[str, object] = {}
        for index, partition in enumerate(selected_partitions):
            if index:
                time.sleep(VALIDATION_DELAY_SECONDS)
            partition_id = partition["partition_id"]
            state = checkpoint["partitions"][partition_id]
            state["status"] = "in_progress"
            state["category_attempts"] += 1
            _save(checkpoint)
            category_started = time.monotonic()
            try:
                pilot.close_category_pages(session)
                response, runtime = pilot.fetch_category_direct_response(
                    session, partition["category_url"]
                )
                found = pilot.category_records(
                    str(runtime.get("rendered_html") or "")
                )
                headers = pilot._selected_response_headers(response)
                healthy = pilot.category_is_healthy(
                    runtime, found, _response_status(response), headers
                )
                diagnostic = _category_diagnostic(partition, response, runtime, found)
                diagnostic["elapsed_seconds"] = round(
                    time.monotonic() - category_started, 3
                )
                if not healthy:
                    state["status"] = "failed"
                    state["category_diagnostics"].append(diagnostic)
                    checkpoint["stop_reason"] = "category_structure_or_access_failure"
                    _save(checkpoint)
                    break
                state["status"] = "valid"
                state["category_valid"] = 1
                state["category_diagnostics"].append(diagnostic)
                fresh = merge_discovery(checkpoint, partition_id, found)
                state["detail_candidates"] = fresh
                candidate_by_partition[partition_id] = fresh
                category_runtime_by_partition[partition_id] = runtime
                category_response_by_partition[partition_id] = response
                _save(checkpoint)
            except Exception as error:
                state["status"] = "failed"
                state["category_diagnostics"].append(
                    {
                        "partition_id": partition_id,
                        "market": partition["market"],
                        "category_url": partition["category_url"],
                        "category_valid": False,
                        "failure_type": type(error).__name__,
                    }
                )
                checkpoint["stop_reason"] = "category_exception"
                _save(checkpoint)
                break
        if candidate_by_partition:
            warm_partition = selected_partitions[0]
            warm_runtime = category_runtime_by_partition[warm_partition["partition_id"]]
            warm_response = category_response_by_partition[
                warm_partition["partition_id"]
            ]
            warm_found = pilot.category_records(
                str(warm_runtime.get("rendered_html") or "")
            )
            warm_headers = pilot._selected_response_headers(warm_response)
            warm_healthy = pilot.category_is_healthy(
                warm_runtime, warm_found, _response_status(warm_response), warm_headers
            )
            warm_ready = pilot.warmup_category_is_ready(warm_runtime, warm_healthy)
            checkpoint["warmup_diagnostic"] = {
                "status": "ready" if warm_ready else "failed",
                "market": warm_partition["market"],
                "http_status": _response_status(warm_response),
                "listing_urls_found": len(warm_found),
                "challenge_detected": bool(
                    (warm_runtime.get("category_classification") or {}).get(
                        "visible_blocking_challenge"
                    )
                    or (warm_runtime.get("category_classification") or {}).get(
                        "visible_access_denied"
                    )
                ),
            }
            _save(checkpoint)
            if not warm_ready:
                checkpoint["stop_reason"] = "detail_warmup_failed"
            else:
                total_index = 0
                for partition_id, items in candidate_by_partition.items():
                    state = checkpoint["partitions"][partition_id]
                    market_attempts = 0
                    for item in items:
                        if (
                            len(checkpoint["global_detail_attempted_ids"])
                            >= VALIDATION_MAX_DETAILS
                            or market_attempts >= VALIDATION_MAX_DETAILS_PER_MARKET
                        ):
                            break
                        if total_index:
                            time.sleep(VALIDATION_DELAY_SECONDS)
                        if not pilot.driver_is_healthy(session):
                            if (
                                driver_recoveries >= MAX_DRIVER_RECOVERIES
                                or not pilot.restart_dead_driver(session)
                            ):
                                checkpoint["stop_reason"] = "driver_unavailable"
                                break
                            driver_recoveries += 1
                            checkpoint["driver_recoveries"] = driver_recoveries
                        listing_id = item["listing_id"]
                        if listing_id in checkpoint["global_detail_attempted_ids"]:
                            continue
                        state["detail_attempted_ids"].append(listing_id)
                        checkpoint["global_detail_attempted_ids"].append(listing_id)
                        _save(checkpoint)
                        detail_started = time.monotonic()
                        attempt = {
                            "listing_id": listing_id,
                            "partition_id": partition_id,
                            "url": item["url"],
                        }
                        market_attempts += 1
                        total_index += 1
                        try:
                            response, runtime, retry_count = (
                                fetch_detail_with_bounded_retry(
                                    session, item["url"], capture_state, listing_id
                                )
                            )
                            html = str(runtime.get("rendered_html") or "")
                            challenged = pilot.is_challenge(runtime)
                            elapsed = time.monotonic() - detail_started
                            timeout = elapsed > VALIDATION_TIMEOUT_SECONDS
                            attempt.update(
                                {
                                    "http_status": _response_status(response),
                                    "challenge": challenged,
                                    "timeout": timeout,
                                    "elapsed_seconds": round(elapsed, 3),
                                    "retry_count": retry_count,
                                }
                            )
                            if _response_status(response) in {403, 429} or challenged:
                                attempt["failure_type"] = "challenge_or_access_block"
                                state["challenge_count"] += int(challenged)
                                state["other_failure_count"] += int(not challenged)
                                checkpoint["stop_reason"] = (
                                    "detail_challenge_or_access_block"
                                )
                            elif timeout:
                                attempt["failure_type"] = "timeout"
                                state["timeout_count"] += 1
                                checkpoint["stop_reason"] = "detail_timeout"
                            elif (
                                _response_status(response) is None
                                or _response_status(response) >= 400
                                or not pilot.detail_dom_is_primary(runtime, listing_id)
                            ):
                                attempt["failure_type"] = "unexpected_detail_structure"
                                state["other_failure_count"] += 1
                                checkpoint["stop_reason"] = (
                                    "detail_structure_abnormality"
                                )
                            else:
                                body = replayable_primary_html(html)
                                path, _ = persist_immutable(listing_id, body)
                                parser.parse(body, url=item["url"])
                                attempt.update(
                                    {
                                        "access_success": True,
                                        "parse_success": True,
                                        "snapshot_path": str(path.relative_to(ROOT)),
                                    }
                                )
                                state["detail_success_ids"].append(listing_id)
                                state["parser_success_ids"].append(listing_id)
                                checkpoint["global_detail_success_ids"].append(
                                    listing_id
                                )
                                checkpoint["global_parser_success_ids"].append(
                                    listing_id
                                )
                                checkpoint["global_snapshots"].append(
                                    str(path.relative_to(ROOT))
                                )
                        except Exception as error:
                            bounded_retry_count = int(
                                getattr(error, "_bounded_retry_count", 0)
                            )
                            transient_failure = is_transient_network_failure(error)
                            attempt.update(
                                {
                                    "failure_type": type(error).__name__,
                                    "access_success": False,
                                    "parse_success": False,
                                    "retry_count": bounded_retry_count,
                                    "transient_network_failure": transient_failure,
                                }
                            )
                            state["other_failure_count"] += 1
                            checkpoint["stop_reason"] = "detail_exception"
                        state.setdefault("detail_attempts", []).append(attempt)
                        _save(checkpoint)
                        if checkpoint.get("stop_reason") is not None:
                            break
                    if checkpoint.get("stop_reason") is not None:
                        break
    checkpoint["driver_recoveries"] = driver_recoveries
    checkpoint["current_phase"] = "completed"
    if checkpoint.get("stop_reason") is None:
        checkpoint["stop_reason"] = "validation_complete"
    _save(checkpoint)
    report = _finish_report(checkpoint, plan, started_at)
    write_json_atomic(REPORT_PATH, report)
    return report


if __name__ == "__main__":
    with SingleInstanceLock(LOCK_PATH):
        print(json.dumps(run(), ensure_ascii=False, indent=2))
