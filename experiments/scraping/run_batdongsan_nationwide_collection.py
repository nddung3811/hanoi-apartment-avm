"""Bounded nationwide current-snapshot collection using the validated pipeline."""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_batdongsan_pilot as pilot  # noqa: E402
from batdongsan_nationwide_planner import (  # noqa: E402
    PLAN_PATH,
    build_plan,
    new_checkpoint,
    write_json_atomic,
)

from avm.acquisition.single_instance import SingleInstanceLock  # noqa: E402
from avm.parsing.batdongsan import BatdongsanDetailParser  # noqa: E402

CHECKPOINT_PATH = (
    ROOT / "data/quality/batdongsan_nationwide_collection_500_checkpoint.json"
)
RAW_PATH = ROOT / "data/raw/batdongsan_nationwide_500.json"
PROCESSED_PATH = ROOT / "data/processed/batdongsan_nationwide_500_listing_layer.json"
OBSERVATIONS_PATH = ROOT / "data/processed/batdongsan_nationwide_500_observations.json"
REPORT_PATH = ROOT / "data/quality/batdongsan_nationwide_collection_500_report.json"
LOCK_PATH = ROOT / "data/metadata/batdongsan_nationwide_collection_500.lock"
MAX_IDS = 500
DELAY_SECONDS = 4.0
MAX_DRIVER_RECOVERIES = 2
MAX_TRANSIENT_RETRIES = 1


def _page_url(category_url: str, page: int) -> str:
    return category_url if page == 1 else f"{category_url}/p{page}"


def _load_or_create(plan: dict) -> dict:
    if CHECKPOINT_PATH.exists():
        value = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        required = {"next_page_by_partition", "detail_attempts", "records"}
        if value.get("plan_sha256") == new_checkpoint(plan)[
            "plan_sha256"
        ] and required.issubset(value):
            return value
    value = new_checkpoint(plan)
    value.update(
        {
            "collection_target": MAX_IDS,
            "current_phase": "initialized",
            "next_page_by_partition": {
                p["partition_id"]: 1 for p in plan["partitions"]
            },
            "category_pages": [],
            "detail_attempts": [],
            "records": [],
            "warnings": [],
            "driver_recoveries": 0,
        }
    )
    return value


def _pending_checkpoint_items(checkpoint: dict, partition: dict) -> list[dict]:
    """Rebuild detail work from persisted IDs/URLs after a partial run.

    Category pages are intentionally not refetched when the checkpoint already
    reached the collection target.  The partition-local ID lists and global URL
    map are the durable source of truth for the remaining detail work.
    """

    attempted = set(checkpoint.get("global_detail_attempted_ids", []))
    urls = checkpoint.get("global_listing_urls", {})
    return [
        {"listing_id": str(listing_id), "url": urls[str(listing_id)]}
        for listing_id in partition.get("discovered_listing_ids", [])
        if str(listing_id) not in attempted and str(listing_id) in urls
    ]


def _save(value: dict) -> None:
    _integrity_check(value)
    write_json_atomic(CHECKPOINT_PATH, value)


def _integrity_check(checkpoint: dict) -> None:
    discovered = checkpoint.get("global_discovered_listing_ids", [])
    attempted = checkpoint.get("global_detail_attempted_ids", [])
    successes = checkpoint.get("global_detail_success_ids", [])
    parser_successes = checkpoint.get("global_parser_success_ids", [])
    record_ids = [str(record["listing_id"]) for record in checkpoint.get("records", [])]
    snapshots = checkpoint.get("global_snapshots", [])
    if len(discovered) > MAX_IDS:
        raise RuntimeError(
            "checkpoint integrity: discovered IDs exceed collection target"
        )
    if len(discovered) != len(set(discovered)):
        raise RuntimeError("checkpoint integrity: duplicate global discovered ID")
    if len(attempted) != len(set(attempted)):
        raise RuntimeError("checkpoint integrity: duplicate global attempted ID")
    if not set(successes).issubset(attempted):
        raise RuntimeError("checkpoint integrity: success outside attempted IDs")
    if not set(parser_successes).issubset(attempted):
        raise RuntimeError("checkpoint integrity: parser success outside attempted IDs")
    if len(record_ids) != len(set(record_ids)):
        raise RuntimeError("checkpoint integrity: duplicate record ID")
    if not set(record_ids).issubset(parser_successes):
        raise RuntimeError("checkpoint integrity: record outside parser successes")
    if len(snapshots) != len(set(snapshots)):
        raise RuntimeError("checkpoint integrity: duplicate snapshot path")


def _finalize_artifacts(checkpoint: dict, started_at: str = "") -> None:
    """Finalize partial artifacts without issuing network requests."""

    listings, observations = build_current_two_layer(checkpoint["records"])
    write_json_atomic(
        RAW_PATH,
        {
            "schema_version": "batdongsan-nationwide-raw-v1",
            "records": checkpoint["records"],
        },
    )
    write_json_atomic(
        PROCESSED_PATH,
        {
            "schema_version": "batdongsan-nationwide-listing-layer-v1",
            "records": listings,
        },
    )
    write_json_atomic(
        OBSERVATIONS_PATH,
        {
            "schema_version": "batdongsan-nationwide-observations-v1",
            "records": observations,
        },
    )
    write_json_atomic(
        REPORT_PATH,
        _report(checkpoint, started_at, build_plan()),
    )


def _status(response: object) -> int | None:
    value = getattr(response, "status", None)
    return value if isinstance(value, int) else None


def _transient(error: BaseException) -> bool:
    text = str(error).casefold()
    return any(
        x in text
        for x in ("err_network_changed", "network_changed", "connection reset")
    )


def _detail_fetch(session: object, url: str, capture_state: object, listing_id: str):
    retries = 0
    while True:
        runtime: dict = {}
        try:
            response = session.fetch(
                url,
                google_search=False,
                page_action=capture_state(runtime, expected_listing_id=listing_id),
            )
            return response, runtime, retries
        except Exception as error:
            if retries >= MAX_TRANSIENT_RETRIES or not _transient(error):
                error._bounded_retry_count = retries
                raise
            retries += 1
            pilot.close_category_pages(session)


def build_current_two_layer(records: list[dict]) -> tuple[list[dict], list[dict]]:
    from normalize_batdongsan_units import normalize_record

    listings = []
    observations = []
    for record in records:
        listing_id = str(record["listing_id"])
        normalized = normalize_record(record, ROOT / "data/raw/detail_html")
        classification = normalized["normalized_classification"]
        semantics = (
            "single_unit"
            if classification == "single_unit_clean"
            else "multi_unit"
            if classification.startswith("multi_unit")
            else "uncertain"
        )
        units = normalized["extracted_units"]
        status = (
            "not_needed"
            if semantics == "single_unit"
            else "extracted"
            if units
            else "unextractable"
        )
        eligibility = (
            "clean"
            if semantics == "single_unit" or units
            else "proxy"
            if semantics == "multi_unit"
            else "quarantine"
        )
        source = (
            "confirmed_unit"
            if semantics == "single_unit"
            else "extracted_unit"
            if units
            else "listing_form_proxy"
            if semantics == "multi_unit"
            else "uncertain_form_proxy"
        )
        listings.append(
            {
                "listing_id": listing_id,
                "url": record.get("url"),
                "listing_semantics": semantics,
                "unit_extraction_status": status,
                "observation_source": source,
                "avm_eligibility": eligibility,
                "normalized_classification": classification,
                "extracted_units": units,
                "warnings": list(record.get("parser_warnings", [])),
            }
        )
        if units:
            for index, unit in enumerate(units, start=1):
                observations.append(
                    {
                        "observation_id": f"{listing_id}:extracted_unit:{index}",
                        "listing_id": listing_id,
                        "observation_type": "extracted_unit",
                        "observation_source": "primary_snapshot_explicit_tuple",
                        "eligibility": "clean",
                        "price_vnd": unit["price_vnd"],
                        "area_m2": unit["area_m2"],
                        "unit_tuple": unit,
                    }
                )
        else:
            observations.append(
                {
                    "observation_id": f"{listing_id}:{source}",
                    "listing_id": listing_id,
                    "observation_type": source,
                    "observation_source": "listing_primary_fields",
                    "eligibility": eligibility,
                    "price_vnd": record.get("asking_price_vnd"),
                    "area_m2": record.get("area_m2"),
                    "unit_tuple": None,
                }
            )
    return listings, observations


def _report(checkpoint: dict, started_at: str, plan: dict) -> dict:
    attempts = checkpoint["detail_attempts"]
    parsed = checkpoint["records"]
    listings, observations = build_current_two_layer(parsed)
    access = sum(a.get("access_success") is True for a in attempts)
    replay = 0
    replay_failures = []
    parser = BatdongsanDetailParser()
    for record in parsed:
        try:
            path = ROOT / record["_snapshot_path"]
            actual = parser.parse(path.read_bytes(), url=record["url"])
            replay += int(actual.listing_id == record["listing_id"])
        except Exception as error:
            replay_failures.append(
                {"listing_id": record["listing_id"], "error": type(error).__name__}
            )
    by_market = {}
    for partition_id, partition in checkpoint["partitions"].items():
        by_market[partition["market"]] = {
            "category_pages": partition["category_attempts"],
            "discovered_unique_ids": len(partition["discovered_listing_ids"]),
            "detail_attempted": len(partition["detail_attempted_ids"]),
            "accessed": sum(
                a.get("access_success") is True
                for a in attempts
                if a.get("partition_id") == partition_id
            ),
            "parsed": len(partition["parser_success_ids"]),
            "challenge": partition["challenge_count"],
            "timeout": partition["timeout_count"],
            "other_failure": partition["other_failure_count"],
        }
    field_names = (
        "title",
        "asking_price_vnd",
        "area_m2",
        "bedrooms",
        "bathrooms",
        "project",
        "district",
        "ward",
    )
    field_completeness = {
        field: {
            "present": sum(record.get(field) is not None for record in parsed),
            "total": len(parsed),
        }
        for field in field_names
    }
    price_target_by_eligibility = {}
    record_by_id = {record["listing_id"]: record for record in parsed}
    for eligibility in ("clean", "proxy", "quarantine"):
        rows = [
            (record_by_id[observation["listing_id"]], observation)
            for observation in observations
            if observation["eligibility"] == eligibility
        ]
        price_target_by_eligibility[eligibility] = {
            "usable": sum(
                isinstance(record.get("asking_price_vnd"), (int, float))
                and record.get("asking_price_vnd", 0) > 0
                for record, _ in rows
            ),
            "questionable": 0,
            "unusable": 0,
            "missing": sum(
                record.get("asking_price_vnd") is None for record, _ in rows
            ),
            "evidence_basis": "numeric asking_price_vnd only; no tuple/range inference",
        }
    report = {
        "schema_version": "batdongsan-nationwide-collection-report-v1",
        "mode": "bounded_current_snapshot_collection",
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "planner": {
            "plan_path": str(PLAN_PATH.relative_to(ROOT)),
            "partitions": len(plan["partitions"]),
        },
        "limits": {
            "max_unique_listing_ids": MAX_IDS,
            "delay_seconds": DELAY_SECONDS,
            "max_transient_retries": 1,
            "max_driver_recoveries": MAX_DRIVER_RECOVERIES,
        },
        "global": {
            "discovered_unique_ids": len(checkpoint["global_discovered_listing_ids"]),
            "detail_attempted": len(attempts),
            "accessed": access,
            "parsed": len(parsed),
            "snapshots": len(checkpoint["global_snapshots"]),
            "challenges": sum(
                p["challenge_count"] for p in checkpoint["partitions"].values()
            ),
            "timeouts": sum(
                p["timeout_count"] for p in checkpoint["partitions"].values()
            ),
            "other_failures": sum(
                p["other_failure_count"] for p in checkpoint["partitions"].values()
            ),
            "transient_retries": sum(a.get("retry_count", 0) for a in attempts),
            "driver_recoveries": checkpoint["driver_recoveries"],
            "duplicates_removed": checkpoint.get("duplicates_removed", 0),
        },
        "geography": by_market,
        "parser": {
            "replay_success": replay,
            "replay_failures": replay_failures,
            "warnings": len(checkpoint["warnings"]),
        },
        "field_completeness": field_completeness,
        "price_target_by_eligibility": price_target_by_eligibility,
        "two_layer": {
            "listing_rows": len(listings),
            "observation_rows": len(observations),
            "eligibility_counts": {
                k: sum(x["avm_eligibility"] == k for x in listings)
                for k in ("clean", "proxy", "quarantine")
            },
            "unit_tuples_emitted": sum(
                observation["observation_type"] == "extracted_unit"
                for observation in observations
            ),
        },
        "artifacts": {
            "checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT)),
            "raw": str(RAW_PATH.relative_to(ROOT)),
            "listing_layer": str(PROCESSED_PATH.relative_to(ROOT)),
            "observations": str(OBSERVATIONS_PATH.relative_to(ROOT)),
            "report": str(REPORT_PATH.relative_to(ROOT)),
        },
        "stop_reason": checkpoint.get("stop_reason"),
        "risks": [
            "Natural distribution is bounded by discovered URL partitions.",
            "Two-layer proxy rows are not clean AVM observations.",
        ],
        "verdict": "READY FOR LARGER COLLECTION"
        if checkpoint.get("stop_reason") == "target_unique_ids_reached"
        and replay == len(parsed)
        and parsed
        else "NATIONWIDE COLLECTION NOT READY",
    }
    return report


def run() -> dict:
    plan = build_plan()
    checkpoint = _load_or_create(plan)
    pending_ids = set(checkpoint.get("global_discovered_listing_ids", [])) - set(
        checkpoint.get("global_detail_attempted_ids", [])
    )
    resume_mode = (
        bool(pending_ids)
        or checkpoint.get("current_phase") == "interrupted"
        or (
            checkpoint.get("stop_reason")
            not in {None, "target_unique_ids_reached", "partitions_exhausted"}
            and len(checkpoint["global_discovered_listing_ids"]) < MAX_IDS
        )
    )
    if resume_mode:
        checkpoint["resumed_from_stop_reason"] = checkpoint.get("stop_reason")
        checkpoint["stop_reason"] = None
    started_at = datetime.now(UTC).isoformat()
    checkpoint["current_phase"] = "collection"
    checkpoint["collection_started_at_utc"] = started_at
    _save(checkpoint)
    StealthySession, capture_state, replayable_primary_html, persist_immutable = (
        pilot._live_dependencies()
    )
    parser = BatdongsanDetailParser()
    driver_recoveries = int(checkpoint.get("driver_recoveries", 0))
    with StealthySession(**pilot.PILOT_SESSION_CONFIG) as session:
        for partition in plan["partitions"]:
            pid = partition["partition_id"]
            state = checkpoint["partitions"][pid]
            page = int(checkpoint["next_page_by_partition"].get(pid, 1))
            if resume_mode and not state.get("detail_candidates"):
                state["detail_candidates"] = _pending_checkpoint_items(
                    checkpoint, state
                )
            cached_resume = resume_mode and bool(state.get("detail_candidates"))
            if resume_mode and pid == "market_hanoi" and not cached_resume:
                continue
            # A completed discovery target can still have pending detail URLs
            # after an interrupted run.  Resume those URLs without opening a
            # new category page.
            while cached_resume or len(
                checkpoint["global_discovered_listing_ids"]
            ) < MAX_IDS:
                if cached_resume and page == int(
                    checkpoint["next_page_by_partition"].get(pid, page)
                ):
                    found = list(state.get("detail_candidates", []))
                    healthy = True
                    category_url = "checkpoint://persisted-detail-candidates"
                else:
                    category_url = _page_url(partition["category_url"], page)
                    if page > 1:
                        time.sleep(DELAY_SECONDS)
                    state["category_attempts"] += 1
                    try:
                        pilot.close_category_pages(session)
                        response, runtime = pilot.fetch_category_direct_response(
                            session, category_url
                        )
                        found = pilot.category_records(
                            str(runtime.get("rendered_html") or "")
                        )
                        headers = pilot._selected_response_headers(response)
                        healthy = pilot.category_is_healthy(
                            runtime, found, _status(response), headers
                        )
                        state["category_diagnostics"].append(
                            {
                                "url": category_url,
                                "http_status": _status(response),
                                "classifier_result": runtime.get(
                                    "category_classification_result"
                                ),
                                "card_count": len(found),
                                "healthy": healthy,
                            }
                        )
                    except Exception as error:
                        state["other_failure_count"] += 1
                        checkpoint["stop_reason"] = "category_exception"
                        checkpoint["last_error"] = f"{type(error).__name__}: {error}"
                        _save(checkpoint)
                        break
                if not healthy:
                    state["status"] = "blocked"
                    checkpoint["stop_reason"] = "category_blocked_or_invalid"
                    _save(checkpoint)
                    break
                if not found:
                    checkpoint["stop_reason"] = "category_exhausted"
                    _save(checkpoint)
                    break
                state["status"] = "valid"
                state["category_valid"] = int(state.get("category_valid", 0)) + 1
                if not cached_resume:
                    for item in found:
                        if len(checkpoint["global_discovered_listing_ids"]) >= MAX_IDS:
                            break
                        listing_id = str(item["listing_id"])
                        if listing_id not in state["discovered_listing_ids"]:
                            state["discovered_listing_ids"].append(listing_id)
                        if listing_id in checkpoint["global_discovered_listing_ids"]:
                            checkpoint["duplicates_removed"] = (
                                checkpoint.get("duplicates_removed", 0) + 1
                            )
                            continue
                        checkpoint["global_discovered_listing_ids"].append(listing_id)
                        checkpoint["global_listing_urls"][listing_id] = item["url"]
                        state.setdefault("detail_candidates", []).append(item)
                    checkpoint["next_page_by_partition"][pid] = page + 1
                _save(checkpoint)
                for item in list(state.get("detail_candidates", [])):
                    if len(checkpoint["global_discovered_listing_ids"]) < 1:
                        continue
                    listing_id = str(item["listing_id"])
                    if listing_id in checkpoint["global_detail_attempted_ids"]:
                        continue
                    if not pilot.driver_is_healthy(session):
                        if (
                            driver_recoveries >= MAX_DRIVER_RECOVERIES
                            or not pilot.restart_dead_driver(session)
                        ):
                            checkpoint["stop_reason"] = "driver_unavailable"
                            break
                        driver_recoveries += 1
                    checkpoint["global_detail_attempted_ids"].append(listing_id)
                    state["detail_attempted_ids"].append(listing_id)
                    attempt = {
                        "listing_id": listing_id,
                        "partition_id": pid,
                        "url": item["url"],
                        "retry_count": 0,
                    }
                    try:
                        response, runtime, retries = _detail_fetch(
                            session, item["url"], capture_state, listing_id
                        )
                        attempt["retry_count"] = retries
                        html = str(runtime.get("rendered_html") or "")
                        challenge = pilot.is_challenge(runtime)
                        attempt.update(
                            {
                                "http_status": _status(response),
                                "challenge": challenge,
                                "timeout": False,
                                "genuine_dom": False,
                            }
                        )
                        if _status(response) in {403, 429} or challenge:
                            state["challenge_count"] += 1
                            attempt["failure_type"] = "challenge_or_access_block"
                        elif (
                            _status(response) is None
                            or _status(response) >= 400
                            or not pilot.detail_dom_is_primary(runtime, listing_id)
                        ):
                            state["other_failure_count"] += 1
                            attempt["failure_type"] = "invalid_detail_dom"
                        else:
                            body = replayable_primary_html(html)
                            path, _ = persist_immutable(listing_id, body)
                            parsed = parser.parse(body, url=item["url"])
                            record = pilot.record_payload(parsed)
                            record["listing_id"] = listing_id
                            record["url"] = item["url"]
                            record["_snapshot_path"] = str(path.relative_to(ROOT))
                            checkpoint["records"].append(record)
                            state["detail_success_ids"].append(listing_id)
                            state["parser_success_ids"].append(listing_id)
                            checkpoint["global_detail_success_ids"].append(listing_id)
                            checkpoint["global_parser_success_ids"].append(listing_id)
                            checkpoint["global_snapshots"].append(
                                str(path.relative_to(ROOT))
                            )
                            attempt.update(
                                {
                                    "access_success": True,
                                    "parse_success": True,
                                    "genuine_dom": True,
                                    "snapshot_path": str(path.relative_to(ROOT)),
                                    "parser_warnings": list(
                                        record.get("parser_warnings", [])
                                    ),
                                }
                            )
                    except Exception as error:
                        state["other_failure_count"] += 1
                        attempt.update(
                            {
                                "access_success": False,
                                "parse_success": False,
                                "failure_type": type(error).__name__,
                                "failure_stage": "detail_fetch_or_parse",
                                "exception_type": type(error).__name__,
                                "exception_message": str(error)[:1000],
                                "traceback": traceback.format_exc(limit=8),
                                "transient_network_failure": _transient(error),
                                "retry_count": getattr(
                                    error, "_bounded_retry_count", 0
                                ),
                            }
                        )
                    checkpoint["detail_attempts"].append(attempt)
                    checkpoint["warnings"].extend(
                        w
                        for w in attempt.get("parser_warnings", [])
                        if w not in checkpoint["warnings"]
                    )
                    _save(checkpoint)
                    if (
                        checkpoint.get("stop_reason")
                        or (
                            not cached_resume
                            and len(checkpoint["global_discovered_listing_ids"])
                            >= MAX_IDS
                        )
                    ):
                        break
                    time.sleep(DELAY_SECONDS)
                state["detail_candidates"] = []
                if (
                    checkpoint.get("stop_reason")
                    or len(checkpoint["global_discovered_listing_ids"]) >= MAX_IDS
                    or cached_resume
                ):
                    break
                page += 1
            if (
                checkpoint.get("stop_reason")
                or (
                    len(checkpoint["global_discovered_listing_ids"]) >= MAX_IDS
                    and not (
                        set(checkpoint["global_discovered_listing_ids"])
                        - set(checkpoint["global_detail_attempted_ids"])
                    )
                )
            ):
                break
        checkpoint["driver_recoveries"] = driver_recoveries
        checkpoint["current_phase"] = "completed"
        checkpoint["stop_reason"] = checkpoint.get("stop_reason") or (
            "target_unique_ids_reached"
            if len(checkpoint["global_discovered_listing_ids"]) >= MAX_IDS
            else "partitions_exhausted"
        )
        _save(checkpoint)
    raw = {
        "schema_version": "batdongsan-nationwide-raw-v1",
        "records": checkpoint["records"],
    }
    listings, observations = build_current_two_layer(checkpoint["records"])
    write_json_atomic(RAW_PATH, raw)
    write_json_atomic(
        PROCESSED_PATH,
        {
            "schema_version": "batdongsan-nationwide-listing-layer-v1",
            "records": listings,
        },
    )
    write_json_atomic(
        OBSERVATIONS_PATH,
        {
            "schema_version": "batdongsan-nationwide-observations-v1",
            "records": observations,
        },
    )
    report = _report(checkpoint, started_at, plan)
    write_json_atomic(REPORT_PATH, report)
    return report


if __name__ == "__main__":
    try:
        with SingleInstanceLock(LOCK_PATH):
            print(json.dumps(run(), ensure_ascii=False, indent=2))
    except BaseException as error:
        diagnostic = {
            "exception_type": type(error).__name__,
            "exception": str(error)[:500],
            "pid": __import__("os").getpid(),
            "parent_pid": __import__("os").getppid(),
            "shutdown_boundary": "main_exception_handler",
        }
        try:
            checkpoint = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
            checkpoint["current_phase"] = "interrupted"
            checkpoint["stop_reason"] = "runner_exception"
            checkpoint["last_error"] = (
                f"{diagnostic['exception_type']}: {diagnostic['exception']}"
            )
            checkpoint["termination_diagnostic"] = diagnostic
            _save(checkpoint)
            _finalize_artifacts(
                checkpoint, checkpoint.get("collection_started_at_utc", "")
            )
            diagnostic["checkpoint_finalized"] = True
        except BaseException as finalize_error:
            diagnostic["checkpoint_finalized"] = False
            diagnostic["finalization_error"] = (
                f"{type(finalize_error).__name__}: {finalize_error}"
            )
        print(json.dumps(diagnostic, ensure_ascii=False), file=sys.stderr)
        raise
