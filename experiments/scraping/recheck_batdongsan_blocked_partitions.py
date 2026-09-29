"""One bounded category preflight per blocked partition; no detail requests."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import UTC, datetime

from batdongsan_nationwide_planner import write_json_atomic
from run_batdongsan_category_preflight import (
    CHECKPOINT,
    ROOT,
    ensure_collector_idle,
    run_preflight,
)

OUTPUT_DIR = ROOT / "data/quality/full_resume_preflights"
REPORT = ROOT / "data/quality/full_resume_recheck_report.json"


def blocked_partitions(checkpoint: dict) -> list[tuple[str, dict, int]]:
    return [
        (partition_id, state, int(checkpoint["next_page_by_partition"][partition_id]))
        for partition_id, state in checkpoint["partitions"].items()
        if state.get("status") == "BLOCKED_PENDING_RETRY"
    ]


def run(*, max_partitions: int = 5, delay_seconds: float = 4.0) -> dict:
    if max_partitions < 1 or delay_seconds < 0:
        raise ValueError("invalid preflight bounds")
    ensure_collector_idle()
    checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    queue = blocked_partitions(checkpoint)[:max_partitions]
    report_path = REPORT.with_name(
        f"{REPORT.stem}.{datetime.now(UTC):%Y%m%dT%H%M%SZ}."
        f"{uuid.uuid4().hex[:8]}{REPORT.suffix}"
    )
    report = {
        "schema_version": "batdongsan-blocked-partition-recheck-v1",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "checkpoint_run_id": checkpoint.get("run_id"),
        "max_partitions": max_partitions,
        "delay_seconds": delay_seconds,
        "results": [],
        "detail_requests": 0,
        "report_path": str(report_path),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    consecutive_errors = 0
    for index, (partition_id, state, page) in enumerate(queue):
        if index:
            time.sleep(delay_seconds)
        try:
            ensure_collector_idle()
        except RuntimeError:
            report["stop_reason"] = "collector_lock_appeared"
            break
        evidence_path = OUTPUT_DIR / (
            f"{partition_id}-p{page}-"
            f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}.json"
        )
        try:
            evidence = run_preflight(
                category_url_value=str(state["category_url"]),
                partition_id=partition_id,
                page=page,
                output_path=evidence_path,
                checkpoint_path=CHECKPOINT,
                requeue_if_healthy=True,
            )
        except Exception as error:
            report["results"].append(
                {
                    "partition_id": partition_id,
                    "page": page,
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "evidence_path": str(evidence_path),
                }
            )
            consecutive_errors += 1
        else:
            report["results"].append(
                {
                    "partition_id": partition_id,
                    "page": page,
                    "healthy": evidence.get("healthy"),
                    "classification": evidence.get("classification"),
                    "http_status": evidence.get("http_status"),
                    "primary_cards": evidence.get("primary_card_container_count"),
                    "listing_urls": evidence.get("listing_url_count"),
                    "requeued": bool(evidence.get("checkpoint_backup")),
                    "evidence_path": str(evidence_path),
                }
            )
            consecutive_errors = 0 if evidence.get("error_type") is None else (
                consecutive_errors + 1
            )
            if evidence.get("visible_blocking_challenge") or (
                evidence.get("http_status") == 429
            ):
                report["stop_reason"] = "visible_access_block"
                write_json_atomic(report_path, report)
                break
        write_json_atomic(report_path, report)
        if consecutive_errors >= 2:
            report["stop_reason"] = "repeated_preflight_errors"
            break
    report.setdefault("stop_reason", "bounded_recheck_complete")
    report["finished_at_utc"] = datetime.now(UTC).isoformat()
    report["requeued_count"] = sum(bool(r.get("requeued")) for r in report["results"])
    write_json_atomic(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-partitions", type=int, default=5)
    parser.add_argument("--delay-seconds", type=float, default=4.0)
    args = parser.parse_args()
    result = run(
        max_partitions=args.max_partitions, delay_seconds=args.delay_seconds
    )
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
