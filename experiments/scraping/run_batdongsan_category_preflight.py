"""Persist one bounded Batdongsan category preflight result.

This is intentionally separate from the collection runner. It records the
final rendered DOM classification before any resume decision and keeps UTF-8
persistence independent from the Windows console encoding.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_batdongsan_pilot as pilot  # noqa: E402
from batdongsan_nationwide_planner import write_json_atomic  # noqa: E402

from avm.acquisition.single_instance import SingleInstanceLock  # noqa: E402

CHECKPOINT = ROOT / "data/quality/batdongsan_full_current_snapshot_checkpoint.json"
WORKER_LOCK = ROOT / "data/metadata/batdongsan_full_current_snapshot.lock"
SUPERVISOR_LOCK = ROOT / "data/metadata/batdongsan_full_supervisor.lock"
BACKUP_DIR = ROOT / "data/quality/checkpoint_recovery_backups"
DEFAULT_OUTPUT = (
    ROOT
    / "data/quality/batdongsan_full_current_snapshot_category_preflight_hanoi_p127.json"
)


def category_url(category_url_value: str, page: int) -> str:
    base = category_url_value.rstrip("/")
    return base if page == 1 else f"{base}/p{page}"


def console_text(payload: dict) -> str:
    """Return ASCII-safe JSON for terminals with a legacy code page."""

    return json.dumps(payload, ensure_ascii=True, indent=2)


def persist_result(path: Path, payload: dict) -> None:
    """Persist the result before attempting any console output."""

    write_json_atomic(path, payload)


def _last_valid_page(state: dict) -> int | None:
    pages: list[int] = []
    for item in state.get("category_diagnostics", []):
        if item.get("healthy") is True:
            try:
                pages.append(int(item["page"]))
            except (KeyError, TypeError, ValueError):
                continue
    return max(pages) if pages else None


def _evidence_label(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def ensure_collector_idle() -> None:
    """Recover a stale worker lock, but never disturb a live collector."""

    if SUPERVISOR_LOCK.exists():
        raise RuntimeError("supervisor lock exists; refusing concurrent preflight")
    if WORKER_LOCK.exists():
        with SingleInstanceLock(WORKER_LOCK):
            pass


def _mark_blocked_partition(
    *, checkpoint_path: Path, partition_id: str, page: int, evidence_path: Path
) -> None:
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    state = checkpoint["partitions"][partition_id]
    state.update(
        {
            "status": "BLOCKED_PENDING_RETRY",
            "blocked_page": page,
            "last_valid_page": _last_valid_page(state),
            "blocked_at_utc": datetime.now(UTC).isoformat(),
            "blocked_evidence_path": _evidence_label(evidence_path),
        }
    )
    checkpoint["last_preflight"] = {
        "partition_id": partition_id,
        "page": page,
        "evidence_path": _evidence_label(evidence_path),
    }
    write_json_atomic(checkpoint_path, checkpoint)


def _requeue_healthy_partition(
    *, checkpoint_path: Path, partition_id: str, page: int, evidence_path: Path
) -> Path:
    """Requeue only the proven-healthy cursor, keeping a full checkpoint backup."""

    ensure_collector_idle()
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if not (
        evidence.get("healthy") is True
        and evidence.get("classification")
        in {"VALID", "VALID_WITH_CHALLENGE_METADATA", "VALID_WITH_HTTP_WARNING"}
        and evidence.get("partition_id") == partition_id
        and evidence.get("page") == page
        and int(evidence.get("primary_card_container_count") or 0) >= 1
        and int(evidence.get("primary_card_url_count") or 0) >= 1
        and not evidence.get("visible_blocking_challenge")
        and not evidence.get("visible_access_denied")
    ):
        raise ValueError("preflight does not prove a healthy category page")
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    state = checkpoint["partitions"][partition_id]
    if state.get("status") != "BLOCKED_PENDING_RETRY":
        raise ValueError("partition is not blocked pending retry")
    if int(checkpoint["next_page_by_partition"][partition_id]) != page:
        raise ValueError("preflight page differs from resume cursor")
    expected_url = category_url(str(state["category_url"]), page)
    if evidence.get("url") != expected_url:
        raise ValueError("preflight URL differs from partition category URL")

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    backup = BACKUP_DIR / (
        f"{checkpoint_path.stem}.{datetime.now(UTC):%Y%m%dT%H%M%SZ}."
        f"{uuid.uuid4().hex[:8]}.json"
    )
    shutil.copy2(checkpoint_path, backup)
    state["status"] = "PENDING"
    state["requeued_at_utc"] = datetime.now(UTC).isoformat()
    state["requeue_evidence_path"] = _evidence_label(evidence_path)
    state["requeue_checkpoint_backup"] = _evidence_label(backup)
    write_json_atomic(checkpoint_path, checkpoint)
    return backup


def run_preflight(
    *,
    category_url_value: str,
    partition_id: str,
    page: int,
    output_path: Path,
    checkpoint_path: Path = CHECKPOINT,
    requeue_if_healthy: bool = False,
) -> dict:
    started = datetime.now(UTC)
    payload: dict = {
        "experiment": "batdongsan_full_current_snapshot_category_preflight",
        "started_at_utc": started.isoformat(),
        "partition_id": partition_id,
        "page": page,
        "url": category_url(category_url_value, page),
        "detail_requests": 0,
    }
    try:
        from scrapling.fetchers import StealthySession

        with StealthySession(**pilot.PILOT_SESSION_CONFIG) as session:
            response, runtime = pilot.fetch_category_direct_response(
                session, payload["url"]
            )
            found = pilot.category_records(str(runtime.get("rendered_html") or ""))
            status = getattr(response, "status", None)
            headers = pilot._selected_response_headers(response)
            classification = pilot.classify_category_response(
                runtime,
                found,
                status,
                runtime.get("response_headers") or {},
            )
            healthy = pilot.category_is_healthy(runtime, found, status, headers)
            category_state = runtime.get("category_classification") or {}
            payload.update(
                {
                    "finished_at_utc": datetime.now(UTC).isoformat(),
                    "http_status": status,
                    "final_url": runtime.get("browser_final_url"),
                    "title": runtime.get("document_title", ""),
                    "dom_length": len(
                        str(runtime.get("rendered_html") or "").encode("utf-8")
                    ),
                    "card_count": len(found),
                    "primary_card_container_count": category_state.get("card_count"),
                    "primary_card_url_count": category_state.get(
                        "card_listing_urls"
                    ),
                    "visible_access_denied": bool(
                        category_state.get("visible_access_denied")
                    ),
                    "listing_url_count": len(
                        {str(item["url"]) for item in found if item.get("url")}
                    ),
                    "listing_ids": sorted(
                        {
                            str(item["listing_id"])
                            for item in found
                            if item.get("listing_id")
                        }
                    ),
                    "challenge_metadata_present": bool(
                        category_state.get("challenge_metadata_present")
                    ),
                    "visible_blocking_challenge": bool(
                        category_state.get("visible_blocking_challenge")
                    ),
                    "healthy": healthy,
                    "classification": classification,
                    "selector_error": runtime.get("selector_error"),
                    "main_document_responses": runtime.get(
                        "main_document_responses", []
                    ),
                }
            )
    except Exception as error:
        payload.update(
            {
                "finished_at_utc": datetime.now(UTC).isoformat(),
                "healthy": False,
                "classification": "INVALID",
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )

    persist_result(output_path, payload)
    if payload.get("classification") == "BLOCKED":
        _mark_blocked_partition(
            checkpoint_path=checkpoint_path,
            partition_id=partition_id,
            page=page,
            evidence_path=output_path,
        )
    elif requeue_if_healthy and payload.get("healthy") is True:
        backup = _requeue_healthy_partition(
            checkpoint_path=checkpoint_path,
            partition_id=partition_id,
            page=page,
            evidence_path=output_path,
        )
        payload["checkpoint_backup"] = _evidence_label(backup)
        persist_result(output_path, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--partition-id", default="market_hanoi")
    parser.add_argument(
        "--category-url",
        default="https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi",
    )
    parser.add_argument("--page", type=int, default=127)
    parser.add_argument("--requeue-if-healthy", action="store_true")
    args = parser.parse_args()
    payload = run_preflight(
        category_url_value=args.category_url,
        partition_id=args.partition_id,
        page=args.page,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        requeue_if_healthy=args.requeue_if_healthy,
    )
    try:
        print(console_text(payload))
    except UnicodeEncodeError:
        sys.stdout.buffer.write((console_text(payload) + "\n").encode("ascii"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
