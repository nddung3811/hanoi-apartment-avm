"""Bounded category-only smoke for the Batdongsan final-response path.

This script intentionally has no detail navigation or parser usage. It exists
to distinguish category rendering failures from detail-pipeline failures.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_batdongsan_pilot import (  # noqa: E402
    CATEGORY_URL,
    PILOT_SESSION_CONFIG,
    category_records,
    classify_category_response,
    close_category_pages,
    fetch_category_response,
)

MAX_ATTEMPTS = 3
DELAY_SECONDS = 5.0
OUTPUT_DIR = ROOT / "data" / "quality"
LEGACY_OUTPUT_PATH = OUTPUT_DIR / "batdongsan_category_live_smoke.json"
# Retained as a compatibility reference; new runs never use this path by default.
OUTPUT_PATH = LEGACY_OUTPUT_PATH


def default_output_path() -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = uuid.uuid4().hex[:12]
    return OUTPUT_DIR / f"batdongsan_category_live_smoke_{timestamp}_{suffix}.json"


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(
                json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _failure_type(error: BaseException) -> str:
    if isinstance(error, TimeoutError) or "timeout" in type(error).__name__.casefold():
        return "timeout"
    return "navigation_error"


def run_smoke(
    *,
    session_factory=None,
    output_path: Path | None = None,
    delay_seconds: float = DELAY_SECONDS,
    disable_resources: bool = False,
) -> dict:
    if session_factory is None:
        from scrapling.fetchers import StealthySession

        session_factory = StealthySession

    logging.getLogger("scrapling").setLevel(logging.CRITICAL)
    # Scrapling 0.4.15 requires retries >= 1 and performs one navigation for
    # retries=1; this keeps each smoke attempt to exactly one fetch call.
    config = {**PILOT_SESSION_CONFIG, "retries": 1}
    attempts: list[dict] = []
    discovered_ids: set[str] = set()
    started = datetime.now(UTC)
    with session_factory(**config) as session:
        for attempt_number in range(1, MAX_ATTEMPTS + 1):
            if attempt_number > 1:
                time.sleep(delay_seconds)
                close_category_pages(session)
            started_attempt = time.monotonic()
            try:
                response, runtime = fetch_category_response(
                    session, CATEGORY_URL, disable_resources=disable_resources
                )
                found = category_records(str(runtime.get("rendered_html") or ""))
                headers = runtime.get("response_headers") or {}
                result = classify_category_response(
                    runtime, found, getattr(response, "status", None), headers
                )
                state = runtime.get("category_classification") or {}
                if result.startswith("VALID"):
                    discovered_ids.update(item["listing_id"] for item in found)
                attempts.append(
                    {
                        "attempt": attempt_number,
                        "status": getattr(response, "status", None),
                        "final_url": runtime.get("browser_final_url"),
                        "title": runtime.get("document_title", ""),
                        "dom_length": len(
                            str(runtime.get("rendered_html") or "").encode("utf-8")
                        ),
                        "card_count": state.get("card_count", 0),
                        "listing_urls": len(found),
                        "listing_ids": [item["listing_id"] for item in found],
                        "challenge_metadata_present": state.get(
                            "challenge_metadata_present", False
                        ),
                        "visible_blocking_challenge": state.get(
                            "visible_blocking_challenge", False
                        ),
                        "classifier_result": result,
                        "failure_type": None if result.startswith("VALID") else result,
                        "timeout": False,
                        "elapsed_seconds": round(
                            time.monotonic() - started_attempt, 3
                        ),
                    }
                )
                if result == "BLOCKED":
                    break
            except Exception as error:
                attempts.append(
                    {
                        "attempt": attempt_number,
                        "status": None,
                        "final_url": None,
                        "title": "",
                        "dom_length": 0,
                        "card_count": 0,
                        "listing_urls": 0,
                        "challenge_metadata_present": False,
                        "visible_blocking_challenge": False,
                        "classifier_result": "INVALID",
                        "failure_type": _failure_type(error),
                        "timeout": _failure_type(error) == "timeout",
                        "error_type": type(error).__name__,
                        "error": str(error)[:300],
                        "elapsed_seconds": round(
                            time.monotonic() - started_attempt, 3
                        ),
                    }
                )

    valid = sum(item["classifier_result"].startswith("VALID") for item in attempts)
    payload = {
        "experiment": "batdongsan_category_live_smoke_final_response",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "category_url": CATEGORY_URL,
        "configuration": config,
        "category_disable_resources": disable_resources,
        "max_attempts": MAX_ATTEMPTS,
        "delay_seconds": delay_seconds,
        "attempts": attempts,
        "summary": {
            "attempts": len(attempts),
            "valid_attempts": valid,
            "failed_attempts": len(attempts) - valid,
            "timeouts": sum(item.get("timeout", False) for item in attempts),
            "blocking_challenges": sum(
                item.get("classifier_result") == "BLOCKED" for item in attempts
            ),
            "unique_listing_ids": len(discovered_ids),
            "detail_requests": 0,
        },
    }
    resolved_output_path = (
        Path(output_path) if output_path is not None else default_output_path()
    )
    payload["output_path"] = str(resolved_output_path)
    _write_json_atomic(resolved_output_path, payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bounded Batdongsan category smoke")
    parser.add_argument(
        "--disable-resources",
        action="store_true",
        help="Pass disable_resources=True to category fetches only",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(
        json.dumps(
            run_smoke(disable_resources=args.disable_resources),
            ensure_ascii=False,
            indent=2,
        )
    )
