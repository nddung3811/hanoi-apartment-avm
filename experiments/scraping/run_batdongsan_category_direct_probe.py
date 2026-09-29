"""Offline-testable direct-navigation probe for Batdongsan category pages.

This deliberately does not use ``StealthySession.fetch``.  It uses the same
session/context, but navigates a fresh page with ``domcontentloaded`` so the
category probe does not wait for the page's full ``load`` event.
"""

from __future__ import annotations

import argparse
import json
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
    CATEGORY_SELECTOR,
    CATEGORY_URL,
    DOM_SELECTOR_TIMEOUT_MS,
    NAVIGATION_TIMEOUT_MS,
    PILOT_SESSION_CONFIG,
    category_records,
    classify_category_response,
    fetch_category_direct_response,
)

MAX_ATTEMPTS = 5
DELAY_SECONDS = 5.0
OUTPUT_DIR = ROOT / "data" / "quality"


def default_output_path() -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return OUTPUT_DIR / (
        f"batdongsan_category_direct_probe_{timestamp}_{uuid.uuid4().hex[:12]}.json"
    )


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


def run_probe(
    *,
    session_factory=None,
    output_path: Path | None = None,
    delay_seconds: float = DELAY_SECONDS,
) -> dict:
    if session_factory is None:
        from scrapling.fetchers import StealthySession

        session_factory = StealthySession
    config = {**PILOT_SESSION_CONFIG, "retries": 1}
    attempts: list[dict] = []
    discovered_ids: set[str] = set()
    started = datetime.now(UTC)
    with session_factory(**config) as session:
        for attempt_number in range(1, MAX_ATTEMPTS + 1):
            if attempt_number > 1:
                time.sleep(delay_seconds)
            started_attempt = time.monotonic()
            try:
                response, runtime = fetch_category_direct_response(
                    session, CATEGORY_URL
                )
                status = getattr(response, "status", None)
                found = category_records(str(runtime.get("rendered_html") or ""))
                result = classify_category_response(
                    runtime,
                    found,
                    status,
                    runtime.get("response_headers") or {},
                )
                state = runtime.get("category_classification") or {}
                if result.startswith("VALID"):
                    discovered_ids.update(item["listing_id"] for item in found)
                attempts.append(
                    {
                        "attempt": attempt_number,
                        "status": status,
                        "final_url": runtime.get("browser_final_url"),
                        "title": runtime.get("document_title", ""),
                        "dom_length": len(
                            str(runtime.get("rendered_html") or "").encode("utf-8")
                        ),
                        "card_count": state.get("card_count", 0),
                        "listing_urls": len(found),
                        "goto_status": (
                            runtime.get("goto_response") or {}
                        ).get("status"),
                        "final_main_document_status": (
                            runtime.get("latest_main_document_response") or {}
                        ).get("status"),
                        "main_document_responses": runtime.get(
                            "main_document_responses", []
                        ),
                        "navigation_status": status,
                        "navigation_challenge_metadata": runtime.get(
                            "response_headers", {}
                        ).get("cf-mitigated")
                        == "challenge",
                        "challenge_metadata_present": state.get(
                            "challenge_metadata_present", False
                        ),
                        "visible_blocking_challenge": state.get(
                            "visible_blocking_challenge", False
                        ),
                        "classifier_result": result,
                        "selector_error": runtime.get("selector_error"),
                        "timeout": False,
                        "elapsed_seconds": round(time.monotonic() - started_attempt, 3),
                    }
                )
                if result == "BLOCKED":
                    break
            except Exception as error:
                timeout = "timeout" in type(error).__name__.casefold()
                attempts.append(
                    {
                        "attempt": attempt_number,
                        "status": None,
                        "final_url": None,
                        "title": "",
                        "dom_length": 0,
                        "card_count": 0,
                        "listing_urls": 0,
                        "classifier_result": "INVALID",
                        "selector_error": None,
                        "timeout": timeout,
                        "error_type": type(error).__name__,
                        "error": str(error)[:300],
                        "elapsed_seconds": round(time.monotonic() - started_attempt, 3),
                    }
                )

    payload = {
        "experiment": "batdongsan_category_direct_navigation_probe",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "category_url": CATEGORY_URL,
        "configuration": config,
        "navigation": {
            "wait_until": "domcontentloaded",
            "referer": "https://www.google.com/",
            "timeout_ms": NAVIGATION_TIMEOUT_MS,
            "selector": CATEGORY_SELECTOR,
            "selector_timeout_ms": DOM_SELECTOR_TIMEOUT_MS,
        },
        "max_attempts": MAX_ATTEMPTS,
        "delay_seconds": delay_seconds,
        "attempts": attempts,
        "summary": {
            "attempts": len(attempts),
            "valid_attempts": sum(
                item["classifier_result"].startswith("VALID") for item in attempts
            ),
            "timeouts": sum(item["timeout"] for item in attempts),
            "unique_listing_ids": len(discovered_ids),
            "detail_requests": 0,
        },
    }
    resolved_output_path = Path(output_path) if output_path else default_output_path()
    payload["output_path"] = str(resolved_output_path)
    _write_json_atomic(resolved_output_path, payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bounded direct category probe")
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(
        json.dumps(run_probe(output_path=args.output_path), ensure_ascii=True, indent=2)
    )
