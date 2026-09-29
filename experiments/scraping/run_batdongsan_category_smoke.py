"""Bounded page-1 reliability smoke for Batdongsan category discovery."""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scrapling.fetchers import StealthyFetcher

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from batdongsan_antibot_success import (  # noqa: E402
    CATEGORY_URL,
    CHALLENGE_MARKERS,
    FINAL_CONFIG,
    clean,
    extract_cards,
    header,
)

OUTPUT_PATH = ROOT / "data" / "quality" / "batdongsan_category_smoke.json"
MAX_ATTEMPTS = 5
DELAY_SECONDS = 5


def _diagnose_response(response, attempt_number: int) -> dict:
    title = clean(response.css("title::text").get())
    body_nodes = response.css("body")
    body_text = clean(body_nodes[0].text if body_nodes else None) or ""
    card_count = len(response.css("div.js__card.js__card-listing"))
    listing_url_count, _ = extract_cards(response)
    challenge_text = any(
        marker in f"{title or ''}\n{body_text}".casefold()
        for marker in CHALLENGE_MARKERS
    )
    cf_mitigated = header(response, "cf-mitigated")
    challenge = challenge_text or (
        (cf_mitigated or "").casefold() == "challenge" and listing_url_count < 5
    )
    success = (
        response.status < 400
        and not challenge
        and card_count >= 5
        and listing_url_count >= 5
    )
    return {
        "attempt": attempt_number,
        "success": success,
        "final_url": str(response.url),
        "document_title": title,
        "status": response.status,
        "dom_length": len(response.body or b""),
        "visible_listing_card_count": card_count,
        "unique_real_listing_urls_found": listing_url_count,
        "challenge_or_interstitial_detected": challenge,
        "cf_mitigated": cf_mitigated,
        "timeout": False,
        "other_failure_reason": None if success else "normal_listing_dom_not_ready",
    }


def main() -> None:
    logging.getLogger("scrapling").setLevel(logging.CRITICAL)
    attempts: list[dict] = []
    started = datetime.now(UTC)
    for attempt_number in range(1, MAX_ATTEMPTS + 1):
        if attempt_number > 1:
            time.sleep(DELAY_SECONDS)
        try:
            response = StealthyFetcher.fetch(CATEGORY_URL, **FINAL_CONFIG)
            result = _diagnose_response(response, attempt_number)
        except Exception as error:
            error_type = type(error).__name__
            result = {
                "attempt": attempt_number,
                "success": False,
                "final_url": None,
                "document_title": None,
                "status": None,
                "dom_length": 0,
                "visible_listing_card_count": 0,
                "unique_real_listing_urls_found": 0,
                "challenge_or_interstitial_detected": False,
                "cf_mitigated": None,
                "timeout": "timeout" in error_type.casefold(),
                "other_failure_reason": f"{error_type}: {clean(str(error))}",
            }
        attempts.append(result)
        print(
            json.dumps(
                {
                    "attempt": attempt_number,
                    "success": result["success"],
                    "status": result["status"],
                    "cards": result["visible_listing_card_count"],
                    "listing_urls": result["unique_real_listing_urls_found"],
                    "challenge": result["challenge_or_interstitial_detected"],
                    "timeout": result["timeout"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    successful = sum(item["success"] for item in attempts)
    payload = {
        "experiment": "batdongsan_category_page_1_reliability_smoke",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "category_url": CATEGORY_URL,
        "configuration": FINAL_CONFIG,
        "attempt_limit": MAX_ATTEMPTS,
        "delay_seconds": DELAY_SECONDS,
        "browser_lifecycle": "fresh StealthyFetcher browser/context per attempt",
        "success_criterion": (
            "HTTP < 400, no challenge shell, at least five listing cards, "
            "and at least five unique real listing URLs"
        ),
        "summary": {
            "successful_attempts": successful,
            "failures": len(attempts) - successful,
            "timeouts": sum(item["timeout"] for item in attempts),
            "challenges": sum(
                item["challenge_or_interstitial_detected"] for item in attempts
            ),
        },
        "attempts": attempts,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
