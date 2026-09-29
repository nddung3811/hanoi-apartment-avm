"""Run a bounded Batdongsan detail-parser prototype validation."""

from __future__ import annotations

import json
import logging
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from lxml import html as lxml_html
from scrapling.fetchers import StealthySession

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detail_feasibility_10 import (  # noqa: E402
    CATEGORY_URL,
    LISTING_URL_RE,
    clean,
    safe_url,
)
from detail_same_session_probe import (  # noqa: E402
    LOCAL_CHALLENGE_MARKERS,
    SESSION_CONFIG,
    capture_state,
)

from avm.parsing.batdongsan import BatdongsanDetailParser  # noqa: E402

OUTPUT_PATH = ROOT / "data" / "raw" / "detail_parser_prototype.json"
MAX_DETAIL_ATTEMPTS = 28
TARGET_SUCCESSES = 25
DELAY_SECONDS = 4


def category_records(runtime: dict) -> list[dict]:
    """Extract unique detail URLs from the warmed category DOM."""

    html_text = runtime.get("rendered_html", "")
    document = lxml_html.fromstring(html_text) if html_text.strip() else None
    records: list[dict] = []
    seen: set[str] = set()
    if document is None:
        return records
    for rank, link in enumerate(document.cssselect("a[href]"), 1):
        url = safe_url(link.get("href"))
        if url and not url.startswith("http"):
            url = safe_url(f"https://batdongsan.com.vn{url}")
        match = LISTING_URL_RE.search(url or "")
        if not match or not url or url in seen:
            continue
        seen.add(url)
        records.append(
            {
                "listing_id": match.group("id"),
                "url": url,
                "category_rank": rank,
            }
        )
    return records


def challenge_detected(runtime: dict) -> bool:
    title = str(runtime.get("document_title") or "")
    html = str(runtime.get("rendered_html") or "")
    folded = f"{title} {html}".casefold()
    return any(marker in folded for marker in LOCAL_CHALLENGE_MARKERS)


def completeness(records: list[dict]) -> dict[str, int]:
    fields = (
        "title",
        "asking_price_vnd",
        "price_text",
        "area_m2",
        "bedrooms",
        "bathrooms",
        "project",
        "district",
        "ward",
        "full_location",
        "floor",
        "building_tower",
        "legal_status",
        "furniture",
        "house_orientation",
        "balcony_orientation",
        "description",
        "posting_date",
        "latitude",
        "longitude",
    )
    return {
        field: sum(item.get(field) is not None for item in records)
        for field in fields
    }


def main() -> None:
    logging.getLogger("scrapling").setLevel(logging.CRITICAL)
    parser = BatdongsanDetailParser()
    category_runtime: dict = {}
    attempts: list[dict] = []
    parsed_records: list[dict] = []
    started = datetime.now(UTC)
    stop_reason = "max_detail_attempts"

    with StealthySession(**SESSION_CONFIG) as session:
        category_response = session.fetch(
            CATEGORY_URL,
            page_action=capture_state(category_runtime),
        )
        discovered = category_records(category_runtime)
        category_challenge = challenge_detected(category_runtime)
        if category_response.status >= 400 or category_challenge or not discovered:
            stop_reason = "category_not_ready"
        else:
            # Card zero repeatedly times out; use the remaining unique live URLs.
            for index, item in enumerate(discovered[1 : MAX_DETAIL_ATTEMPTS + 1]):
                if index:
                    time.sleep(DELAY_SECONDS)
                runtime: dict = {}
                attempt = {
                    "listing_id": item["listing_id"],
                    "url": item["url"],
                    "category_rank": item["category_rank"],
                }
                try:
                    response = session.fetch(
                        item["url"],
                        google_search=False,
                        page_action=capture_state(
                            runtime, expected_listing_id=item["listing_id"]
                        ),
                    )
                    challenged = challenge_detected(runtime)
                    attempt.update(
                        {
                            "http_status": response.status,
                            "challenge_detected": challenged,
                            "dom_length": len(
                                runtime.get("rendered_html", "").encode("utf-8")
                            ),
                        }
                    )
                    if response.status in {403, 429} or challenged:
                        attempt["outcome"] = "BLOCK_OR_CHALLENGE"
                        attempts.append(attempt)
                        stop_reason = "block_or_challenge"
                        break
                    try:
                        record = parser.parse(
                            runtime.get("rendered_html", ""), url=item["url"]
                        )
                    except (TypeError, ValueError) as error:
                        attempt.update(
                            {
                                "outcome": "PARSER_FATAL",
                                "error_type": type(error).__name__,
                                "error": clean(str(error), 300),
                            }
                        )
                    else:
                        parsed = asdict(record)
                        parsed_records.append(parsed)
                        attempt.update(
                            {
                                "outcome": "PARSED",
                                "warning_count": len(record.parser_warnings),
                                "warnings": list(record.parser_warnings),
                            }
                        )
                except Exception as error:  # browser failures are audit evidence
                    attempt.update(
                        {
                            "outcome": "BROWSER_FAILURE",
                            "challenge_detected": False,
                            "error_type": type(error).__name__,
                            "error": clean(str(error), 300),
                        }
                    )
                attempts.append(attempt)
                if len(parsed_records) >= TARGET_SUCCESSES:
                    stop_reason = "target_successes_reached"
                    break

    warnings = Counter(
        warning
        for record in parsed_records
        for warning in record["parser_warnings"]
    )
    multi_units = Counter(
        "uncertain" if record["multi_unit_listing"] is None
        else str(record["multi_unit_listing"]).lower()
        for record in parsed_records
    )
    payload = {
        "experiment": "batdongsan_detail_parser_prototype",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "category_url": CATEGORY_URL,
        "method": "StealthySession warm-up and same-context sequential details",
        "configuration": SESSION_CONFIG,
        "delay_seconds": DELAY_SECONDS,
        "max_detail_attempts": MAX_DETAIL_ATTEMPTS,
        "target_successes": TARGET_SUCCESSES,
        "category_status": getattr(category_response, "status", None),
        "category_challenge": category_challenge,
        "category_urls_discovered": len(discovered),
        "detail_attempts": len(attempts),
        "successfully_parsed": len(parsed_records),
        "fatal_parser_failures": sum(
            item.get("outcome") == "PARSER_FATAL" for item in attempts
        ),
        "browser_failures": sum(
            item.get("outcome") == "BROWSER_FAILURE" for item in attempts
        ),
        "challenged_or_blocked": sum(
            item.get("outcome") == "BLOCK_OR_CHALLENGE" for item in attempts
        ),
        "stop_reason": stop_reason,
        "field_completeness": completeness(parsed_records),
        "warning_counts": dict(warnings),
        "multi_unit_counts": dict(multi_units),
        "attempts": attempts,
        "records": parsed_records,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "detail_attempts": len(attempts),
                "successfully_parsed": len(parsed_records),
                "stop_reason": stop_reason,
                "output": str(OUTPUT_PATH),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
