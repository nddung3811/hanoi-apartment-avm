"""Probe Batdongsan details after warming one persistent browser context.

This experiment is intentionally bounded to one category page and at most five
detail pages. It persists sanitized structural diagnostics only: no HTML body,
cookie values, contact data, or seller/agent identity.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

from detail_feasibility_10 import (
    CATEGORY_URL,
    CHALLENGE_MARKERS,
    LISTING_URL_RE,
    clean,
    inspect_response,
    safe_url,
)
from lxml import html as lxml_html
from scrapling.fetchers import StealthySession

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = ROOT / "data" / "raw" / "detail_same_session_probe.json"
MAX_DETAILS = 6
DELAY_SECONDS = 4
DOM_SETTLE_TIMEOUT_MS = 30_000
POLL_INTERVAL_MS = 2_000
LOCAL_CHALLENGE_MARKERS = CHALLENGE_MARKERS + (
    "chờ một chút",
    "đang thực hiện xác minh bảo mật",
)

SESSION_CONFIG = {
    "headless": False,
    "solve_cloudflare": True,
    "real_chrome": True,
    "google_search": True,
    "network_idle": False,
    "load_dom": True,
    "wait": 0,
    "timeout": 60_000,
    "retries": 1,
    "locale": "vi-VN",
    "timezone_id": "Asia/Ho_Chi_Minh",
    "block_webrtc": True,
    "hide_canvas": True,
    "allow_webgl": True,
    "max_pages": 1,
    "capture_xhr": r"https://(?:www\.)?batdongsan\.com\.vn/.*",
}


def capture_state(runtime: dict, expected_listing_id: str | None = None):
    def action(page) -> None:
        samples: list[dict] = []
        rendered_html = ""
        for elapsed_ms in range(
            0, DOM_SETTLE_TIMEOUT_MS + POLL_INTERVAL_MS, POLL_INTERVAL_MS
        ):
            rendered_html = page.content()
            title = page.title()
            listing_anchor_count = page.evaluate(
                "() => document.querySelectorAll(\"a[href*='-pr']\").length",
                isolated_context=False,
            )
            h1_count = page.evaluate(
                "() => document.querySelectorAll('h1').length",
                isolated_context=False,
            )
            challenge = any(
                marker in f"{title} {rendered_html}".casefold()
                for marker in LOCAL_CHALLENGE_MARKERS
            )
            samples.append(
                {
                    "elapsed_ms": elapsed_ms,
                    "title": clean(title),
                    "dom_length": len(rendered_html.encode("utf-8")),
                    "listing_anchor_count": listing_anchor_count,
                    "h1_count": h1_count,
                    "challenge_marker": challenge,
                }
            )
            category_ready = listing_anchor_count >= MAX_DETAILS
            detail_ready = bool(
                expected_listing_id
                and h1_count
                and expected_listing_id in rendered_html
                and not challenge
            )
            if category_ready or detail_ready:
                break
            page.wait_for_timeout(POLL_INTERVAL_MS)
        runtime["timing_samples"] = samples
        runtime["initial_title"] = samples[0]["title"] if samples else None
        runtime["initial_dom_length"] = (
            samples[0]["dom_length"] if samples else 0
        )
        runtime["browser_final_url"] = page.url
        runtime["document_title"] = page.title()
        runtime["rendered_html"] = rendered_html
        runtime["cookie_names"] = sorted(
            {cookie["name"] for cookie in page.context.cookies()}
        )
        runtime["local_storage_key_count"] = page.evaluate(
            "() => window.localStorage.length", isolated_context=False
        )
        runtime["session_storage_key_count"] = page.evaluate(
            "() => window.sessionStorage.length", isolated_context=False
        )

    return action


def category_summary(response, runtime: dict) -> tuple[dict, list[dict]]:
    html_text = runtime.get("rendered_html", "")
    document = lxml_html.fromstring(html_text) if html_text.strip() else None
    title = clean(runtime.get("document_title"))
    body_text = (
        " ".join(document.text_content().split()) if document is not None else ""
    )
    challenge = any(
        marker in f"{title or ''} {body_text}".casefold()
        for marker in LOCAL_CHALLENGE_MARKERS
    )
    records: list[dict] = []
    seen: set[str] = set()
    if document is not None and not challenge:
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
    valid = (
        getattr(response, "status", 999) < 400
        and not challenge
        and len(records) >= MAX_DETAILS
        and title is not None
        and "căn hộ" in title.casefold()
    )
    return {
        "http_status": getattr(response, "status", None),
        "final_url": safe_url(runtime.get("browser_final_url")),
        "title": title,
        "initial_title": clean(runtime.get("initial_title")),
        "initial_dom_length": runtime.get("initial_dom_length", 0),
        "challenge_detected": challenge,
        "normal_category_dom": valid,
        "listing_urls_found": len(records),
        "html_dom_length": len(html_text.encode("utf-8")),
        "cookie_names": runtime.get("cookie_names", []),
        "local_storage_key_count": runtime.get("local_storage_key_count", 0),
        "session_storage_key_count": runtime.get("session_storage_key_count", 0),
        "timing_samples": runtime.get("timing_samples", []),
    }, records[:MAX_DETAILS]


def main() -> None:
    started = datetime.now(UTC)
    category_runtime: dict = {}
    details: list[dict] = []
    category: dict = {}
    records: list[dict] = []
    with StealthySession(**SESSION_CONFIG) as session:
        category_response = session.fetch(
            CATEGORY_URL,
            page_action=capture_state(category_runtime),
        )
        category, records = category_summary(category_response, category_runtime)
        if category["normal_category_dom"]:
            for index, record in enumerate(records):
                if index:
                    time.sleep(DELAY_SECONDS)
                runtime: dict = {}
                try:
                    response = session.fetch(
                        record["url"],
                        google_search=False,
                        page_action=capture_state(
                            runtime, expected_listing_id=str(record["listing_id"])
                        ),
                    )
                    detail = inspect_response(record, response, runtime)
                except Exception as error:  # browser failures are evidence here
                    detail = inspect_response(record, None, runtime, error)
                detail["initial_title"] = clean(runtime.get("initial_title"))
                detail["initial_dom_length"] = runtime.get("initial_dom_length", 0)
                detail["cookie_names"] = runtime.get("cookie_names", [])
                detail["local_storage_key_count"] = runtime.get(
                    "local_storage_key_count", 0
                )
                detail["session_storage_key_count"] = runtime.get(
                    "session_storage_key_count", 0
                )
                detail["timing_samples"] = runtime.get("timing_samples", [])
                details.append(detail)
                if sum(item.get("normal_detail_dom", False) for item in details) >= 5:
                    break
    successful = sum(item.get("normal_detail_dom", False) for item in details)
    challenged = sum(item.get("challenge_detected", False) for item in details)
    payload = {
        "experiment": "batdongsan_detail_same_session_probe",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "method": (
            "StealthySession category warm-up then same-context detail navigation"
        ),
        "configuration": SESSION_CONFIG,
        "delay_seconds": DELAY_SECONDS,
        "category": category,
        "detail_attempts": len(details),
        "successful_details": successful,
        "challenged_details": challenged,
        "other_failures": len(details) - successful - challenged,
        "details": details,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "category_valid": category.get("normal_category_dom", False),
                "listing_urls_found": category.get("listing_urls_found", 0),
                "detail_attempts": len(details),
                "successful_details": successful,
                "challenged_details": challenged,
                "other_failures": len(details) - successful - challenged,
                "output": str(OUTPUT_PATH),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
