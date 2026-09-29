"""Low-volume page-1 category reliability smoke test."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin

from scrapling.fetchers import StealthyFetcher

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from detail_feasibility_10 import clean  # noqa: E402

CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
OUTPUT_PATH = ROOT / "data" / "quality" / "batdongsan_category_smoke.json"
LISTING_URL_RE = re.compile(r"-pr(?P<id>\d+)(?:\.html)?/?(?:$|[?#])", re.I)
CHALLENGE_MARKERS = (
    "just a moment",
    "performing security verification",
    "verify you are human",
    "cf-chl-",
    "challenge-platform",
)
CONFIG = {
    "headless": False,
    "solve_cloudflare": True,
    "real_chrome": True,
    "google_search": True,
    "network_idle": False,
    "load_dom": True,
    "wait": 10_000,
    "timeout": 60_000,
    "retries": 1,
    "locale": "vi-VN",
    "timezone_id": "Asia/Ho_Chi_Minh",
    "block_webrtc": True,
    "hide_canvas": True,
    "allow_webgl": True,
}


def header(response, name: str) -> str | None:
    wanted = name.casefold()
    for key, value in response.headers.items():
        if str(key).casefold() == wanted:
            return str(value)
    return None


def inspect(response) -> dict:
    title = clean(response.css("title::text").get())
    body = response.css("body")
    body_text = body[0].text if body else ""
    html = response.html_content or ""
    urls: list[str] = []
    ids: set[str] = set()
    for link in response.css("a[href]"):
        url = urljoin(CATEGORY_URL, link.attrib.get("href", ""))
        match = LISTING_URL_RE.search(url)
        if match:
            urls.append(url)
            ids.add(match.group("id"))
    folded = f"{title or ''} {body_text}".casefold()
    challenge = any(marker in folded for marker in CHALLENGE_MARKERS)
    normal_title = bool(title and "căn hộ" in title.casefold())
    success = (
        response.status < 400
        and normal_title
        and len(ids) >= 5
        and not challenge
        and title.casefold() != "just a moment..."
    )
    return {
        "status": response.status,
        "final_url": str(response.url),
        "title": title,
        "dom_length": len(html.encode("utf-8")),
        "visible_listing_card_count": len(
            response.css("div.js__card.js__card-listing")
        ),
        "real_listing_urls_found": len(urls),
        "unique_listing_ids": len(ids),
        "challenge_detected": challenge,
        "cf_mitigated": header(response, "cf-mitigated"),
        "success": success,
    }


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--attempts", type=int, default=5)
    args.add_argument("--delay", type=float, default=4)
    options = args.parse_args()
    if not 1 <= options.attempts <= 5:
        raise SystemExit("hard limit: attempts must be between 1 and 5")
    logging.getLogger("scrapling").setLevel(logging.CRITICAL)
    results: list[dict] = []
    for attempt_number in range(1, options.attempts + 1):
        if attempt_number > 1:
            time.sleep(options.delay)
        started = datetime.now(UTC)
        result = {
            "attempt": attempt_number,
            "started_at_utc": started.isoformat(),
            "timeout": False,
            "other_failure": None,
        }
        try:
            response = StealthyFetcher.fetch(CATEGORY_URL, **CONFIG)
            result.update(inspect(response))
        except Exception as error:
            result.update(
                {
                    "timeout": "TimeoutError" in type(error).__name__,
                    "other_failure": {
                        "type": type(error).__name__,
                        "message": clean(str(error))[:300],
                    },
                    "success": False,
                }
            )
        result["finished_at_utc"] = datetime.now(UTC).isoformat()
        results.append(result)
    payload = {
        "experiment": "batdongsan_category_page1_smoke",
        "category_url": CATEGORY_URL,
        "configuration": CONFIG,
        "delay_seconds": options.delay,
        "attempt_limit": options.attempts,
        "attempts": results,
        "successful_attempts": sum(item.get("success", False) for item in results),
        "failure_count": sum(not item.get("success", False) for item in results),
        "timeout_count": sum(item.get("timeout", False) for item in results),
        "challenge_count": sum(
            item.get("challenge_detected", False) for item in results
        ),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
