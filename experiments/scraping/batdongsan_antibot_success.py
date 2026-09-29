"""Authorized one-page Batdongsan anti-bot proof of concept.

The script stores only five listing-card fields and redacts phone-like text. It
does not retain response HTML, contact data, cookies, or browser profile data.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin

from scrapling.fetchers import StealthyFetcher

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = ROOT / "data" / "raw" / "batdongsan_antibot_success_sample.json"
CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
LISTING_URL_RE = re.compile(r"-pr(?P<id>\d+)(?:\.html)?/?(?:$|[?#])", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?(?:\d|\*)){7,12}(?!\d)")
CONTACT_MARKERS = ("liên hệ", "zalo", "call", "lh ", "lh:")
CHALLENGE_MARKERS = (
    "just a moment",
    "performing security verification",
    "verify you are human",
    "cf-chl-",
)


FINAL_CONFIG = {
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


def clean(value: str | None) -> str | None:
    if not value:
        return None
    value = PHONE_RE.sub("[REDACTED]", " ".join(value.split()))
    return value or None


def contains_contact(value: str | None) -> bool:
    if not value:
        return False
    folded = value.casefold()
    return PHONE_RE.search(value) is not None or any(
        marker in folded for marker in CONTACT_MARKERS
    )


def first_text(card, selector: str) -> str | None:
    nodes = card.css(selector)
    return clean(nodes[0].get_all_text(strip=True) if nodes else None)


def header(response, name: str) -> str | None:
    wanted = name.casefold()
    for key, value in response.headers.items():
        if str(key).casefold() == wanted:
            return str(value)
    return None


def extract_cards(response) -> tuple[int, list[dict[str, str | None]]]:
    records: list[dict[str, str | None]] = []
    seen: set[str] = set()
    all_listing_urls: set[str] = set()

    for card in response.css("div.js__card.js__card-listing"):
        links = card.css("a.js__product-link-for-product-id[href]")
        if not links:
            continue
        link = links[0]
        listing_url = urljoin(CATEGORY_URL, link.attrib.get("href", ""))
        match = LISTING_URL_RE.search(listing_url)
        if not match:
            continue
        all_listing_urls.add(listing_url)
        if listing_url in seen or len(records) >= 5:
            continue
        raw_title = first_text(card, ".js__card-title")
        if contains_contact(raw_title):
            continue
        seen.add(listing_url)
        records.append(
            {
                "source_listing_id": link.attrib.get("data-product-id")
                or match.group("id"),
                "title": raw_title,
                "url": listing_url,
                "price": first_text(card, ".re__card-config-price"),
                "area": first_text(card, ".re__card-config-area"),
                "district_or_location": first_text(card, ".re__card-location"),
                "project": first_text(card, ".re__card-project"),
                "bedrooms": first_text(card, ".re__card-config-bedroom"),
            }
        )
    return len(all_listing_urls), records


def main() -> None:
    response = StealthyFetcher.fetch(CATEGORY_URL, **FINAL_CONFIG)
    title = clean(response.css("title::text").get())
    body_nodes = response.css("body")
    body_text = clean(body_nodes[0].text if body_nodes else None) or ""
    cf_mitigated = header(response, "cf-mitigated")
    listing_url_count, listings = extract_cards(response)
    challenge_text_present = any(
        marker in f"{title}\n{body_text}".casefold() for marker in CHALLENGE_MARKERS
    )
    cf_challenge_header = (
        cf_mitigated is not None and cf_mitigated.casefold() == "challenge"
    )
    challenge = challenge_text_present or (
        cf_challenge_header and listing_url_count < 5
    )
    success = (
        response.status < 400
        and not challenge
        and title is not None
        and title.casefold() != "just a moment..."
        and listing_url_count >= 5
        and len(listings) == 5
    )
    result = {
        "success": success,
        "tested_at_utc": datetime.now(UTC).isoformat(),
        "category_url": CATEGORY_URL,
        "fetcher": "StealthyFetcher",
        "configuration": FINAL_CONFIG,
        "status": response.status,
        "final_url": response.url,
        "title": title,
        "cf_mitigated": cf_mitigated,
        "cf_mitigated_blocking": cf_challenge_header and listing_url_count < 5,
        "challenge_observed": challenge,
        "real_listing_urls_found": listing_url_count,
        "sample_record_count": len(listings),
        "listings": listings,
    }
    if success:
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_PATH.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
