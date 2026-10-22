"""Small, conservative Batdongsan.com.vn feasibility probe.

This is intentionally not a production crawler. It uses Scrapling's ordinary
HTTP fetcher only, disables browser impersonation and generated stealth
headers, makes no retries, and never stores response HTML.
"""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin

from scrapling.fetchers import Fetcher

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = ROOT / "data" / "raw" / "batdongsan_feasibility_sample.json"

ROBOTS_URL = "https://batdongsan.com.vn/robots.txt"
CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
USER_AGENT = "hanoi-apartment-avm-feasibility/0.1 (research; no personal data)"
LISTING_URL_RE = re.compile(r"-pr\d+(?:\.html)?/?$", re.IGNORECASE)
BLOCK_MARKERS = (
    "captcha",
    "cloudflare",
    "cf-chl-",
    "access denied",
    "verify you are human",
    "just a moment",
    "bot detection",
    "unusual traffic",
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def header_value(response, name: str) -> str | None:
    wanted = name.lower()
    for key, value in response.headers.items():
        if str(key).lower() == wanted:
            return str(value)
    return None


def classify(response) -> str:
    body = (response.body or b"").decode("utf-8", errors="replace")
    lowered = body.lower()
    if response.status in {401, 403, 407, 429, 444, 503}:
        return "access_blocked"
    if any(marker in lowered for marker in BLOCK_MARKERS):
        return "access_challenge"
    if response.status >= 400:
        return "http_error"
    return "accessible_html" if "<html" in lowered else "accessible_non_html"


def discover_listing_urls(page) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for href in page.css("a::attr(href)").getall():
        absolute = urljoin(CATEGORY_URL, href.split("#", 1)[0])
        if not LISTING_URL_RE.search(absolute):
            continue
        if absolute not in seen:
            seen.add(absolute)
            urls.append(absolute)
    return urls


def response_summary(requested_url: str, response) -> dict:
    history = []
    for item in response.history:
        history.append({"url": item.url, "status": item.status})
    return {
        "requested_url": requested_url,
        "final_url": response.url,
        "http_status": response.status,
        "redirect_chain": history,
        "content_type": header_value(response, "content-type"),
    }


def page_title(page) -> str | None:
    title = page.css("title::text").get()
    return " ".join(title.split()) if title else None


def clean_text(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def first_value(page, selectors: tuple[str, ...]) -> str | None:
    for selector in selectors:
        value = page.css(selector).get()
        cleaned = clean_text(value)
        if cleaned:
            return cleaned
    return None


def labelled_value(lines: list[str], labels: tuple[str, ...]) -> str | None:
    lowered_labels = tuple(label.casefold() for label in labels)
    for index, line in enumerate(lines):
        folded = line.casefold()
        for label in lowered_labels:
            if folded == label or folded.startswith(f"{label}:"):
                value = line.split(":", 1)[1].strip() if ":" in line else None
                if value:
                    return value
                if index + 1 < len(lines):
                    return lines[index + 1]
    return None


def extract_listing(page, requested_url: str, response) -> dict:
    body_text = page.css("body").text or ""
    lines = [clean_text(line) for line in body_text.splitlines()]
    lines = [line for line in lines if line]
    listing_id_match = re.search(r"-pr(\d+)(?:\.html)?/?$", response.url, re.IGNORECASE)
    return {
        **response_summary(requested_url, response),
        "listing_url": response.url,
        "listing_id": (listing_id_match.group(1) if listing_id_match else None),
        "listing_title": first_value(
            page,
            (
                "meta[property='og:title']::attr(content)",
                "h1::text",
            ),
        ),
        "asking_price": labelled_value(lines, ("Mức giá", "Giá")),
        "area": labelled_value(lines, ("Diện tích",)),
        "bedrooms": labelled_value(lines, ("Phòng ngủ",)),
        "bathrooms": labelled_value(lines, ("Phòng tắm", "Số toilet")),
        "district_or_area": labelled_value(lines, ("Quận", "Địa chỉ")),
        "project_name": labelled_value(lines, ("Dự án",)),
        "floor_or_tower": labelled_value(lines, ("Tầng", "Toà nhà", "Tòa nhà")),
        "legal_status": labelled_value(lines, ("Pháp lý",)),
        "furniture_status": labelled_value(lines, ("Nội thất",)),
        "house_orientation": labelled_value(lines, ("Hướng nhà",)),
        "balcony_orientation": labelled_value(lines, ("Hướng ban công",)),
        "location": None,
        "posting_date": labelled_value(lines, ("Ngày đăng", "Ngày cập nhật")),
        "_has_title": bool(page_title(page)),
        "_listing_id_match": bool(listing_id_match),
    }


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "test": "batdongsan_hanoi_apartment_sale_feasibility",
        "started_at_utc": utc_now(),
        "target_category_url": CATEGORY_URL,
        "access_mode": "ordinary_http_only",
        "privacy": {
            "phone_numbers_collected": False,
            "email_addresses_collected": False,
            "seller_identity_collected": False,
        },
        "robots_check": None,
        "category": None,
        "listing_urls_found": 0,
        "listing_details_fetched": 0,
        "blocking": None,
        "listings": [],
    }

    robots = Fetcher.get(
        ROBOTS_URL,
        headers={"User-Agent": USER_AGENT, "Accept": "text/plain,text/html"},
        impersonate=None,
        stealthy_headers=False,
        retries=0,
        timeout=30,
    )
    result["robots_check"] = response_summary(ROBOTS_URL, robots)

    time.sleep(3)
    category = Fetcher.get(
        CATEGORY_URL,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
        impersonate=None,
        stealthy_headers=False,
        retries=0,
        timeout=30,
    )
    category_class = classify(category)
    result["category"] = response_summary(CATEGORY_URL, category)
    result["category"]["page_title"] = (
        page_title(category) if category_class == "accessible_html" else None
    )

    if category_class != "accessible_html":
        result["blocking"] = {
            "url": category.url,
            "http_status": category.status,
            "classification": category_class,
        }
    else:
        listing_urls = discover_listing_urls(category)[:20]
        result["listing_urls_found"] = len(listing_urls)
        result["category"]["listing_links_present"] = bool(listing_urls)
        for index, listing_url in enumerate(listing_urls):
            if index:
                time.sleep(3)
            detail = Fetcher.get(
                listing_url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml",
                },
                impersonate=None,
                stealthy_headers=False,
                retries=0,
                timeout=30,
            )
            detail_class = classify(detail)
            if detail_class != "accessible_html":
                result["blocking"] = {
                    "url": detail.url,
                    "http_status": detail.status,
                    "classification": detail_class,
                }
                break
            result["listings"].append(extract_listing(detail, listing_url, detail))
            result["listing_details_fetched"] += 1

    result["finished_at_utc"] = utc_now()
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
