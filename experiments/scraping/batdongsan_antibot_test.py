"""One-page, five-card authorized Scrapling anti-bot feasibility test."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin

from scrapling.fetchers import StealthyFetcher

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = ROOT / "data" / "raw" / "batdongsan_antibot_test.json"
CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
LISTING_URL_RE = re.compile(r"-pr\d+(?:\.html)?/?$", re.IGNORECASE)
CHALLENGE_MARKERS = (
    "just a moment",
    "verify you are human",
    "captcha",
    "access denied",
    "cloudflare",
    "cf-chl-",
)


def clean(value: str | None) -> str | None:
    if not value:
        return None
    value = " ".join(value.split())
    return value or None


def card_for_link(link):
    current = link
    for _ in range(8):
        current = current.parent
        if current is None:
            return link
        classes = str(current.attrib.get("class", "")).casefold()
        if "card" in classes or "listing" in classes:
            return current
    return link.parent


def first_card_value(card, selectors: tuple[str, ...]) -> str | None:
    for selector in selectors:
        value = clean(card.css(selector).get())
        if value:
            return value
    return None


def labelled_value(text: str, labels: tuple[str, ...]) -> str | None:
    for line in (clean(line) for line in text.splitlines()):
        if not line:
            continue
        for label in labels:
            if line.casefold().startswith(label.casefold()):
                value = line.split(":", 1)[1].strip() if ":" in line else None
                if value:
                    return value
    return None


def extract_cards(page) -> list[dict]:
    seen: set[str] = set()
    records: list[dict] = []
    for link in page.css("a[href]"):
        href = link.attrib.get("href", "")
        absolute_url = urljoin(CATEGORY_URL, href.split("#", 1)[0])
        if not LISTING_URL_RE.search(absolute_url) or absolute_url in seen:
            continue
        seen.add(absolute_url)
        card = card_for_link(link)
        card_text = card.text or ""
        bedrooms = re.search(r"(\d+)\s*(?:phòng ngủ|PN)\b", card_text, re.I)
        records.append(
            {
                "title": first_card_value(
                    card,
                    (".re__card-title::text", "h3::text", "h2::text"),
                )
                or clean(link.text),
                "listing_url": absolute_url,
                "price": first_card_value(
                    card,
                    (".re__card-price::text", ".re__card-config-price::text"),
                )
                or labelled_value(card_text, ("Giá", "Mức giá")),
                "area": first_card_value(
                    card,
                    (".re__card-area::text", ".re__card-config-area::text"),
                )
                or labelled_value(card_text, ("Diện tích",)),
                "district_or_location": first_card_value(
                    card,
                    (".re__card-location::text", ".re__card-address::text"),
                )
                or labelled_value(card_text, ("Địa chỉ", "Quận")),
                "project": first_card_value(
                    card,
                    (".re__card-project::text", ".re__card-project-name::text"),
                )
                or labelled_value(card_text, ("Dự án",)),
                "bedrooms": bedrooms.group(1)
                if bedrooms
                else labelled_value(card_text, ("Phòng ngủ",)),
            }
        )
        if len(records) == 5:
            break
    return records


def main() -> None:
    page = StealthyFetcher.fetch(
        CATEGORY_URL,
        headless=False,
        solve_cloudflare=True,
        google_search=False,
        timeout=60_000,
        wait=2_000,
    )
    title = clean(page.css("title::text").get())
    body_nodes = page.css("body")
    body_text = ((body_nodes[0].text if body_nodes else "") or "").casefold()
    raw_body = page.body or b""
    raw_text = raw_body.decode("utf-8", errors="ignore")
    challenge = any(
        marker in body_text or marker in (title or "").casefold()
        for marker in CHALLENGE_MARKERS
    )
    links = extract_cards(page) if page.status < 400 and not challenge else []
    result = {
        "tested_at_utc": datetime.now(UTC).isoformat(),
        "category_url": CATEGORY_URL,
        "fetcher": "StealthyFetcher",
        "configuration": {
            "headless": False,
            "solve_cloudflare": True,
            "real_chrome": False,
            "proxy": False,
        },
        "final_url": page.url,
        "status": page.status,
        "title": title,
        "body_bytes": len(raw_body),
        "anchor_count": len(page.css("a[href]")),
        "listing_url_patterns_in_body": len(LISTING_URL_RE.findall(raw_text)),
        "challenge_observed": challenge,
        "listing_links_discovered": len(
            [
                a
                for a in page.css("a[href]")
                if LISTING_URL_RE.search(a.attrib.get("href", ""))
            ]
        )
        if not challenge
        else 0,
        "listings": links,
    }
    if links:
        OUTPUT_PATH.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
