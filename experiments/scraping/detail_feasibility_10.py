"""Bounded Batdongsan detail-page feasibility experiment.

This is deliberately not a production parser or crawler.  It replays the
working category artifact, visits at most ten detail URLs sequentially, and
persists only sanitized structural diagnostics.  HTML bodies, cookies,
contact details, and challenge tokens are never written.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

from lxml import html as lxml_html
from scrapling.fetchers import StealthyFetcher

ROOT = Path(__file__).resolve().parents[2]
CATEGORY_ARTIFACT = ROOT / "experiments" / "scraping" / "artifacts" / (
    "stealthy_response.html"
)
OUTPUT_PATH = ROOT / "data" / "raw" / "detail_feasibility_10.json"
CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
MAX_DETAIL_ATTEMPTS = 10
DELAY_SECONDS = 4
LISTING_URL_RE = re.compile(r"-pr(?P<id>\d+)(?:\.html)?/?(?:$|[?#])", re.I)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?(?:\d|\*)){7,12}(?!\d)")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
CHALLENGE_MARKERS = (
    "just a moment",
    "performing security verification",
    "verify you are human",
    "cf-chl-",
)
CHALLENGE_TITLES = {"batdongsan.com.vn", "just a moment..."}

FINAL_CONFIG = {
    "headless": False,
    "solve_cloudflare": True,
    "real_chrome": True,
    "google_search": True,
    "disable_resources": True,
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
    "capture_xhr": r"https://(?:www\.)?batdongsan\.com\.vn/.*",
}

FIELD_MARKERS = {
    "title": ("h1", "og:title"),
    "asking_price": ("mức giá", "giá bán", "giá"),
    "area": ("diện tích", "m²", "m2"),
    "bedrooms": ("phòng ngủ", "pn"),
    "bathrooms": ("phòng tắm", "nhà vệ sinh", "wc", "toilet"),
    "project": ("dự án", "project"),
    "district_location": ("quận", "huyện", "phường", "xã", "hà nội"),
    "floor": ("tầng", "floor"),
    "building_tower": ("tòa", "toà", "tòa nhà", "block", "tower"),
    "legal_status": ("pháp lý", "sổ hồng", "sổ đỏ", "hđmb"),
    "furniture_interior": ("nội thất", "đồ đạc", "furnished"),
    "house_orientation": ("hướng nhà", "hướng cửa"),
    "balcony_orientation": ("hướng ban công",),
    "description": ("mô tả", "giới thiệu", "description"),
    "posting_date": ("ngày đăng", "đăng tin", "published"),
    "listing_id": ("mã tin", "listing id", "property-id"),
    "coordinates": ("latitude", "longitude", "lat", "lng", "map"),
}


def clean(value: str | None, limit: int = 500) -> str | None:
    if not value:
        return None
    value = " ".join(value.split())
    value = PHONE_RE.sub("[CONTACT REDACTED]", value)
    value = EMAIL_RE.sub("[CONTACT REDACTED]", value)
    return value[:limit] or None


def safe_url(value: str | None) -> str | None:
    if not value:
        return None
    parsed = urlsplit(value)
    if "/cdn-cgi/challenge-platform/" in parsed.path:
        return None
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def response_header(response, name: str) -> str | None:
    wanted = name.casefold()
    for key, value in getattr(response, "headers", {}).items():
        if str(key).casefold() == wanted:
            return str(value)
    return None


def first_css(node, selector: str):
    matches = node.cssselect(selector)
    return matches[0] if matches else None


def node_text(node) -> str:
    return " ".join(node.text_content().split()) if node is not None else ""


def category_urls() -> list[dict[str, str | int | None]]:
    document = lxml_html.fromstring(CATEGORY_ARTIFACT.read_bytes())
    records: list[dict[str, str | int | None]] = []
    seen: set[str] = set()
    for rank, card in enumerate(
        document.cssselect("div.js__card.js__card-listing"), 1
    ):
        link = first_css(card, "a.js__product-link-for-product-id[href]")
        if link is None:
            continue
        listing_url = safe_url(urljoin(CATEGORY_URL, link.get("href", "")))
        match = LISTING_URL_RE.search(listing_url or "")
        if not listing_url or not match or listing_url in seen:
            continue
        seen.add(listing_url)
        title_node = first_css(card, ".js__card-title")
        records.append(
            {
                "listing_id": link.get("data-product-id") or match.group("id"),
                "url": listing_url,
                "category_rank": rank,
                "category_title": clean(node_text(title_node)),
            }
        )
        if len(records) >= MAX_DETAIL_ATTEMPTS:
            break
    return records


def json_ld_summary(document) -> dict:
    types: list[str] = []
    keys: set[str] = set()
    script_count = 0
    for script in document.xpath("//script[@type='application/ld+json']"):
        script_count += 1
        raw = script.text_content().strip()
        try:
            parsed = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            continue
        values = parsed if isinstance(parsed, list) else [parsed]
        for item in values:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("@type"), str):
                types.append(item["@type"])
            keys.update(str(key) for key in item)
    return {
        "script_count": script_count,
        "types": sorted(set(types)),
        "top_level_keys": sorted(keys)[:50],
    }


def embedded_state_summary(document, html_text: str) -> dict:
    scripts = [node.text_content() for node in document.xpath("//script")]
    combined = " ".join(scripts)
    groups = {
        "price": r"price|gia",
        "area": r"area|dien.?tich",
        "project": r"project|du.?an",
        "coordinates": r"latitude|longitude|lat|lng",
        "listing_id": r"listing.?id|product.?id",
        "date": r"published|updated|created|ngay.?dang",
    }
    matched = [
        name for name, pattern in groups.items() if re.search(pattern, combined, re.I)
    ]
    return {
        "script_count": len(scripts),
        "matched_key_groups": matched,
        "html_json_markers": bool(
            re.search(r"__NEXT_DATA__|application/json|hydration", html_text, re.I)
        ),
    }


def extract_coordinates(html_text: str) -> list[dict[str, float]]:
    pairs: list[dict[str, float]] = []
    pattern = re.compile(
        r"(?:lat(?:itude)?\s*[=:]\s*|q=)\s*(-?\d{1,3}(?:\.\d+)?)\s*[,;]\s*"
        r"(?:lng|lon|longitude)?\s*[=:]?\s*(-?\d{1,3}(?:\.\d+)?)",
        re.I,
    )
    for match in pattern.finditer(html_text):
        latitude, longitude = map(float, match.groups())
        if -90 <= latitude <= 90 and -180 <= longitude <= 180:
            pairs.append({"latitude": latitude, "longitude": longitude})
    return pairs[:5]


def field_presence(
    text: str, document, listing_id: str, challenge: bool
) -> dict[str, bool]:
    if challenge:
        return {field: False for field in FIELD_MARKERS}
    folded = text.casefold()
    result = {
        field: any(marker.casefold() in folded for marker in markers)
        for field, markers in FIELD_MARKERS.items()
    }
    result["title"] = bool(
        document is not None
        and (
            first_css(document, "h1") is not None
            or first_css(document, 'meta[property="og:title"]') is not None
        )
    )
    result["listing_id"] = bool(re.search(rf"\b{re.escape(listing_id)}\b", text))
    return result


def multi_unit_signal(text: str, challenge: bool) -> tuple[bool, list[str]]:
    if challenge:
        return False, []
    folded = text.casefold()
    evidence: list[str] = []
    if "quỹ căn" in folded:
        evidence.append("quỹ căn")
    if "danh sách căn" in folded:
        evidence.append("danh sách căn")
    configurations = re.findall(r"\b(?:studio|[1-5]\s*pn(?:\s*\+\s*\d+)?)\b", folded)
    if len(set(configurations)) >= 2:
        evidence.append("multiple bedroom configurations")
    prices = re.findall(r"\d+(?:[.,]\d+)?\s*(?:tỷ|ty|triệu)", folded)
    areas = re.findall(r"\d+(?:[.,]\d+)?\s*m(?:2|²)", folded)
    if len(set(prices)) >= 2 and len(set(areas)) >= 2:
        evidence.append("multiple price-area mentions")
    return bool(evidence), evidence


def useful_xhr_summary(response) -> tuple[list[dict], bool]:
    rows: list[dict] = []
    useful = False
    for xhr in getattr(response, "captured_xhr", []) or []:
        url = safe_url(getattr(xhr, "url", None))
        if not url:
            continue
        body = getattr(xhr, "body", b"") or b""
        content_type = response_header(xhr, "content-type")
        body_text = body.decode("utf-8", errors="ignore")[:50_000]
        path = urlsplit(url).path.casefold()
        is_detail_data_endpoint = not any(
            marker in path
            for marker in (
                "/systems/account/",
                "recommendation",
                "/cdn-cgi/",
            )
        )
        is_useful = bool(
            is_detail_data_endpoint
            and content_type
            and "json" in content_type.casefold()
            and re.search(
                r"price|area|project|listing|product|bedroom", body_text, re.I
            )
        )
        useful = useful or is_useful
        rows.append(
            {
                "url": url,
                "status": getattr(xhr, "status", None),
                "content_type": content_type,
                "body_bytes": len(body),
                "useful_listing_data": is_useful,
            }
        )
    return rows[:50], useful


def inspect_response(
    record: dict, response, runtime: dict, error: Exception | None = None
) -> dict:
    if error is not None:
        return {
            "attempted": True,
            "listing_id": record["listing_id"],
            "url": record["url"],
            "category_rank": record["category_rank"],
            "error_type": type(error).__name__,
            "error": clean(str(error), 300),
            "challenge_detected": False,
            "normal_detail_dom": False,
            "visible_fields": [],
            "multi_unit_listing": False,
        }
    body = runtime.get("rendered_html", "")
    if not body:
        body = (getattr(response, "body", b"") or b"").decode("utf-8", errors="replace")
    document = lxml_html.fromstring(body) if body.strip() else None
    text = node_text(document)
    title_node = first_css(document, "h1") if document is not None else None
    title = clean(node_text(title_node))
    if not title and document is not None:
        og_title = first_css(document, 'meta[property="og:title"]')
        title = clean(og_title.get("content") if og_title is not None else None)
    title = title or clean(runtime.get("document_title"))
    folded = f"{title or ''} {text}".casefold()
    challenge_marker = any(marker in folded for marker in CHALLENGE_MARKERS)
    generic_title = (title or "").strip().casefold() in CHALLENGE_TITLES
    challenge_header = response_header(response, "cf-mitigated") == "challenge"
    challenge = challenge_marker or generic_title
    normal_dom = bool(
        document is not None
        and title
        and not generic_title
        and not challenge_marker
        and bool(re.search(rf"\b{re.escape(record['listing_id'])}\b", body))
    )
    xhr_rows, useful_xhr = useful_xhr_summary(response)
    presence = field_presence(
        text, document, record["listing_id"], challenge or not normal_dom
    )
    multi_unit, evidence = multi_unit_signal(text, challenge or not normal_dom)
    return {
        "attempted": True,
        "listing_id": record["listing_id"],
        "url": record["url"],
        "category_rank": record["category_rank"],
        "final_title": title,
        "final_url": safe_url(
            runtime.get("browser_final_url") or getattr(response, "url", None)
        ),
        "challenge_detected": challenge,
        "cf_mitigated_header": challenge_header,
        "normal_detail_dom": normal_dom,
        "http_status": getattr(response, "status", None),
        "html_dom_length": len(body.encode("utf-8")),
        "json_ld": (
            json_ld_summary(document) if document is not None else {"script_count": 0}
        ),
        "embedded_json_state": (
            embedded_state_summary(document, body)
            if document is not None
            else {"script_count": 0}
        ),
        "xhr": xhr_rows,
        "useful_xhr_api": useful_xhr,
        "visible_fields": [field for field, present in presence.items() if present],
        "field_presence": presence,
        "coordinates": extract_coordinates(body) if normal_dom else [],
        "multi_unit_listing": multi_unit,
        "multi_unit_evidence": evidence,
    }


def main() -> None:
    if not CATEGORY_ARTIFACT.exists():
        raise FileNotFoundError(f"Missing category artifact: {CATEGORY_ARTIFACT}")
    records = category_urls()
    results: list[dict] = []
    started = datetime.now(UTC)
    for index, record in enumerate(records[:MAX_DETAIL_ATTEMPTS]):
        if index:
            time.sleep(DELAY_SECONDS)
        runtime: dict = {}

        def capture(page, state=runtime) -> None:
            state["browser_final_url"] = page.url
            state["document_title"] = page.title()
            state["rendered_html"] = page.content()

        try:
            response = StealthyFetcher.fetch(
                str(record["url"]), page_action=capture, **FINAL_CONFIG
            )
            results.append(inspect_response(record, response, runtime))
        except Exception as error:  # browser/runtime errors are part of feasibility
            results.append(inspect_response(record, None, runtime, error))
    finished = datetime.now(UTC)
    successful = sum(item.get("normal_detail_dom", False) for item in results)
    challenged = sum(item.get("challenge_detected", False) for item in results)
    failures = len(results) - successful - challenged
    payload = {
        "experiment": "batdongsan_detail_feasibility_10",
        "tested_at_utc": finished.isoformat(),
        "category_url": CATEGORY_URL,
        "category_artifact": str(CATEGORY_ARTIFACT),
        "fetcher": "StealthyFetcher",
        "configuration": FINAL_CONFIG,
        "delay_seconds": DELAY_SECONDS,
        "max_detail_attempts": MAX_DETAIL_ATTEMPTS,
        "planned_urls": len(records),
        "attempted_urls": len(results),
        "successful_detail_pages": successful,
        "challenged_or_blocked": challenged,
        "other_failures": failures,
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "listings": results,
        "status_counts": dict(
            Counter(str(item.get("http_status")) for item in results)
        ),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "attempted_urls": payload["attempted_urls"],
        "successful_detail_pages": successful,
        "challenged_or_blocked": challenged,
        "other_failures": failures,
        "output": str(OUTPUT_PATH),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
