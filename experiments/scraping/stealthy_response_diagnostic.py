"""Inspect one authorized StealthyFetcher response and one controlled retry."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from scrapling.fetchers import StealthyFetcher

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "experiments" / "scraping" / "artifacts"
HTML_PATH = ARTIFACT_DIR / "stealthy_response.html"
SCREENSHOT_PATH = ARTIFACT_DIR / "stealthy_response.png"
RETRY_SCREENSHOT_PATH = ARTIFACT_DIR / "stealthy_response_retry.png"
CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"

SAFE_HEADER_NAMES = {
    "cache-control",
    "content-security-policy",
    "content-type",
    "date",
    "etag",
    "expires",
    "last-modified",
    "location",
    "referrer-policy",
    "server",
    "strict-transport-security",
    "x-cache",
    "x-content-type-options",
    "x-frame-options",
    "cf-mitigated",
    "cf-ray",
}
REDACTED_TEXT_PATTERNS = (
    (re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"), "[EMAIL REDACTED]"),
    (re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d){8,10}(?!\d)"), "[PHONE REDACTED]"),
)


def clean_text(value: str | None, limit: int = 4000) -> str:
    value = " ".join((value or "").split())
    for pattern, replacement in REDACTED_TEXT_PATTERNS:
        value = pattern.sub(replacement, value)
    return value[:limit]


def safe_url(value: str) -> str:
    parsed = urlsplit(value)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def selected_headers(headers) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in headers.items():
        normalized = str(key).lower()
        if normalized in SAFE_HEADER_NAMES:
            result[normalized] = str(value)
    return result


def meta_markers(html: str) -> dict:
    refresh = re.findall(
        r"<meta\b[^>]*http-equiv\s*=\s*['\"]?refresh['\"]?[^>]*>",
        html,
        flags=re.IGNORECASE,
    )
    js_redirect = bool(
        re.search(
            r"(?:location\.(?:href|replace|assign)|window\.location|top\.location)",
            html,
            flags=re.IGNORECASE,
        )
    )
    return {
        "meta_refresh_present": bool(refresh),
        "meta_refresh_markers": [clean_text(item, 1000) for item in refresh],
        "javascript_redirect_marker_present": js_redirect,
    }


def capture_browser_state(runtime: dict, screenshot_path: Path | None):
    def action(page) -> None:
        runtime["browser_final_url"] = page.url
        runtime["document_title"] = clean_text(page.title(), 500)
        body = page.locator("body")
        runtime["visible_body_text"] = clean_text(body.inner_text(), 4000)
        runtime["rendered_dom_html_length"] = len(page.content())
        runtime["anchor_count"] = page.locator("a").count()
        runtime["script_src_urls"] = [
            safe_url(value)
            for value in page.locator("script[src]").evaluate_all(
                "elements => elements.map(element => element.src)"
            )
        ]
        runtime["cookie_names"] = sorted(
            {cookie["name"] for cookie in page.context.cookies()}
        )
        if screenshot_path is not None:
            page.screenshot(path=str(screenshot_path), full_page=True)

    return action


def classify_page(raw_html: str, runtime: dict) -> tuple[str, list[str]]:
    haystack = "\n".join(
        [raw_html.casefold(), runtime.get("visible_body_text", "").casefold()]
    )
    evidence: list[str] = []
    if "just a moment" in haystack or "cf-chl-" in haystack:
        evidence.append("Cloudflare-style challenge marker: Just a moment/cf-chl-")
        return "challenge/interstitial", evidence
    if "verify you are human" in haystack or "captcha" in haystack:
        evidence.append("human-verification/CAPTCHA marker present")
        return "bot-detection page", evidence
    if "access denied" in haystack or "forbidden" in haystack:
        evidence.append("access-denied/forbidden marker present")
        return "access-denied page", evidence
    if runtime.get("anchor_count") == 0 and len(raw_html) < 2000:
        evidence.append("small response with zero anchors")
        return "empty/error shell", evidence
    if runtime.get("anchor_count", 0) > 0:
        evidence.append("anchors present in rendered DOM")
        return "normal page shell or content page", evidence
    return "something else", evidence


def perform_fetch(*, wait: int, network_idle: bool, screenshot_path: Path | None):
    runtime: dict = {}
    response = StealthyFetcher.fetch(
        CATEGORY_URL,
        headless=False,
        solve_cloudflare=True,
        real_chrome=False,
        google_search=False,
        network_idle=network_idle,
        load_dom=True,
        wait=wait,
        timeout=60_000,
        page_action=capture_browser_state(runtime, screenshot_path),
    )
    raw_html = (response.body or b"").decode("utf-8", errors="replace")
    runtime.setdefault("browser_final_url", response.url)
    runtime.setdefault(
        "document_title", clean_text(response.css("title::text").get(), 500)
    )
    runtime.setdefault("visible_body_text", "")
    runtime.setdefault("rendered_dom_html_length", 0)
    runtime.setdefault("anchor_count", 0)
    runtime.setdefault("script_src_urls", [])
    runtime.setdefault("cookie_names", [])
    classification, evidence = classify_page(raw_html, runtime)
    return response, raw_html, runtime, classification, evidence


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    response, raw_html, initial, classification, evidence = perform_fetch(
        wait=2_000,
        network_idle=False,
        screenshot_path=SCREENSHOT_PATH,
    )
    HTML_PATH.write_bytes(response.body or b"")

    retry_response, retry_html, retry, retry_classification, retry_evidence = (
        perform_fetch(
            wait=10_000,
            network_idle=True,
            screenshot_path=RETRY_SCREENSHOT_PATH,
        )
    )
    retry_lower = retry_html.casefold()
    retry_listing_urls = len(re.findall(r"-pr\d+(?:\.html)?/?", retry_lower))

    report = {
        "tested_at_utc": datetime.now(UTC).isoformat(),
        "category_url": CATEGORY_URL,
        "initial": {
            "final_browser_url": initial.get("browser_final_url", response.url),
            "http_status": response.status,
            "document_title": initial.get("document_title"),
            "raw_html_byte_length": len(response.body or b""),
            "rendered_dom_html_length": initial.get("rendered_dom_html_length", 0),
            "visible_body_text": initial.get("visible_body_text", ""),
            "anchor_count": initial.get("anchor_count", 0),
            "response_headers": selected_headers(response.headers),
            "cookie_names": initial.get("cookie_names", []),
            "script_src_urls": initial.get("script_src_urls", []),
            "redirect_markers": meta_markers(raw_html),
            "classification": classification,
            "classification_evidence": evidence,
        },
        "controlled_retry": {
            "configuration": {
                "headless": False,
                "network_idle": True,
                "load_dom": True,
                "wait_ms": 10_000,
                "timeout_ms": 60_000,
                "solve_cloudflare": True,
                "real_chrome": False,
                "proxy": False,
            },
            "final_browser_url": retry.get("browser_final_url", retry_response.url),
            "http_status": retry_response.status,
            "document_title": retry.get("document_title"),
            "raw_html_byte_length": len(retry_response.body or b""),
            "rendered_dom_html_length": retry.get("rendered_dom_html_length", 0),
            "visible_body_text": retry.get("visible_body_text", ""),
            "anchor_count": retry.get("anchor_count", 0),
            "listing_like_url_count": retry_listing_urls,
            "classification": retry_classification,
            "classification_evidence": retry_evidence,
            "response_headers": selected_headers(retry_response.headers),
            "cookie_names": retry.get("cookie_names", []),
            "script_src_urls": retry.get("script_src_urls", []),
            "redirect_markers": meta_markers(retry_html),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
