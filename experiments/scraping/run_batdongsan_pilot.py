"""Bounded Batdongsan data-quality pilot.

This is a manual-only experiment. It uses one warm browser context, keeps the
request sequence small, and persists only contact-redacted primary HTML before
running the deterministic parser.
"""

# Experiment imports below intentionally follow sys.path bootstrap.
# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, unquote, urljoin, urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from avm.parsing.batdongsan import BatdongsanDetailParser  # noqa: E402
from avm.acquisition.pilot_checkpoint import (  # noqa: E402
    CheckpointValidationError,
    PilotCheckpoint,
    load_checkpoint,
    write_checkpoint,
)
from avm.acquisition.process_tree import terminate_process_tree  # noqa: E402
from avm.acquisition.single_instance import (  # noqa: E402
    InstanceAlreadyRunningError,
    SingleInstanceLock,
    _pid_is_running,
)

CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
LISTING_URL_RE = re.compile(r"-pr(?P<id>\d+)(?:$|[/?#])", re.IGNORECASE)
LOCAL_CHALLENGE_MARKERS = (
    "just a moment",
    "performing security verification",
    "cf-mitigated",
    "captcha",
    "challenge-platform",
    "chờ một chút",
    "đang thực hiện xác minh bảo mật",
)

DETAIL_CHALLENGE_MARKERS = (
    "just a moment",
    "performing security verification",
    "verify you are human",
    "cf-chl-",
)

DRIVER_LIFECYCLE_MARKERS = (
    "no running event loop",
    "event loop is closed",
    "connection closed while reading from the driver",
)


VISIBLE_CATEGORY_CHALLENGE_MARKERS = (
    "just a moment",
    "performing security verification",
    "verify you are human",
    "checking your browser",
    "enable javascript and cookies to continue",
    "captcha",
    "chờ một chút",
    "đang thực hiện xác minh bảo mật",
    "xác minh bạn là con người",
    "vui lòng bật javascript",
    "chá» má»™t chÃºt",
    "Ä‘ang thá»±c hiá»‡n xÃ¡c minh báº£o máº­t",
)
VISIBLE_CATEGORY_ACCESS_DENIED_MARKERS = (
    "access denied",
    "forbidden",
    "request blocked",
    "you don't have permission",
    "you do not have permission",
    "truy cập bị từ chối",
    "không được phép truy cập",
    "yêu cầu bị từ chối",
    "bị chặn truy cập",
)
EXPLICIT_CATEGORY_CHALLENGE_IDS = {
    "challenge-form",
    "challenge-stage",
    "cf-challenge",
    "cf-turnstile",
}
EXPLICIT_CATEGORY_CHALLENGE_CLASSES = {
    "challenge-form",
    "challenge-stage",
    "cf-challenge",
    "cf-turnstile",
}
CATEGORY_CLASSIFICATIONS = {
    "VALID",
    "VALID_WITH_CHALLENGE_METADATA",
    "VALID_WITH_HTTP_WARNING",
    "BLOCKED",
    "INVALID",
}
_URL_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s().-]*\d){8,11}(?!\d)")
_URL_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")


def _live_dependencies():
    """Import browser-only modules only inside the worker/network path."""

    from detail_same_session_probe import capture_state
    from revalidate_detail_parser import persist_immutable, replayable_primary_html
    from scrapling.fetchers import StealthySession

    return StealthySession, capture_state, replayable_primary_html, persist_immutable


OUTPUT_PATH = ROOT / "data" / "raw" / "batdongsan_pilot_100.json"
REPORT_PATH = ROOT / "data" / "quality" / "batdongsan_pilot_100_report.json"
CATEGORY_VALIDATION_PATH = (
    ROOT / "data" / "quality" / "batdongsan_pilot_category_validation.json"
)
PREFLIGHT_PATH = ROOT / "data" / "quality" / "batdongsan_pilot_preflight.json"
LOCK_PATH = ROOT / "data" / "metadata" / "batdongsan_pilot.lock"
CHECKPOINT_PATH = ROOT / "data" / "quality" / "batdongsan_pilot_100_checkpoint.json"
WORKER_TOKEN_ENV = "AVM_BATDONGSAN_PILOT_WORKER_TOKEN"
CONTROLLER_PID_ENV = "AVM_BATDONGSAN_PILOT_CONTROLLER_PID"
MAX_UNIQUE_IDS = 100
MAX_CATEGORY_PAGES = 4
MAX_DETAIL_ATTEMPTS = 100
DELAY_SECONDS = 4
MAX_CATEGORY_RETRIES = 1
CATEGORY_HARD_TIMEOUT_SECONDS = 120.0
WATCHDOG_POLL_SECONDS = 0.5
MAX_DRIVER_RECOVERIES = 1
NAVIGATION_TIMEOUT_MS = 60_000
DOM_SELECTOR_TIMEOUT_MS = 10_000
CATEGORY_SELECTOR = "div.js__card.js__card-listing"
PILOT_SESSION_CONFIG = {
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


def unique_preflight_path() -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return PREFLIGHT_PATH.with_name(
        f"{PREFLIGHT_PATH.stem}_{timestamp}_{uuid.uuid4().hex[:12]}"
        f"{PREFLIGHT_PATH.suffix}"
    )

FIELD_NAMES = (
    "title",
    "asking_price_vnd",
    "area_m2",
    "bedrooms",
    "bathrooms",
    "project",
    "district",
    "ward",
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


def clean(value: object, limit: int = 500) -> str:
    return " ".join(str(value or "").split())[:limit]


def safe_url(value: object) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if not parsed.scheme:
        raw = urljoin("https://batdongsan.com.vn", raw)
        parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or parsed.netloc.casefold() not in {
        "batdongsan.com.vn",
        "www.batdongsan.com.vn",
    }:
        return ""
    # Some listing slugs repeat a seller's contact number or email. Strip those
    # from the path before the URL is persisted, logged, or used for navigation.
    decoded_path = unquote(parsed.path)
    decoded_path = _URL_EMAIL_RE.sub("", decoded_path)
    decoded_path = _URL_PHONE_RE.sub("", decoded_path)
    decoded_path = re.sub(r"-{2,}", "-", decoded_path)
    decoded_path = re.sub(r"/{2,}", "/", decoded_path)
    safe_path = quote(decoded_path.rstrip("-"), safe="/:@!$&'()*+,;=-._~")
    return parsed._replace(path=safe_path, params="", query="", fragment="").geturl()


def redact_contact_text(value: object) -> str:
    """Remove contact-like values from diagnostics before they are persisted."""

    text = str(value or "")
    text = _URL_EMAIL_RE.sub("[CONTACT REDACTED]", text)
    return _URL_PHONE_RE.sub("[CONTACT REDACTED]", text)


def category_records(html_text: str) -> list[dict]:
    from lxml import html as lxml_html

    if not html_text.strip():
        return []
    document = lxml_html.fromstring(html_text)
    output: list[dict] = []
    seen: set[str] = set()
    for rank, link in enumerate(document.cssselect("a[href]"), 1):
        url = safe_url(link.get("href"))
        if url and not url.startswith("http"):
            url = safe_url(f"https://batdongsan.com.vn{url}")
        match = LISTING_URL_RE.search(url or "")
        if not match or not url or url in seen:
            continue
        seen.add(url)
        output.append({"listing_id": match.group("id"), "url": url, "rank": rank})
    return output


def is_challenge(runtime: dict) -> bool:
    value = (
        f"{runtime.get('document_title', '')} {runtime.get('rendered_html', '')}"
    ).casefold()
    return any(marker in value for marker in DETAIL_CHALLENGE_MARKERS)


def detail_dom_is_primary(runtime: dict, listing_id: str) -> bool:
    html = str(runtime.get("rendered_html") or "")
    if listing_id not in html or not html.strip():
        return False
    try:
        from lxml import html as lxml_html

        document = lxml_html.fromstring(html)
    except (TypeError, ValueError):
        return False
    return bool(document.cssselect(".re__pr-container"))


def driver_is_healthy(session: object) -> bool:
    """Check browser handles without issuing a network request."""

    is_alive = getattr(session, "_is_alive", None)
    if is_alive is False:
        return False
    browser = getattr(session, "browser", None)
    if browser is not None:
        is_connected = getattr(browser, "is_connected", None)
        if callable(is_connected):
            try:
                if not is_connected():
                    return False
            except Exception:
                return False
    context = getattr(session, "context", None)
    if is_alive is True and context is None:
        return False
    if context is not None:
        try:
            _ = context.pages
        except Exception:
            return False
    return True


def restart_dead_driver(session: object) -> bool:
    """Restart one dead session in place; callers enforce the retry bound."""

    if driver_is_healthy(session):
        return False
    try:
        close = getattr(session, "close", None)
        if callable(close):
            close()
        start = getattr(session, "start", None)
        if not callable(start):
            return False
        start()
    except Exception:
        return False
    return driver_is_healthy(session)


def is_driver_lifecycle_error(error: BaseException) -> bool:
    """Identify sync-browser bridge failures that invalidate the session."""

    text = f"{type(error).__name__}: {error}".casefold()
    return any(marker in text for marker in DRIVER_LIFECYCLE_MARKERS)


def record_payload(record: object) -> dict:
    """Return a JSON-stable semantic record for checkpoints and replay."""

    payload = asdict(record)
    for field in ("multi_unit_evidence", "parser_warnings"):
        if field in payload:
            payload[field] = list(payload[field])
    return payload


def _selected_response_headers(response: object) -> dict[str, str]:
    """Return only non-sensitive metadata needed by category classification."""

    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "items"):
        return {}
    selected: dict[str, str] = {}
    for key, value in headers.items():
        if str(key).casefold() == "cf-mitigated":
            selected["cf-mitigated"] = str(value)
    return selected


def _response_body_text(response: object) -> str:
    """Return a final Scrapling response body as text without assuming bytes."""

    body = getattr(response, "body", b"")
    if isinstance(body, bytes):
        return body.decode("utf-8", errors="replace")
    if isinstance(body, bytearray):
        return bytes(body).decode("utf-8", errors="replace")
    return str(body or "")


def _response_title(response: object, html: str) -> str:
    """Read the title from the final response, with a safe HTML fallback."""

    try:
        title = response.css("title::text").get()
    except (AttributeError, TypeError, ValueError):
        title = None
    if title:
        return clean(title)
    try:
        from lxml import html as lxml_html

        document = lxml_html.fromstring(html) if html.strip() else None
        title_nodes = document.xpath("//title/text()") if document is not None else []
        return clean(title_nodes[0]) if title_nodes else ""
    except (TypeError, ValueError):
        return ""


def category_runtime_from_response(response: object) -> dict:
    """Build category runtime state from Scrapling's final rendered response.

    Category pages deliberately use the response DOM after Scrapling's normal
    wait period. Detail pages still use ``capture_state`` because their parser
    requires the primary-container isolation performed by that callback.
    """

    rendered_html = _response_body_text(response)
    return {
        "rendered_html": rendered_html,
        "document_title": _response_title(response, rendered_html),
        "browser_final_url": str(getattr(response, "url", "") or ""),
        "response_headers": _selected_response_headers(response),
    }


def fetch_category_response(
    session: object, url: str, *, disable_resources: bool = False
) -> tuple[object, dict]:
    """Fetch a category page using the final Scrapling response DOM."""

    fetch_kwargs = {"google_search": True}
    if disable_resources:
        fetch_kwargs["disable_resources"] = True
    response = session.fetch(url, **fetch_kwargs)
    return response, category_runtime_from_response(response)


def warm_detail_session(
    session: object, capture_state: object
) -> tuple[object, dict]:
    """Prime the Scrapling page pool with the validated category fetch flow."""

    category_runtime: dict = {}
    response = session.fetch(
        CATEGORY_URL,
        google_search=True,
        page_action=capture_state(category_runtime),
        wait=0,
    )
    return response, category_runtime


def _document_response_summary(response: object) -> dict[str, object]:
    return {
        "status": getattr(response, "status", None),
        "url": str(getattr(response, "url", "") or ""),
        "cf_mitigated": _selected_response_headers(response).get("cf-mitigated"),
    }


def fetch_category_direct_response(
    session: object, url: str
) -> tuple[object, dict]:
    """Navigate a category page without waiting for its full load event."""

    context = getattr(session, "context", None)
    if context is None:
        raise RuntimeError(
            "StealthySession context is unavailable for direct navigation"
        )
    page = context.new_page()
    document_responses: list[dict[str, object]] = []

    def on_response(response: object) -> None:
        request = getattr(response, "request", None)
        is_navigation_request = getattr(request, "is_navigation_request", None)
        if request is None or not callable(is_navigation_request):
            return
        try:
            is_main_document = (
                getattr(request, "resource_type", None) == "document"
                and is_navigation_request()
                and request.frame == page.main_frame
            )
        except (AttributeError, RuntimeError):
            return
        if is_main_document:
            document_responses.append(_document_response_summary(response))

    try:
        on_response_method = getattr(page, "on", None)
        if callable(on_response_method):
            on_response_method("response", on_response)
        navigation_response = page.goto(
            url,
            referer="https://www.google.com/",
            wait_until="domcontentloaded",
            timeout=NAVIGATION_TIMEOUT_MS,
        )
        selector_error: str | None = None
        try:
            locator = page.locator(CATEGORY_SELECTOR)
            locator.first.wait_for(
                state="attached", timeout=DOM_SELECTOR_TIMEOUT_MS
            )
        except Exception as error:
            selector_error = type(error).__name__
        html_value, title_value = _stable_category_document(page)
        html = (
            html_value.decode("utf-8", errors="replace")
            if isinstance(html_value, bytes)
            else str(html_value or "")
        )
        runtime = {
            "rendered_html": html,
            "document_title": " ".join(str(title_value or "").split()),
            "browser_final_url": str(getattr(page, "url", "") or ""),
            "response_headers": _selected_response_headers(navigation_response),
            "selector_error": selector_error,
            "goto_response": _document_response_summary(navigation_response),
            "main_document_responses": document_responses,
            "latest_main_document_response": document_responses[-1]
            if document_responses
            else None,
        }
        response = SimpleNamespace(
            status=getattr(navigation_response, "status", None),
            headers=runtime["response_headers"],
            url=runtime["browser_final_url"],
        )
        return response, runtime
    finally:
        close = getattr(page, "close", None)
        if callable(close):
            close()


def _stable_category_document(page: object) -> tuple[str | bytes, str]:
    """Retry a brief in-page navigation race without a second HTTP request."""

    for attempt in range(3):
        try:
            return page.content(), page.title()
        except Exception as error:
            if (
                "navigating and changing the content" not in str(error).casefold()
                or attempt == 2
            ):
                raise
            page.wait_for_timeout(500)
    raise AssertionError("unreachable")


def close_category_pages(session: object) -> None:
    """Discard completed tabs before a subsequent navigation."""

    close_pages = getattr(session, "close_pages", None)
    if callable(close_pages):
        try:
            close_pages()
        except Exception:
            pass


def _visible_category_state(html: str) -> tuple[str, bool, int, int]:
    """Return visible text, visible challenge state, card count, and card URLs."""

    from lxml import etree, html as lxml_html

    if not html.strip():
        return "", False, 0, 0
    try:
        document = lxml_html.fromstring(html)
    except (etree.ParserError, TypeError, ValueError):
        return "", False, 0, 0

    for node in document.xpath("//script|//style|//noscript|//template"):
        parent = node.getparent()
        if parent is not None:
            parent.remove(node)

    def is_hidden(node) -> bool:
        current = node
        while current is not None:
            if current.get("hidden") is not None:
                return True
            if str(current.get("aria-hidden") or "").casefold() == "true":
                return True
            style = str(current.get("style") or "").replace(" ", "").casefold()
            if "display:none" in style or "visibility:hidden" in style:
                return True
            current = current.getparent()
        return False

    def is_explicit_challenge_node(node) -> bool:
        node_id = str(node.get("id") or "").casefold()
        class_tokens = set(str(node.get("class") or "").casefold().split())
        if node_id in EXPLICIT_CATEGORY_CHALLENGE_IDS:
            return True
        if class_tokens & EXPLICIT_CATEGORY_CHALLENGE_CLASSES:
            return True
        node_tag = str(node.tag or "").casefold()
        if node_tag == "iframe" and "challenge-platform" in str(
            node.get("src") or ""
        ).casefold():
            return True
        return node_tag == "form" and any(
            marker in str(node.get("action") or "").casefold()
            for marker in ("challenge-platform", "challenge-form")
        )

    challenge_nodes = [
        node for node in document.iter() if is_explicit_challenge_node(node)
    ]
    visible_challenge_node = any(not is_hidden(node) for node in challenge_nodes)

    for node in list(document.iter()):
        if node is document or not is_hidden(node):
            continue
        parent = node.getparent()
        if parent is not None:
            parent.remove(node)

    visible_text = " ".join(document.text_content().split()).casefold()
    visible_challenge_text = any(
        marker in visible_text for marker in VISIBLE_CATEGORY_CHALLENGE_MARKERS
    )
    cards = document.cssselect("div.js__card.js__card-listing")
    card_urls = sum(
        any(
            "-pr" in str(link.get("href") or "").casefold()
            for link in card.cssselect("a[href]")
        )
        for card in cards
    )
    return (
        visible_text,
        visible_challenge_node or visible_challenge_text,
        len(cards),
        card_urls,
    )


def _category_metadata_present(
    html: str, response_headers: dict[str, str] | None
) -> bool:
    raw = html.casefold()
    if any(
        marker in raw
        for marker in (
            "cf-mitigated",
            "challenge-platform",
            "cf-chl-",
            "/cdn-cgi/challenge-platform/",
        )
    ):
        return True
    return any(
        str(value).casefold() == "challenge"
        for key, value in (response_headers or {}).items()
        if str(key).casefold() == "cf-mitigated"
    )


def classify_category_response(
    runtime: dict,
    found: list[dict],
    status: int | None,
    response_headers: dict[str, str] | None = None,
) -> str:
    """Classify the final rendered category state without trusting stale metadata."""

    html = str(runtime.get("rendered_html") or "")
    title = str(runtime.get("document_title") or "").strip()
    visible_text, visible_blocking, card_count, card_url_count = (
        _visible_category_state(html)
    )
    title_blocking = any(
        marker in title.casefold() for marker in VISIBLE_CATEGORY_CHALLENGE_MARKERS
    )
    visible_blocking = visible_blocking or title_blocking
    access_denied = any(
        marker in visible_text for marker in VISIBLE_CATEGORY_ACCESS_DENIED_MARKERS
    ) or any(
        marker in title.casefold()
        for marker in VISIBLE_CATEGORY_ACCESS_DENIED_MARKERS
    )
    headers = (
        response_headers
        if response_headers is not None
        else runtime.get("response_headers")
    )
    metadata_present = _category_metadata_present(html, headers)
    runtime["category_classification"] = {
        "challenge_metadata_present": metadata_present,
        "visible_blocking_challenge": visible_blocking,
        "visible_access_denied": access_denied,
        "card_count": card_count,
        "card_listing_urls": card_url_count,
        "title": title,
    }
    content_valid = (
        bool(title)
        and len(title) >= 10
        and len(html) >= 10_000
        and len(found) >= 1
        and card_count >= 1
        and card_url_count >= 1
    )

    if status == 429 or visible_blocking or access_denied:
        return "BLOCKED"
    if status == 403:
        if content_valid:
            runtime["category_classification"]["http_status_warning"] = True
            return "VALID_WITH_HTTP_WARNING"
        return "BLOCKED"
    if status is None or status >= 400 or not content_valid:
        return "INVALID"
    runtime["category_classification"]["http_status_warning"] = False
    if metadata_present:
        return "VALID_WITH_CHALLENGE_METADATA"
    return "VALID"


def category_is_healthy(
    runtime: dict,
    found: list[dict],
    status: int,
    response_headers: dict[str, str] | None = None,
) -> bool:
    result = classify_category_response(runtime, found, status, response_headers)
    runtime["category_classification_result"] = result
    return result in {
        "VALID",
        "VALID_WITH_CHALLENGE_METADATA",
        "VALID_WITH_HTTP_WARNING",
    }


def warmup_category_is_ready(runtime: dict, healthy: bool) -> bool:
    """Accept warm-up DOM unless the category has a visible access block."""

    state = runtime.get("category_classification") or {}
    visible_blocking = bool(state.get("visible_blocking_challenge"))
    visible_access_denied = bool(state.get("visible_access_denied"))
    return healthy and not (visible_blocking or visible_access_denied)


def category_url(page: int) -> str:
    return CATEGORY_URL if page == 1 else CATEGORY_URL.rstrip("/") + f"/p{page}"


def safe_path(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _price_quality(record: dict) -> str:
    price = record.get("asking_price_vnd")
    text = str(record.get("price_text") or "")
    warnings = set(record.get("parser_warnings") or ())
    if price and price > 0 and "unit_or_missing_total_price" not in warnings:
        return "clearly_usable"
    if text or "unit_or_missing_total_price" in warnings:
        return "questionable"
    return "unusable"


def _sanity_flags(record: dict) -> list[str]:
    flags: list[str] = []
    price, area = record.get("asking_price_vnd"), record.get("area_m2")
    if price and area:
        per_m2 = price / area
        if per_m2 < 5_000_000 or per_m2 > 500_000_000:
            flags.append("suspicious_price_per_m2")
    if record.get("posting_date") and not re.match(
        r"^(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})$", str(record["posting_date"])
    ):
        flags.append("malformed_date")
    for field, low, high in (
        ("area_m2", 0, 1000),
        ("bedrooms", 0, 10),
        ("bathrooms", 0, 10),
    ):
        value = record.get(field)
        if value is not None and not low < value <= high:
            flags.append(f"implausible_{field}")
    if record.get("latitude") is not None and record.get("longitude") is not None:
        lat, lon = record["latitude"], record["longitude"]
        if not (20.5 <= lat <= 21.5 and 105.3 <= lon <= 106.3):
            flags.append("coordinates_outside_hanoi_plausibility_box")
    return flags


def _duplicate_report(records: list[dict], category_observations: list[dict]) -> dict:
    by_signature: defaultdict[tuple, list[str]] = defaultdict(list)
    for record in records:
        signature = (
            (record.get("title") or "").casefold().strip(),
            (record.get("project") or "").casefold().strip(),
            record.get("asking_price_vnd"),
            record.get("area_m2"),
            record.get("bedrooms"),
        )
        if signature[0]:
            by_signature[signature].append(record["listing_id"])
    groups = [ids for ids in by_signature.values() if len(ids) > 1]
    observed_ids = [item["listing_id"] for item in category_observations]
    repeated = {
        item: count for item, count in Counter(observed_ids).items() if count > 1
    }
    multi = [r["listing_id"] for r in records if r.get("multi_unit_listing") is True]
    return {
        "exact_duplicate_listing_ids": repeated,
        "probable_repost_groups": groups,
        "inventory_multi_unit_listing_ids": multi,
        "note": "Signals are reported only; records are not deleted.",
    }


def _stats(values: list[float]) -> dict:
    if not values:
        return {
            key: None
            for key in ("min", "p10", "p25", "median", "mean", "p75", "p90", "max")
        }
    values = sorted(values)

    def percentile(p: float) -> float:
        index = (len(values) - 1) * p
        lower, upper = int(index), min(int(index) + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (index - lower)

    return {
        "min": values[0],
        "p10": percentile(0.10),
        "p25": percentile(0.25),
        "median": percentile(0.50),
        "mean": sum(values) / len(values),
        "p75": percentile(0.75),
        "p90": percentile(0.90),
        "max": values[-1],
    }


def build_report(
    payload: dict, records: list[dict], category_observations: list[dict]
) -> dict:
    warning_counts = Counter(w for r in records for w in r.get("parser_warnings", ()))
    field = {
        name: {
            "present": sum(r.get(name) is not None for r in records),
            "parsed": len(records),
        }
        for name in FIELD_NAMES
    }
    for item in field.values():
        item["percentage"] = (
            round(100 * item["present"] / item["parsed"], 2) if item["parsed"] else 0
        )
    quality_flags = Counter(flag for r in records for flag in _sanity_flags(r))
    price_quality = Counter(_price_quality(r) for r in records)
    by_location = Counter(r.get("district") or "UNKNOWN" for r in records)
    bedrooms = Counter(
        str(r.get("bedrooms") if r.get("bedrooms") is not None else "UNKNOWN")
        for r in records
    )
    bathrooms = Counter(
        str(r.get("bathrooms") if r.get("bathrooms") is not None else "UNKNOWN")
        for r in records
    )
    prices = [r["asking_price_vnd"] for r in records if r.get("asking_price_vnd")]
    areas = [r["area_m2"] for r in records if r.get("area_m2")]
    ppm2 = [
        r["asking_price_vnd"] / r["area_m2"]
        for r in records
        if r.get("asking_price_vnd") and r.get("area_m2")
    ]
    multi = Counter(
        "uncertain"
        if r.get("multi_unit_listing") is None
        else str(r["multi_unit_listing"]).lower()
        for r in records
    )
    return {
        "experiment": "batdongsan_bounded_quality_pilot_100",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "limits": {
            "max_unique_listing_ids": MAX_UNIQUE_IDS,
            "max_category_pages": MAX_CATEGORY_PAGES,
            "max_detail_attempts": MAX_DETAIL_ATTEMPTS,
            "delay_seconds": DELAY_SECONDS,
        },
        "access": {
            "method": "StealthySession warm-up and same-context sequential details",
            "configuration": PILOT_SESSION_CONFIG,
            "stop_conditions": [
                "403",
                "429",
                "challenge",
                "CAPTCHA",
                "pagination_loop",
                "unexpected_structure",
            ],
        },
        "collection": {
            "category_requests": payload.get("category_requests", 0),
            "valid_category_pages": payload.get("valid_category_pages", 0),
            "card_observations": len(category_observations),
            "unique_listing_ids": len({x["listing_id"] for x in category_observations}),
            "page_counts": payload.get("page_counts", {}),
            "stop_reason": payload.get("stop_reason"),
        },
        "access_reliability": payload.get("access_reliability", {}),
        "parser_reliability": {
            "successfully_parsed": len(records),
            "fatal_parser_failures": sum(
                a.get("failure_type") == "parser_failure" for a in payload["attempts"]
            ),
            "warning_counts": dict(warning_counts),
            "warning_occurrences": sum(warning_counts.values()),
            "offline_replay_successes": payload.get("offline_replay_successes", 0),
            "offline_replay_failures": payload.get("offline_replay_failures", []),
        },
        "field_completeness": field,
        "multi_unit": dict(multi),
        "duplicates": _duplicate_report(records, category_observations),
        "price_target": dict(price_quality),
        "sanity_flags": dict(quality_flags),
        "distributions": {
            "asking_price_vnd": _stats(prices),
            "area_m2": _stats(areas),
            "asking_price_per_m2": _stats(ppm2),
            "bedrooms": dict(bedrooms),
            "bathrooms": dict(bathrooms),
            "district": dict(by_location),
        },
    }


def _checkpoint_config(options: argparse.Namespace) -> dict:
    return {
        "source": options.source,
        "max_pages": options.max_pages,
        "max_details": options.max_details,
        "delay": options.delay,
        "category_hard_timeout": options.category_hard_timeout,
        "max_category_retries": MAX_CATEGORY_RETRIES,
        "category_only": options.category_only,
    }


def _flush_checkpoint(checkpoint: PilotCheckpoint) -> None:
    checkpoint.touch()
    write_checkpoint(CHECKPOINT_PATH, checkpoint)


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


def _prepare_checkpoint(options: argparse.Namespace) -> PilotCheckpoint:
    config = _checkpoint_config(options)
    if options.resume:
        checkpoint = load_checkpoint(CHECKPOINT_PATH)
        incompatible = {
            key: (checkpoint.config.get(key), value)
            for key, value in config.items()
            if checkpoint.config.get(key) != value
            and not (
                key == "max_details"
                and isinstance(checkpoint.config.get(key), int)
                and value <= checkpoint.config[key]
            )
        }
        if incompatible:
            raise CheckpointValidationError(
                f"checkpoint configuration is incompatible: {incompatible}"
            )
        pending_detail_ids = set(checkpoint.discovered_listing_ids) - set(
            checkpoint.detail_attempted_ids
        )
        if checkpoint.current_phase == "failed" or (
            checkpoint.current_phase == "completed" and not pending_detail_ids
        ):
            raise CheckpointValidationError(
                "checkpoint is terminal; start a new run without --resume"
            )
        return checkpoint
    if CHECKPOINT_PATH.exists():
        previous = load_checkpoint(CHECKPOINT_PATH)
        if previous.current_phase not in {"completed", "failed"}:
            raise CheckpointValidationError(
                "unfinished checkpoint exists; use --resume to continue"
            )
        archived = CHECKPOINT_PATH.with_name(
            f"{CHECKPOINT_PATH.stem}_{previous.run_id}.json"
        )
        os.replace(CHECKPOINT_PATH, archived)
    checkpoint = PilotCheckpoint.new(config=config)
    _flush_checkpoint(checkpoint)
    return checkpoint


def _start_operation(
    checkpoint: PilotCheckpoint,
    *,
    kind: str,
    identifier: str | int,
    timeout: float,
) -> None:
    now = datetime.now(UTC)
    checkpoint.active_operation = {
        "kind": kind,
        "identifier": str(identifier),
        "started_at": now.isoformat(),
        "deadline_at": datetime.fromtimestamp(
            now.timestamp() + timeout, UTC
        ).isoformat(),
    }
    checkpoint.current_phase = f"{kind}_in_progress"
    _flush_checkpoint(checkpoint)


def _finish_operation(checkpoint: PilotCheckpoint) -> None:
    checkpoint.active_operation = None
    checkpoint.current_phase = (
        "category_discovery" if checkpoint.current_category_page else "initialized"
    )
    _flush_checkpoint(checkpoint)


def _classify_category_failure(
    runtime: dict,
    found: list[dict],
    status: int | None,
    error: BaseException | None = None,
) -> str:
    if error is not None:
        if (
            isinstance(error, TimeoutError)
            or "timeout" in type(error).__name__.casefold()
        ):
            return "timeout"
        return "navigation_error"
    classification = classify_category_response(
        runtime,
        found,
        status,
        runtime.get("response_headers"),
    )
    if classification == "BLOCKED":
        return "challenge"
    if (
        not runtime.get("document_title")
        or len(str(runtime.get("rendered_html") or "")) < 10_000
    ):
        return "empty_or_incomplete_dom"
    if status is not None and status >= 400:
        return "navigation_error"
    return "structure_error"


def _append_unique(values: list[str], value: str) -> None:
    if value not in values:
        values.append(value)


def _select_detail_items(
    checkpoint: PilotCheckpoint, limit: int
) -> list[dict[str, object]]:
    """Return discovered records not already attempted in this run/checkpoint."""

    items_by_id = {
        item["listing_id"]: item for item in checkpoint.category_observations
    }
    selected = [
        items_by_id[listing_id]
        for listing_id in checkpoint.discovered_listing_ids
        if listing_id not in checkpoint.detail_attempted_ids
        and listing_id in items_by_id
    ]
    return selected[: min(MAX_UNIQUE_IDS, limit)]


def _persist_detail_snapshot(
    checkpoint: PilotCheckpoint,
    listing_id: str,
    body: bytes,
    persist_immutable,
) -> tuple[Path, bool]:
    """Persist a body, then flush a valid snapshot+successful-access state."""

    path, reused = persist_immutable(listing_id, body)
    _append_unique(checkpoint.snapshot_ids, listing_id)
    _append_unique(checkpoint.detail_success_ids, listing_id)
    _flush_checkpoint(checkpoint)
    return path, reused


def _replay_records(
    parser: BatdongsanDetailParser, checkpoint: PilotCheckpoint
) -> tuple[int, list[dict]]:
    replay_success = 0
    failures: list[dict] = []
    for attempt in checkpoint.detail_attempts:
        if not attempt.get("parse_success"):
            continue
        expected = next(
            (
                record
                for record in checkpoint.records
                if record.get("listing_id") == attempt["listing_id"]
            ),
            None,
        )
        if expected is None:
            failures.append(
                {"listing_id": attempt["listing_id"], "failure_type": "missing_record"}
            )
            continue
        try:
            actual = record_payload(
                parser.parse(
                    (ROOT / attempt["html_path"]).read_bytes(), url=expected["url"]
                )
            )
            if actual == expected:
                replay_success += 1
            else:
                failures.append(
                    {
                        "listing_id": expected["listing_id"],
                        "failure_type": "non_deterministic_parse",
                    }
                )
        except Exception as error:
            failures.append(
                {
                    "listing_id": expected["listing_id"],
                    "error_type": type(error).__name__,
                    "error": clean(str(error), 300),
                }
            )
    return replay_success, failures


def run_pilot(options: argparse.Namespace) -> None:
    """Worker body. The controller owns the lock and watchdogs this process."""

    StealthySession, capture_state, replayable_primary_html, persist_immutable = (
        _live_dependencies()
    )
    logging.getLogger("scrapling").setLevel(logging.CRITICAL)
    parser = BatdongsanDetailParser()
    checkpoint = _prepare_checkpoint(options)
    try:
        with StealthySession(**PILOT_SESSION_CONFIG) as session:
            driver_recoveries = 0
            category_navigation_started = False
            completed_pages = set(checkpoint.category_pages_valid) | set(
                checkpoint.category_pages_failed
            )
            for page_number in range(1, options.max_pages + 1):
                if len(checkpoint.discovered_listing_ids) >= MAX_UNIQUE_IDS:
                    checkpoint.stop_reason = "target_unique_ids_reached"
                    break
                if page_number in completed_pages:
                    continue
                checkpoint.current_category_page = page_number
                if page_number not in checkpoint.category_pages_attempted:
                    checkpoint.category_pages_attempted.append(page_number)
                page_succeeded = False
                for retry_number in range(MAX_CATEGORY_RETRIES + 1):
                    if retry_number:
                        time.sleep(options.delay)
                    _start_operation(
                        checkpoint,
                        kind="category",
                        identifier=page_number,
                        timeout=options.category_hard_timeout,
                    )
                    runtime: dict = {}
                    operation_started = time.monotonic()
                    try:
                        if category_navigation_started:
                            close_category_pages(session)
                        category_navigation_started = True
                        response, runtime = fetch_category_direct_response(
                            session, category_url(page_number)
                        )
                        found = category_records(
                            str(runtime.get("rendered_html") or "")
                        )
                        response_headers = _selected_response_headers(response)
                        runtime["response_headers"] = response_headers
                        healthy = category_is_healthy(
                            runtime, found, response.status, response_headers
                        )
                        category_state = runtime.get("category_classification")
                        if not isinstance(category_state, dict):
                            _, visible_blocking, card_count, card_url_count = (
                                _visible_category_state(
                                    str(runtime.get("rendered_html") or "")
                                )
                            )
                            category_state = {
                                "challenge_metadata_present": False,
                                "visible_blocking_challenge": visible_blocking,
                                "card_count": card_count,
                                "card_listing_urls": card_url_count,
                                "title": clean(
                                    str(runtime.get("document_title") or "")
                                ),
                            }
                        classifier_result = runtime.get(
                            "category_classification_result"
                        )
                        if classifier_result is None:
                            classifier_result = classify_category_response(
                                runtime, found, response.status, response_headers
                            )
                        elapsed = time.monotonic() - operation_started
                        timed_out = elapsed > options.category_hard_timeout
                        diagnostic = {
                            "page": page_number,
                            "retry": retry_number,
                            "url": category_url(page_number),
                            "http_status": response.status,
                            "goto_status": (
                                runtime.get("goto_response") or {}
                            ).get("status"),
                            "final_main_document_status": (
                                runtime.get("latest_main_document_response") or {}
                            ).get("status"),
                            "main_document_responses": runtime.get(
                                "main_document_responses", []
                            ),
                            "final_url": runtime.get("browser_final_url"),
                            "title": clean(str(runtime.get("document_title") or "")),
                            "dom_length": len(
                                str(runtime.get("rendered_html") or "").encode("utf-8")
                            ),
                            "challenge_detected": category_state[
                                "visible_blocking_challenge"
                            ],
                            "challenge_metadata_present": category_state[
                                "challenge_metadata_present"
                            ],
                            "visible_blocking_challenge": category_state[
                                "visible_blocking_challenge"
                            ],
                            "visible_access_denied": category_state.get(
                                "visible_access_denied", False
                            ),
                            "http_status_warning": category_state.get(
                                "http_status_warning", False
                            ),
                            "classifier_result": classifier_result,
                            "card_count": category_state["card_count"],
                            "card_listing_urls": len(found),
                            "healthy": healthy,
                            "failure_type": (
                                "timeout"
                                if timed_out
                                else None
                                if healthy
                                else _classify_category_failure(
                                    runtime, found, response.status
                                )
                            ),
                        }
                        if timed_out:
                            diagnostic["healthy"] = False
                            diagnostic["elapsed_seconds"] = round(elapsed, 3)
                    except Exception as error:
                        found = []
                        elapsed = time.monotonic() - operation_started
                        diagnostic = {
                            "page": page_number,
                            "retry": retry_number,
                            "url": category_url(page_number),
                            "healthy": False,
                            "classifier_result": "INVALID",
                            "challenge_metadata_present": False,
                            "visible_blocking_challenge": False,
                            "card_count": 0,
                            "card_listing_urls": 0,
                            "title": clean(
                                str(runtime.get("document_title") or "")
                            ),
                            "failure_type": (
                                "timeout"
                                if elapsed > options.category_hard_timeout
                                else _classify_category_failure(
                                    runtime, found, None, error
                                )
                            ),
                            "error_type": type(error).__name__,
                            "error": clean(str(error), 300),
                        }
                    checkpoint.category_diagnostics.append(diagnostic)
                    checkpoint.category_failures.extend(
                        [diagnostic] if not diagnostic["healthy"] else []
                    )
                    _finish_operation(checkpoint)
                    if diagnostic["healthy"]:
                        page_succeeded = True
                        checkpoint.category_pages_valid.append(page_number)
                        checkpoint.page_counts[str(page_number)] = len(found)
                        for item in found:
                            observation = {
                                **item,
                                "page": page_number,
                                "discovery_url": category_url(page_number),
                            }
                            checkpoint.category_observations.append(observation)
                            if (
                                item["listing_id"]
                                not in checkpoint.discovered_listing_ids
                            ):
                                checkpoint.discovered_listing_ids.append(
                                    item["listing_id"]
                                )
                                checkpoint.discovered_listing_urls.append(item["url"])
                        _flush_checkpoint(checkpoint)
                        break
                if not page_succeeded:
                    if page_number not in checkpoint.category_pages_failed:
                        checkpoint.category_pages_failed.append(page_number)
                    checkpoint.stop_reason = "category_access_or_structure_failure"
                    _flush_checkpoint(checkpoint)
                    break
                if len(checkpoint.discovered_listing_ids) >= MAX_UNIQUE_IDS:
                    checkpoint.stop_reason = "target_unique_ids_reached"
                    break
                if page_number < options.max_pages:
                    time.sleep(options.delay)

            if options.category_only:
                checkpoint.stop_reason = (
                    checkpoint.stop_reason or "category_only_complete"
                )
            else:
                selected = _select_detail_items(checkpoint, options.max_details)
                warm_ready = True
                if selected:
                    checkpoint.current_phase = "detail_warmup"
                    _flush_checkpoint(checkpoint)
                    try:
                        warm_response, warm_runtime = warm_detail_session(
                            session, capture_state
                        )
                        warm_html = str(
                            warm_runtime.get("rendered_html") or ""
                        )
                        warm_found = category_records(warm_html)
                        warm_headers = _selected_response_headers(warm_response)
                        warm_healthy = category_is_healthy(
                            warm_runtime,
                            warm_found,
                            warm_response.status,
                            warm_headers,
                        )
                        category_state = (
                            warm_runtime.get("category_classification") or {}
                        )
                        visible_blocking = bool(
                            category_state.get("visible_blocking_challenge")
                        )
                        visible_access_denied = bool(
                            category_state.get("visible_access_denied")
                        )
                        warm_ready = warmup_category_is_ready(
                            warm_runtime, warm_healthy
                        )
                        checkpoint.warmup_diagnostic = {
                            "status": "ready" if warm_ready else "failed",
                            "http_status": warm_response.status,
                            "final_url": warm_runtime.get("browser_final_url"),
                            "listing_urls_found": len(warm_found),
                            "challenge_detected": visible_blocking
                            or visible_access_denied,
                            "category_classification": warm_runtime.get(
                                "category_classification"
                            ),
                            "category_classification_result": warm_runtime.get(
                                "category_classification_result"
                            ),
                        }
                    except Exception as error:
                        warm_ready = False
                        checkpoint.warmup_diagnostic = {
                            "status": "failed",
                            "error_type": type(error).__name__,
                            "error": clean(str(error), 300),
                        }
                    if not warm_ready:
                        checkpoint.stop_reason = "detail_warmup_failed"
                        checkpoint.last_error = (
                            "detail warm-up did not reach a healthy category"
                        )
                        checkpoint.current_phase = "detail_warmup_failed"
                        _flush_checkpoint(checkpoint)
                for index, item in enumerate(selected if warm_ready else []):
                    if index:
                        time.sleep(options.delay)
                    if not driver_is_healthy(session):
                        if (
                            driver_recoveries >= MAX_DRIVER_RECOVERIES
                            or not restart_dead_driver(session)
                        ):
                            checkpoint.stop_reason = "driver_unavailable"
                            checkpoint.last_error = (
                                "browser driver is unavailable; "
                                "recovery is exhausted"
                            )
                            _flush_checkpoint(checkpoint)
                            break
                        driver_recoveries += 1
                    listing_id = item["listing_id"]
                    checkpoint.detail_attempted_ids.append(listing_id)
                    checkpoint.current_phase = "detail_in_progress"
                    _flush_checkpoint(checkpoint)
                    _start_operation(
                        checkpoint,
                        kind="detail",
                        identifier=listing_id,
                        timeout=options.category_hard_timeout,
                    )
                    runtime: dict = {}
                    attempt = {
                        "listing_id": listing_id,
                        "url": item["url"],
                        "category_page": item.get("page"),
                        "category_rank": item.get("rank"),
                    }
                    try:
                        response = session.fetch(
                            item["url"],
                            google_search=False,
                            page_action=capture_state(
                                runtime, expected_listing_id=listing_id
                            ),
                        )
                        html = str(runtime.get("rendered_html") or "")
                        challenged = is_challenge(runtime)
                        attempt.update(
                            {
                                "http_status": response.status,
                                "final_url": runtime.get("browser_final_url"),
                                "dom_length": len(html.encode("utf-8")),
                                "challenge_detected": challenged,
                            }
                        )
                        if response.status in {403, 429} or challenged:
                            attempt["failure_type"] = "block_or_challenge"
                            checkpoint.detail_failed_ids.append(listing_id)
                            checkpoint.stop_reason = "detail_block_or_challenge"
                        elif response.status >= 400 or not detail_dom_is_primary(
                            runtime, listing_id
                        ):
                            attempt["failure_type"] = "navigation_or_unexpected_detail"
                            checkpoint.detail_failed_ids.append(listing_id)
                        else:
                            body = replayable_primary_html(html)
                            path, reused = _persist_detail_snapshot(
                                checkpoint, listing_id, body, persist_immutable
                            )
                            attempt["access_success"] = True
                            record = record_payload(
                                parser.parse(body, url=item["url"])
                            )
                            checkpoint.records.append(record)
                            checkpoint.parsed_ids.append(listing_id)
                            attempt.update(
                                {
                                    "access_success": True,
                                    "parse_success": True,
                                    "failure_type": None,
                                    "html_path": safe_path(path),
                                    "html_sha256": hashlib.sha256(body).hexdigest(),
                                    "html_reused": reused,
                                    "parser_warnings": list(record["parser_warnings"]),
                                    "multi_unit_listing": record["multi_unit_listing"],
                                    "source_fields": record["source_fields"],
                                }
                            )
                    except Exception as error:
                        access_success = listing_id in checkpoint.detail_success_ids
                        driver_dead = not driver_is_healthy(session)
                        if driver_dead:
                            _append_unique(checkpoint.detail_failed_ids, listing_id)
                        elif access_success:
                            _append_unique(checkpoint.parser_failed_ids, listing_id)
                        else:
                            _append_unique(checkpoint.detail_failed_ids, listing_id)
                        attempt.update(
                            {
                                "access_success": access_success,
                                "parse_success": False,
                                "failure_type": (
                                    "driver_failure"
                                    if driver_dead
                                    else "parser_failure"
                                ),
                                "error_type": type(error).__name__,
                                "error": clean(str(error), 300),
                            }
                        )
                    checkpoint.detail_attempts.append(attempt)
                    checkpoint.active_operation = None
                    checkpoint.current_phase = "detail_processing"
                    close_category_pages(session)
                    checkpoint.warnings.extend(
                        warning
                        for warning in attempt.get("parser_warnings", [])
                        if warning not in checkpoint.warnings
                    )
                    _flush_checkpoint(checkpoint)
                    if attempt.get("failure_type") == "driver_failure":
                        if (
                            driver_recoveries >= MAX_DRIVER_RECOVERIES
                            or not restart_dead_driver(session)
                        ):
                            checkpoint.stop_reason = "driver_unavailable"
                            checkpoint.last_error = (
                                "browser driver failed and recovery is exhausted"
                            )
                            _flush_checkpoint(checkpoint)
                            break
                        driver_recoveries += 1
                    if checkpoint.stop_reason == "detail_block_or_challenge":
                        break
        checkpoint.current_phase = "completed"
        checkpoint.stop_reason = checkpoint.stop_reason or "pilot_complete"
        checkpoint.active_operation = None
        if options.category_only:
            validation = {
                "experiment": "batdongsan_category_only_validation",
                "run_id": checkpoint.run_id,
                "started_at_utc": checkpoint.started_at,
                "finished_at_utc": datetime.now(UTC).isoformat(),
                "category_url": CATEGORY_URL,
                "category_pages_attempted": checkpoint.category_pages_attempted,
                "category_pages_valid": checkpoint.category_pages_valid,
                "category_pages_failed": checkpoint.category_pages_failed,
                "category_requests": len(checkpoint.category_diagnostics),
                "category_diagnostics": checkpoint.category_diagnostics,
                "discovered_listing_ids": checkpoint.discovered_listing_ids,
                "discovered_listing_count": len(checkpoint.discovered_listing_ids),
                "detail_requests": 0,
                "stop_reason": checkpoint.stop_reason,
                "checkpoint": safe_path(CHECKPOINT_PATH),
            }
            _flush_checkpoint(checkpoint)
            _write_json_atomic(CATEGORY_VALIDATION_PATH, validation)
            print(
                json.dumps(
                    {
                        "run_id": checkpoint.run_id,
                        "category_requests": validation["category_requests"],
                        "valid_category_pages": len(checkpoint.category_pages_valid),
                        "unique_listing_ids": len(checkpoint.discovered_listing_ids),
                        "detail_requests": 0,
                        "validation": safe_path(CATEGORY_VALIDATION_PATH),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        replay_success, replay_failures = _replay_records(parser, checkpoint)
        payload = {
            "experiment": "batdongsan_bounded_quality_pilot_100",
            "started_at_utc": checkpoint.started_at,
            "finished_at_utc": datetime.now(UTC).isoformat(),
            "category_url": CATEGORY_URL,
            "category_requests": len(checkpoint.category_diagnostics),
            "valid_category_pages": len(checkpoint.category_pages_valid),
            "page_counts": checkpoint.page_counts,
            "category_failures": checkpoint.category_failures,
            "category_diagnostics": checkpoint.category_diagnostics,
            "stop_reason": checkpoint.stop_reason,
            "access_reliability": {
                "attempted": len(checkpoint.detail_attempts),
                "accessed": sum(
                    a.get("access_success") is True for a in checkpoint.detail_attempts
                ),
                "challenge_or_block": sum(
                    a.get("failure_type") == "block_or_challenge"
                    for a in checkpoint.detail_attempts
                ),
                "timeouts": sum(
                    a.get("error_type") in {"TimeoutError", "TimeoutException"}
                    for a in checkpoint.detail_attempts
                ),
                "other_navigation_failures": sum(
                    a.get("failure_type") == "navigation_or_unexpected_detail"
                    for a in checkpoint.detail_attempts
                ),
            },
            "offline_replay_successes": replay_success,
            "offline_replay_failures": replay_failures,
            "attempts": checkpoint.detail_attempts,
            "records": checkpoint.records,
            "category_observations": checkpoint.category_observations,
        }
        report = build_report(
            payload, checkpoint.records, checkpoint.category_observations
        )
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _flush_checkpoint(checkpoint)
        print(
            json.dumps(
                {
                    "category_requests": payload["category_requests"],
                    "valid_category_pages": payload["valid_category_pages"],
                    "unique_listing_ids": len(checkpoint.discovered_listing_ids),
                    "detail_attempted": len(checkpoint.detail_attempts),
                    "accessed": report["access_reliability"]["accessed"],
                    "parsed": len(checkpoint.records),
                    "stop_reason": checkpoint.stop_reason,
                    "output": safe_path(OUTPUT_PATH),
                    "report": safe_path(REPORT_PATH),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    except BaseException as error:
        checkpoint.current_phase = "interrupted"
        checkpoint.active_operation = None
        checkpoint.last_error = f"{type(error).__name__}: {clean(error, 300)}"
        try:
            _flush_checkpoint(checkpoint)
        except Exception:
            pass
        raise


def run_preflight() -> bool:
    """Send exactly one category request and never navigate to a detail URL."""

    StealthySession, _, _, _ = _live_dependencies()
    started = datetime.now(UTC)
    runtime: dict = {}
    found: list[dict] = []
    diagnostic: dict = {
        "attempted": True,
        "controller_pid": os.getpid(),
        "category_url": CATEGORY_URL,
        "classifier_result": "INVALID",
        "challenge_metadata_present": False,
        "visible_blocking_challenge": False,
        "card_count": 0,
        "card_listing_urls": 0,
        "title": "",
    }
    try:
        with StealthySession(**PILOT_SESSION_CONFIG) as session:
            response, runtime = fetch_category_direct_response(session, CATEGORY_URL)
        found = category_records(str(runtime.get("rendered_html") or ""))
        response_headers = _selected_response_headers(response)
        runtime["response_headers"] = response_headers
        healthy = category_is_healthy(runtime, found, response.status, response_headers)
        category_state = runtime["category_classification"]
        classifier_result = runtime.get("category_classification_result")
        if classifier_result is None:
            classifier_result = classify_category_response(
                runtime, found, response.status, response_headers
            )
        diagnostic.update(
            {
                "http_status": response.status,
                "final_url": runtime.get("browser_final_url"),
                "title": clean(str(runtime.get("document_title") or "")),
                "dom_length": len(
                    str(runtime.get("rendered_html") or "").encode("utf-8")
                ),
                "card_count": category_state["card_count"],
                "card_listing_urls": len(found),
                "unique_listing_ids": len({item["listing_id"] for item in found}),
                "challenge_detected": category_state[
                    "visible_blocking_challenge"
                ],
                "challenge_metadata_present": category_state[
                    "challenge_metadata_present"
                ],
                "visible_blocking_challenge": category_state[
                    "visible_blocking_challenge"
                ],
                "visible_access_denied": category_state.get(
                    "visible_access_denied", False
                ),
                "http_status_warning": category_state.get(
                    "http_status_warning", False
                ),
                "goto_status": (runtime.get("goto_response") or {}).get("status"),
                "final_main_document_status": (
                    runtime.get("latest_main_document_response") or {}
                ).get("status"),
                "main_document_responses": runtime.get(
                    "main_document_responses", []
                ),
                "classifier_result": classifier_result,
                "category_valid": healthy,
                "detail_requests": 0,
            }
        )
    except Exception as error:
        diagnostic.update(
            {
                "category_valid": False,
                "detail_requests": 0,
                "error_type": type(error).__name__,
                "error": clean(str(error), 300),
            }
        )
    payload = {
        "experiment": "batdongsan_pilot_single_category_preflight",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "configuration": PILOT_SESSION_CONFIG,
        "diagnostic": diagnostic,
        "discovered_listing_ids": (
            sorted({item["listing_id"] for item in found})
            if diagnostic.get("category_valid")
            else []
        ),
    }
    output_path = unique_preflight_path()
    payload["output_path"] = str(output_path)
    _write_json_atomic(output_path, payload)
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return bool(diagnostic.get("category_valid"))


def parse_options() -> argparse.Namespace:
    args = argparse.ArgumentParser()
    args.add_argument("--source", choices=("batdongsan",), required=True)
    args.add_argument("--max-pages", type=int, default=4)
    args.add_argument("--max-details", type=int, default=100)
    args.add_argument("--delay", type=float, default=DELAY_SECONDS)
    args.add_argument("--dry-run", action="store_true")
    args.add_argument("--preflight-only", action="store_true")
    args.add_argument("--resume", action="store_true")
    args.add_argument("--category-only", action="store_true")
    args.add_argument(
        "--category-hard-timeout",
        type=float,
        default=CATEGORY_HARD_TIMEOUT_SECONDS,
        help=argparse.SUPPRESS,
    )
    args.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args.add_argument("--hold-seconds", type=float, default=0)
    options = args.parse_args()
    if (
        options.max_pages < 1
        or options.max_pages > MAX_CATEGORY_PAGES
        or options.max_details < 0
        or options.max_details > MAX_DETAIL_ATTEMPTS
    ):
        raise SystemExit(
            "hard limits: "
            f"max-pages <= {MAX_CATEGORY_PAGES}, "
            f"max-details <= {MAX_DETAIL_ATTEMPTS}"
        )
    if options.category_only and options.max_details != 0:
        raise SystemExit("--category-only requires --max-details 0")
    if not options.category_only and options.max_details == 0:
        raise SystemExit("--max-details 0 requires --category-only")
    if options.dry_run and options.preflight_only:
        raise SystemExit("choose only one of --dry-run and --preflight-only")
    if not 0 <= options.hold_seconds <= 60:
        raise SystemExit("--hold-seconds must be between 0 and 60")
    if options.hold_seconds and not options.dry_run:
        raise SystemExit("--hold-seconds is available only with --dry-run")
    if not 5 <= options.category_hard_timeout <= 180:
        raise SystemExit("--category-hard-timeout must be between 5 and 180 seconds")
    if options.worker and (options.dry_run or options.preflight_only):
        raise SystemExit("--worker cannot be combined with dry-run or preflight-only")
    return options


def _worker_command(options: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--source",
        options.source,
        "--max-pages",
        str(options.max_pages),
        "--max-details",
        str(options.max_details),
        "--delay",
        str(options.delay),
        "--category-hard-timeout",
        str(options.category_hard_timeout),
        "--worker",
    ]
    if options.resume:
        command.append("--resume")
    if options.category_only:
        command.append("--category-only")
    return command


def _worker_environment(lock_token: str) -> dict[str, str]:
    environment = os.environ.copy()
    environment[WORKER_TOKEN_ENV] = lock_token
    environment[CONTROLLER_PID_ENV] = str(os.getpid())
    return environment


def _validate_worker_invocation() -> None:
    token = os.environ.get(WORKER_TOKEN_ENV)
    parent_text = os.environ.get(CONTROLLER_PID_ENV)
    try:
        parent_pid = int(parent_text or "")
    except ValueError as error:
        raise SystemExit("--worker requires a controller-issued token") from error
    if not token or not _pid_is_running(parent_pid) or parent_pid == os.getpid():
        raise SystemExit("--worker requires a live parent controller")
    try:
        owner = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError) as error:
        raise SystemExit("--worker requires the parent acquisition lock") from error
    if (
        not isinstance(owner, dict)
        or owner.get("pid") != parent_pid
        or owner.get("token") != token
    ):
        raise SystemExit("--worker parent does not own the acquisition lock")


def _mark_watchdog_timeout(checkpoint: PilotCheckpoint) -> None:
    operation = checkpoint.active_operation or {}
    page = int(operation.get("identifier", checkpoint.current_category_page or 1))
    if page not in checkpoint.category_pages_failed:
        checkpoint.category_pages_failed.append(page)
    checkpoint.category_diagnostics.append(
        {
            "page": page,
            "retry": None,
            "url": category_url(page),
            "healthy": False,
            "failure_type": "timeout",
            "error": "category hard watchdog exceeded",
        }
    )
    checkpoint.active_operation = None
    checkpoint.current_phase = "interrupted"
    checkpoint.last_error = f"category page {page} exceeded hard watchdog"
    checkpoint.stop_reason = "category_watchdog_timeout"
    _flush_checkpoint(checkpoint)


def monitor_worker(process: subprocess.Popen, options: argparse.Namespace) -> int:
    """Wait for worker and terminate it when its category deadline expires."""

    while process.poll() is None:
        if CHECKPOINT_PATH.exists():
            try:
                checkpoint = load_checkpoint(CHECKPOINT_PATH)
            except CheckpointValidationError:
                checkpoint = None
            operation = checkpoint.active_operation if checkpoint else None
            if operation and operation.get("kind") == "category":
                try:
                    deadline = datetime.fromisoformat(operation["deadline_at"])
                except (KeyError, TypeError, ValueError):
                    deadline = None
                if deadline and datetime.now(UTC) >= deadline:
                    terminate_process_tree(process.pid)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
                    _mark_watchdog_timeout(checkpoint)
                    return 124
        time.sleep(WATCHDOG_POLL_SECONDS)
    return int(process.returncode or 0)


def run_controller(options: argparse.Namespace, lock: SingleInstanceLock) -> None:
    popen_kwargs = {"env": _worker_environment(lock.token)}
    if sys.platform != "win32":
        popen_kwargs["start_new_session"] = True
    process = subprocess.Popen(_worker_command(options), **popen_kwargs)
    return_code = monitor_worker(process, options)
    if return_code:
        raise SystemExit(return_code)


def main() -> None:
    options = parse_options()
    if options.worker:
        _validate_worker_invocation()
        run_pilot(options)
        return
    lock = SingleInstanceLock(LOCK_PATH)
    try:
        with lock:
            if options.dry_run:
                print(
                    json.dumps(
                        {
                            "mode": "dry-run",
                            "controller_pid": os.getpid(),
                            "lock_path": safe_path(LOCK_PATH),
                            "network_requests": 0,
                        },
                        indent=2,
                    )
                )
                if options.hold_seconds:
                    time.sleep(options.hold_seconds)
                return
            if options.preflight_only:
                if not run_preflight():
                    raise SystemExit(1)
                return
            run_controller(options, lock)
    except InstanceAlreadyRunningError as error:
        print(json.dumps({"error": "instance_already_running", "detail": str(error)}))
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
