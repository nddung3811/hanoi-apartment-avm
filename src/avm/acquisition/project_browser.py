"""Bounded browser helpers for Batdongsan project acquisition.

The project stream deliberately borrows the proven listing-session posture for
its preflight, while keeping its own checkpoint and raw-snapshot boundary.
All state returned by the page action is bounded structural evidence; response
HTML is only passed to the offline health classifier through a short-lived
in-memory wrapper.
"""

from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace
from typing import Any

from bs4 import BeautifulSoup

PROJECT_CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
PROJECT_SESSION_CONFIG: dict[str, Any] = {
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

_PROJECT_ID_RE = re.compile(r"-pj(?P<id>\d+)(?:[/?#]|$)", re.IGNORECASE)
_LISTING_URL_RE = re.compile(r"-pr\d+(?:[/?#]|$)", re.IGNORECASE)
_VISIBLE_CHALLENGE_MARKERS = (
    "just a moment",
    "performing security verification",
    "checking your browser",
    "verify you are human",
    "enable javascript and cookies",
    "captcha",
    "security verification",
)
_ACCESS_DENIED_MARKERS = (
    "access denied",
    "forbidden",
    "request blocked",
    "you have been blocked",
)
_PROJECT_METADATA_MARKERS = (
    "địa chỉ",
    "địa điểm",
    "chủ đầu tư",
    "quy mô",
    "tiện ích",
    "tình trạng",
    "vị trí",
    "address",
    "developer",
    "amenities",
    "scale",
)
_PROJECT_METADATA_SELECTORS = (
    ".re__project-main-content",
    ".re__project-attr",
    ".re__project-box-info",
    ".re__detail-content",
    ".project-facts",
    ".project-info",
    ".project-details",
    ".project-overview",
    ".project-amenities",
    ".project-location",
    ".project-address",
    ".project-developer",
)


def capture_rendered_state(runtime: dict[str, Any], *, expected_id: str | None = None):
    """Create a bounded Scrapling page action for category or project DOM."""

    def action(page: Any) -> None:
        html = ""
        title = ""
        final_url = ""
        for _elapsed_ms in range(0, 30_001, 2_000):
            html_value = page.content()
            html = (
                html_value.decode("utf-8", errors="replace")
                if isinstance(html_value, bytes)
                else str(html_value or "")
            )
            title = " ".join(str(page.title() or "").split())
            final_url = str(getattr(page, "url", "") or "")
            _, visible_text, _ = _visible_category_text(html)
            folded = f"{title} {visible_text}".casefold()
            challenge = any(marker in folded for marker in _VISIBLE_CHALLENGE_MARKERS)
            listing_ready = len(_LISTING_URL_RE.findall(html)) >= 5
            project_ready = bool(
                expected_id
                and f"-pj{expected_id}".casefold() in html.casefold()
                and "<h1" in html.casefold()
                and not challenge
            )
            project_metadata_ready = _project_metadata_ready(html)
            if listing_ready or (project_ready and project_metadata_ready) or challenge:
                break
            wait_for_timeout = getattr(page, "wait_for_timeout", None)
            if callable(wait_for_timeout):
                wait_for_timeout(2_000)
        runtime.update(
            {
                "rendered_html": html,
                "document_title": title,
                "browser_final_url": final_url,
                "dom_size_bytes": len(html.encode("utf-8")),
                "dom_sha256": hashlib.sha256(html.encode("utf-8")).hexdigest(),
            }
        )

    return action


def _project_metadata_ready(html: str) -> bool:
    """Detect project metadata that may arrive after the initial project shell."""

    soup = BeautifulSoup(html or "", "html.parser")
    if any(soup.select(selector) for selector in _PROJECT_METADATA_SELECTORS):
        return True
    _, visible_text, _ = _visible_category_text(html)
    return any(marker in visible_text for marker in _PROJECT_METADATA_MARKERS)


def classify_category_warmup(
    html: str,
    *,
    status: int | None,
    final_url: str | None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Classify a warm category DOM without trusting HTTP status alone."""

    page_html = html if isinstance(html, str) else ""
    title, visible_text, soup = _visible_category_text(page_html)
    links = [
        str(anchor.get("href"))
        for anchor in soup.select("a[href]")
        if _LISTING_URL_RE.search(str(anchor.get("href")))
    ]
    challenge_markers = [
        marker for marker in _VISIBLE_CHALLENGE_MARKERS if marker in visible_text
    ]
    access_markers = [
        marker for marker in _ACCESS_DENIED_MARKERS if marker in visible_text
    ]
    content_valid = bool(title) and len(links) >= 5 and len(visible_text) >= 50
    if challenge_markers or access_markers:
        classification = "BLOCKED"
        reason = "visible_category_challenge_or_access_denial"
    elif status == 403 and content_valid:
        classification = "VALID_WITH_HTTP_WARNING"
        reason = "valid_category_dom_http_403"
    elif status is None or status >= 400:
        classification = "BLOCKED"
        reason = "category_http_error_without_usable_dom"
    elif not content_valid:
        classification = "INVALID"
        reason = "category_dom_invariant_failed"
    else:
        classification = "VALID"
        reason = "valid_category_dom"
    return {
        "classification": classification,
        "reason": reason,
        "http_status": status,
        "final_url": final_url,
        "title": title[:300],
        "dom_size_bytes": len(page_html.encode("utf-8")),
        "dom_sha256": hashlib.sha256(page_html.encode("utf-8")).hexdigest(),
        "visible_text_length": len(visible_text),
        "listing_url_count": len(links),
        "challenge_markers": challenge_markers,
        "access_denied_markers": access_markers,
        "response_headers": {
            key.casefold(): str(value)[:300]
            for key, value in (headers or {}).items()
            if key.casefold() in {"cf-mitigated", "content-type", "server"}
        },
    }


def _visible_category_text(html: str) -> tuple[str, str, BeautifulSoup]:
    soup = BeautifulSoup(html or "", "html.parser")
    title_node = soup.select_one("title")
    title = " ".join(title_node.get_text(" ", strip=True).split()) if title_node else ""
    for node in list(soup.find_all(["script", "style", "template", "noscript"])):
        node.decompose()
    for node in list(soup.find_all(True)):
        if _is_hidden(node):
            node.decompose()
    visible_text = " ".join(soup.get_text(" ", strip=True).split()).casefold()
    return title, visible_text, soup


def _is_hidden(node: Any) -> bool:
    attrs = getattr(node, "attrs", None)
    if attrs is None:
        return False
    if node.has_attr("hidden"):
        return True
    if str(node.get("aria-hidden", "")).casefold() == "true":
        return True
    style = str(node.get("style", "")).casefold().replace(" ", "")
    if re.search(r"(?:display:none|visibility:hidden|opacity:0)", style):
        return True
    classes = node.get("class") or []
    return bool(
        {str(value).casefold() for value in classes}
        & {"hidden", "d-none", "display-none", "visually-hidden", "sr-only"}
    )


def rendered_response(response: Any, runtime: dict[str, Any]) -> Any:
    """Expose the rendered DOM through the project collector's response API."""

    html = str(runtime.get("rendered_html") or "")
    return SimpleNamespace(
        body=html.encode("utf-8"),
        status=getattr(response, "status", None),
        url=runtime.get("browser_final_url") or getattr(response, "url", ""),
        headers=getattr(response, "headers", {}),
        history=getattr(response, "history", []),
    )


def selected_response_headers(response: Any) -> dict[str, str]:
    """Keep only safe response metadata needed for the warmup audit."""

    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "items"):
        return {}
    wanted = {"cf-mitigated", "content-type", "server"}
    return {
        str(key).casefold(): str(value)[:300]
        for key, value in headers.items()
        if str(key).casefold() in wanted
    }


def project_id_from_url(url: str) -> str:
    """Extract the source project ID for page-action wiring."""

    match = _PROJECT_ID_RE.search(url)
    if match is None:
        raise ValueError(f"Project ID missing from URL: {url}")
    return match.group("id")


def fetch_category_direct(session: Any, url: str) -> tuple[Any, dict[str, Any]]:
    """Use the listing runner's direct category navigation in this session.

    A navigation 403 can coexist with a usable final DOM, so capture both
    separately. The caller still validates the rendered content before any
    project request.
    """

    context = getattr(session, "context", None)
    if context is None:
        raise RuntimeError("StealthySession context unavailable")
    page = context.new_page()
    document_responses: list[dict[str, Any]] = []

    def on_response(response: Any) -> None:
        request = getattr(response, "request", None)
        is_navigation = getattr(request, "is_navigation_request", None)
        if not callable(is_navigation):
            return
        try:
            main_document = (
                getattr(request, "resource_type", None) == "document"
                and is_navigation()
                and request.frame == page.main_frame
            )
        except (AttributeError, RuntimeError):
            return
        if main_document:
            document_responses.append(
                {
                    "status": getattr(response, "status", None),
                    "url": str(getattr(response, "url", "") or ""),
                }
            )

    try:
        on = getattr(page, "on", None)
        if callable(on):
            on("response", on_response)
        navigation = page.goto(
            url,
            referer="https://www.google.com/",
            wait_until="domcontentloaded",
            timeout=60_000,
        )
        if navigation is None:
            raise RuntimeError("Category navigation returned no response")
        selector_error: str | None = None
        try:
            page.locator("div.js__card.js__card-listing").first.wait_for(
                state="attached", timeout=10_000
            )
        except Exception as error:
            selector_error = type(error).__name__
        # A card selector can time out while the category DOM is still loading.
        # Poll this same page briefly; do not navigate again after a challenge.
        for poll in range(11):
            html_value = page.content()
            html = (
                html_value.decode("utf-8", errors="replace")
                if isinstance(html_value, bytes)
                else str(html_value or "")
            )
            preview = classify_category_warmup(
                html, status=200, final_url=None
            )
            if preview["classification"] != "INVALID" or poll == 10:
                break
            page.wait_for_timeout(2_000)
        runtime = {
            "rendered_html": html,
            "document_title": str(page.title() or ""),
            "browser_final_url": str(getattr(page, "url", "") or ""),
            "selector_error": selector_error,
            "content_poll_count": poll + 1,
            "main_document_responses": document_responses,
        }
        response = SimpleNamespace(
            status=getattr(navigation, "status", None),
            url=runtime["browser_final_url"],
            headers=getattr(navigation, "headers", {}),
        )
        return response, runtime
    finally:
        close = getattr(page, "close", None)
        if callable(close):
            close()
