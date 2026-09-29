"""Offline health classification for Batdongsan project-page responses.

This module deliberately does not fetch pages or inspect response headers.  It
classifies a stored final DOM together with its HTTP status and final URL so a
crawler can decide whether a project snapshot is safe to retain as content.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag

from avm.parsing.batdongsan_project import parse_project_detail

_PROJECT_PATH_RE = re.compile(r"-pj(?P<id>\d+)(?:\.html)?/?$", re.IGNORECASE)
_ALLOWED_HOSTS = {"batdongsan.com.vn", "www.batdongsan.com.vn"}

_CHALLENGE_MARKERS = (
    "just a moment",
    "performing security verification",
    "checking your browser",
    "checking if your browser is secure",
    "verify you are human",
    "security verification",
    "security check",
    "enable javascript and cookies",
    "please wait while we verify",
    "cloudflare ray id",
    "cf challenge",
)
_ACCESS_DENIED_MARKERS = (
    "access denied",
    "access forbidden",
    "forbidden",
    "request blocked",
    "you have been blocked",
    "permission denied",
    "not authorized",
    "error 1020",
    "truy cap bi tu choi",
    "khong the truy cap",
)
_CAPTCHA_MARKERS = (
    "captcha",
    "hcaptcha",
    "recaptcha",
    "i am not a robot",
    "im not a robot",
)
_SOFT_404_MARKERS = (
    "project not found",
    "property not found",
    "page not found",
    "404 not found",
    "404 error",
    "dự án không tồn tại",
    "du an khong ton tai",
    "project does not exist",
    "this page does not exist",
    "this page is unavailable",
    "khong tim thay du an",
    "không tìm thấy dự án",
)
_PROJECT_SECTION_SELECTORS = (
    ".re__project-main-content",
    ".re__project-attr",
    ".re__project-box-info",
    ".re__detail-content",
    ".project-facts",
    ".project-info",
    ".project-details",
    ".project-overview",
    ".project-description",
    ".project-amenities",
    ".project-location",
    ".project-address",
    ".project-developer",
    '[data-field="location"]',
    '[data-field="address"]',
    '[data-field="developer"]',
    '[data-field="investor"]',
    '[data-field="description"]',
    '[data-field="status"]',
    '[data-field="scale"]',
    '[data-field="amenities"]',
)


def classify_project_response(
    html: str,
    *,
    status: int | None,
    expected_project_id: str,
    final_url: str | None,
) -> dict[str, str]:
    """Classify a stored Batdongsan project response.

    The returned object always has ``classification`` and ``reason`` keys.
    Any HTTP ``403`` is treated as a blocked source, even if the rendered DOM
    happens to resemble a project page. Challenge, interstitial, access-denied,
    CAPTCHA, soft-404, wrong-project, and off-domain responses are never
    accepted as project content.
    """

    expected_id = str(expected_project_id).strip()
    if not expected_id.isdigit():
        return _result("INVALID", "invalid_expected_project_id")

    canonical_url, url_reason = _validate_final_url(final_url, expected_id)
    if canonical_url is None:
        return _result("INVALID", url_reason)

    page_html = html if isinstance(html, str) else ""
    try:
        record = parse_project_detail(page_html, canonical_url)
    except (TypeError, ValueError):
        if status == 403:
            return _result("BLOCKED", "http_403_access_denied")
        return _result("INVALID", "project_parser_rejected_final_dom")

    title, body_text, h1, has_project_section = _visible_project_content(page_html)
    parsed_title = _clean_text(record.get("title"))
    title = title or parsed_title
    combined_text = _fold(" ".join(value for value in (title, body_text) if value))

    challenge = _contains_marker(combined_text, _CHALLENGE_MARKERS)
    access_denied = _contains_marker(combined_text, _ACCESS_DENIED_MARKERS)
    captcha = _contains_marker(combined_text, _CAPTCHA_MARKERS)
    if challenge:
        return _result("BLOCKED", "visible_challenge_or_interstitial")
    if access_denied:
        return _result("BLOCKED", "visible_access_denied")
    if captcha:
        return _result("BLOCKED", "visible_captcha")
    if status == 403:
        return _result("BLOCKED", "http_403_access_denied")
    if _is_soft_404(title, combined_text):
        return _result("INVALID", "soft_404_page")

    if not title:
        return _result("INVALID", "empty_project_title")
    if not body_text:
        return _result("INVALID", "empty_project_body")
    if str(record.get("source_project_id")) != expected_id:
        return _result("INVALID", "parsed_project_id_mismatch")

    metadata_signal = any(
        record.get(field) not in (None, "", [], {})
        for field in (
            "location",
            "developer_legal_entity",
            "scale",
            "amenities",
            "status",
        )
    )
    genuine_project_content = (
        bool(h1)
        and bool(parsed_title)
        and _fold(h1) == _fold(parsed_title)
        and (metadata_signal or has_project_section)
    )
    if not genuine_project_content:
        return _result("INVALID", "project_content_invariant_failed")

    if status is None:
        return _result("INVALID", "missing_http_status")
    if not 200 <= status < 300:
        return _result("INVALID", "http_error_status")
    return _result("VALID", "valid_project_page")


def inspect_project_response(
    html: str,
    *,
    status: int | None,
    expected_project_id: str,
    final_url: str | None,
    preview_limit: int = 500,
) -> dict[str, Any]:
    """Return bounded, non-raw evidence used to explain a health decision.

    The diagnostic intentionally stores hashes, sizes, short visible-text
    previews and selector/marker booleans.  It does not retain the response
    HTML, scripts, cookies or other browser state, so a challenge response is
    auditable without becoming another raw snapshot.
    """

    page_html = html if isinstance(html, str) else ""
    encoded = page_html.encode("utf-8", errors="replace")
    soup = BeautifulSoup(page_html, "html.parser")
    title_node = soup.select_one("title")
    title = _clean_text(title_node.get_text(" ", strip=True)) if title_node else ""
    for node in list(soup.find_all(["script", "style", "template", "noscript"])):
        node.decompose()
    for node in list(soup.find_all(True)):
        if _is_hidden(node):
            node.decompose()
    body = soup.body if soup.body is not None else soup
    visible_text = _clean_text(body.get_text(" ", strip=True)) or ""
    h1_node = body.select_one("h1")
    h1 = _clean_text(h1_node.get_text(" ", strip=True)) if h1_node else ""
    folded = _fold(" ".join(value for value in (title, visible_text) if value))
    marker_groups = {
        "challenge": _matched_markers(folded, _CHALLENGE_MARKERS),
        "access_denied": _matched_markers(folded, _ACCESS_DENIED_MARKERS),
        "captcha": _matched_markers(folded, _CAPTCHA_MARKERS),
        "soft_404": _matched_markers(folded, _SOFT_404_MARKERS),
    }
    parser_fields: dict[str, bool] = {}
    parser_error: str | None = None
    try:
        record = parse_project_detail(page_html, final_url or "")
        for field in (
            "title",
            "location",
            "developer_legal_entity",
            "description",
            "status",
            "scale",
            "amenities",
        ):
            parser_fields[field] = record.get(field) not in (None, "", [], {})
    except (TypeError, ValueError) as error:
        parser_error = type(error).__name__

    selector_presence = {
        selector: bool(body.select_one(selector))
        for selector in _PROJECT_SECTION_SELECTORS
    }
    return {
        "http_status": status,
        "final_url": final_url,
        "expected_project_id": str(expected_project_id),
        "html_size_bytes": len(encoded),
        "html_sha256": hashlib.sha256(encoded).hexdigest(),
        "title": title[:preview_limit],
        "h1": h1[:preview_limit],
        "visible_text_length": len(visible_text),
        "visible_text_preview": visible_text[:preview_limit],
        "marker_groups": marker_groups,
        "selector_presence": selector_presence,
        "parser_fields": parser_fields,
        "parser_error": parser_error,
        "body_present": soup.body is not None,
    }


def _validate_final_url(
    final_url: str | None, expected_id: str
) -> tuple[str | None, str]:
    if not isinstance(final_url, str) or not final_url.strip():
        return None, "missing_final_url"
    try:
        parsed = urlparse(final_url.strip())
        host = (parsed.hostname or "").lower()
    except ValueError:
        return None, "off_domain_final_url"
    if (
        parsed.scheme.lower() != "https"
        or host not in _ALLOWED_HOSTS
        or parsed.netloc.lower() != host
    ):
        return None, "off_domain_final_url"

    path = parsed.path.rstrip("/")
    if not path.startswith("/du-an-") and not path.startswith("/du-an/"):
        return None, "unrelated_final_url"
    match = _PROJECT_PATH_RE.search(path)
    if match is None:
        return None, "project_id_missing_from_final_url"
    if match.group("id") != expected_id:
        return None, "unexpected_project_id"
    return parsed._replace(path=path, fragment="").geturl(), ""


def _visible_project_content(html: str) -> tuple[str, str, str, bool]:
    soup = BeautifulSoup(html or "", "html.parser")
    title_node = soup.select_one("title")
    title = _clean_text(title_node.get_text(" ", strip=True)) if title_node else ""

    for node in list(soup.find_all(["script", "style", "template", "noscript"])):
        node.decompose()
    for node in list(soup.find_all(True)):
        if _is_hidden(node):
            node.decompose()

    body = soup.body if soup.body is not None else soup
    body_text = _clean_text(body.get_text(" ", strip=True)) or ""
    h1_node = body.select_one("h1")
    h1 = _clean_text(h1_node.get_text(" ", strip=True)) if h1_node else ""
    has_project_section = any(
        body.select_one(selector) for selector in _PROJECT_SECTION_SELECTORS
    )
    return title, body_text, h1, has_project_section


def _is_hidden(node: Tag) -> bool:
    if node.attrs is None:
        return False
    if node.has_attr("hidden"):
        return True
    if str(node.get("aria-hidden", "")).casefold() == "true":
        return True
    style = str(node.get("style", "")).casefold().replace(" ", "")
    if re.search(r"(?:display:none|visibility:hidden|opacity:0)", style):
        return True
    classes = node.get("class") or []
    class_names = {str(value).casefold() for value in classes}
    return bool(
        class_names & {"hidden", "d-none", "display-none", "visually-hidden", "sr-only"}
    )


def _is_soft_404(title: str, combined_text: str) -> bool:
    folded_title = _fold(title)
    if folded_title in {"404", "404 not found", "not found", "page not found"}:
        return True
    return _contains_marker(combined_text, _SOFT_404_MARKERS)


def _contains_marker(text: str, markers: tuple[str, ...]) -> bool:
    return any(_fold(marker) in text for marker in markers)


def _matched_markers(text: str, markers: tuple[str, ...]) -> list[str]:
    return [marker for marker in markers if _fold(marker) in text]


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.replace("\xa0", " ").split()).strip()


def _fold(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value or "")
    folded = "".join(char for char in normalized if not unicodedata.combining(char))
    return " ".join(folded.casefold().split())


def _result(classification: str, reason: str) -> dict[str, str]:
    return {"classification": classification, "reason": reason}
