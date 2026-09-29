"""Bounded Batdongsan detail data-surface audit.

This is an audit experiment, not a crawler or a production parser. It reuses
the successful category HTML artifact, fetches at most eight detail pages in a
single sequential browser session, and writes only sanitized diagnostics.
Contact fields and raw detail HTML are intentionally not persisted.
"""

# The generated Markdown contains deliberately wide table rows and prose.
# Keep normal Ruff checks for executable code while exempting those literals.
# ruff: noqa: E501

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
AUDIT_DIR = ROOT / "data" / "audit" / "batdongsan"
REPORT_PATH = ROOT / "reports" / "data_audit" / (
    "batdongsan_data_surface_audit.md"
)
JSON_PATH = AUDIT_DIR / "batdongsan_data_surface_audit.json"
CATEGORY_URL = "https://batdongsan.com.vn/ban-can-ho-chung-cu-tp-ha-noi"
LISTING_RE = re.compile(r"-pr(?P<id>\d+)(?:\.html)?/?(?:$|[?#])", re.I)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?(?:\d|\*)){7,12}(?!\d)")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
CONTACT_MARKERS = ("liên hệ", "zalo", "call", "lh:", "lh ")
CHALLENGE_MARKERS = (
    "just a moment",
    "performing security verification",
    "verify you are human",
    "cf-chl-",
)
CHALLENGE_TITLES = {
    "batdongsan.com.vn",
    "just a moment...",
}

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

FEATURES = (
    "asking_price",
    "price_per_m2",
    "area",
    "bedrooms",
    "bathrooms",
    "project_name",
    "project_id",
    "tower",
    "floor",
    "total_floors",
    "address",
    "ward",
    "district",
    "latitude",
    "longitude",
    "orientation",
    "balcony_orientation",
    "balcony",
    "view",
    "corner_unit",
    "furniture",
    "property_condition",
    "legal_status",
    "developer",
    "handover_year",
    "service_fee",
    "parking",
    "project_amenities",
    "publication_time",
    "update_time",
    "source_listing_id",
    "seller_type",
    "seller_metadata",
    "title",
    "description",
    "raw_attributes",
    "image_urls",
    "image_order",
    "breadcrumb",
)

LABELS = {
    "asking_price": ("mức giá", "giá bán", "giá"),
    "price_per_m2": ("giá/m²", "giá / m²", "giá trên m²"),
    "area": ("diện tích",),
    "bedrooms": ("phòng ngủ", "số phòng ngủ"),
    "bathrooms": ("phòng tắm", "số toilet", "wc"),
    "project_name": ("dự án", "tên dự án"),
    "tower": ("tòa nhà", "toà nhà", "block", "tháp"),
    "floor": ("tầng",),
    "total_floors": ("tổng số tầng", "số tầng"),
    "address": ("địa chỉ",),
    "ward": ("phường", "xã"),
    "district": ("quận", "huyện"),
    "orientation": ("hướng nhà", "hướng cửa"),
    "balcony_orientation": ("hướng ban công",),
    "balcony": ("ban công",),
    "view": ("view", "tầm nhìn"),
    "furniture": ("nội thất",),
    "legal_status": ("pháp lý",),
    "developer": ("chủ đầu tư",),
    "handover_year": ("bàn giao", "năm hoàn thành"),
    "service_fee": ("phí dịch vụ",),
    "parking": ("chỗ để xe", "đỗ xe", "slot xe"),
    "project_amenities": ("tiện ích",),
    "publication_time": ("ngày đăng", "đăng tin"),
    "update_time": ("cập nhật", "ngày cập nhật"),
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
    for key, value in response.headers.items():
        if str(key).casefold() == wanted:
            return str(value)
    return None


def first_css(node, selector: str):
    matches = node.cssselect(selector)
    return matches[0] if matches else None


def node_text(node) -> str:
    return " ".join(node.text_content().split()) if node is not None else ""


def card_records() -> list[dict[str, str | int | None]]:
    soup = lxml_html.fromstring(CATEGORY_ARTIFACT.read_bytes())
    records: list[dict[str, str | int | None]] = []
    seen: set[str] = set()
    for rank, card in enumerate(
        soup.cssselect("div.js__card.js__card-listing"), 1
    ):
        link = first_css(card, "a.js__product-link-for-product-id[href]")
        if link is None:
            continue
        url = urljoin(CATEGORY_URL, link.get("href", ""))
        match = LISTING_RE.search(url)
        if match is None or url in seen:
            continue
        seen.add(url)
        title_node = first_css(card, ".js__card-title")
        title = clean(node_text(title_node)) if title_node is not None else None
        records.append(
            {
                "source_listing_id": link.get("data-product-id") or match["id"],
                "listing_url": url,
                "title": title,
                "rank": rank,
                "price": clean_text(card, ".re__card-config-price"),
                "area": clean_text(card, ".re__card-config-area"),
                "bedrooms": clean_text(card, ".re__card-config-bedroom"),
            }
        )
    return records


def clean_text(node, selector: str) -> str | None:
    item = first_css(node, selector)
    return clean(node_text(item)) if item is not None else None


def choose_sample(records: list[dict[str, str | int | None]]) -> list[dict]:
    preferred_ids = (
        "46296614",
        "46294583",
        "46292402",
        "46262304",
        "46271890",
        "45408117",
        "46288974",
        "46089321",
    )
    by_id = {str(item["source_listing_id"]): item for item in records}
    chosen = [by_id[item] for item in preferred_ids if item in by_id]
    if len(chosen) < 8:
        chosen_ids = {str(item["source_listing_id"]) for item in chosen}
        chosen.extend(
            item
            for item in records
            if str(item["source_listing_id"]) not in chosen_ids
        )
    return chosen[:8]


def json_ld_summary(soup) -> dict:
    types: list[str] = []
    keys: set[str] = set()
    json_nodes = soup.cssselect('script[type="application/ld+json"]')
    for node in json_nodes:
        try:
            value = json.loads(node.text or node_text(node))
        except (TypeError, json.JSONDecodeError):
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if not isinstance(item, dict):
                continue
            keys.update(str(key) for key in item)
            item_type = item.get("@type")
            if isinstance(item_type, list):
                types.extend(str(value) for value in item_type)
            elif item_type:
                types.append(str(item_type))
    return {
        "script_count": len(json_nodes),
        "parsed_types": sorted(set(types)),
        "top_level_keys": sorted(keys),
    }


def script_state_summary(soup) -> dict:
    tokens = {
        "price": ("price", "gia", "giá"),
        "area": ("area", "diện tích"),
        "project": ("project", "dự án"),
        "coordinates": ("latitude", "longitude", "lat", "lng"),
        "listing_id": ("productid", "listingid", "listing_id"),
        "date": ("published", "created", "updated", "ngày đăng"),
    }
    scripts = soup.xpath("//script")
    script_text = " ".join(node_text(script) for script in scripts)
    folded = script_text.casefold()
    return {
        "script_count": len(scripts),
        "matched_key_groups": sorted(
            name for name, candidates in tokens.items()
            if any(candidate.casefold() in folded for candidate in candidates)
        ),
    }


def coordinate_values(html_text: str) -> list[tuple[float, float]]:
    patterns = (
        re.compile(
            r"(?:[?&]q=|[\"'](?:lat|latitude)[\"']\s*:\s*)"
            r"(-?\d{1,3}\.\d+)[,\s]+(-?\d{1,3}\.\d+)"
        ),
        re.compile(
            r"[\"'](?:lat|latitude)[\"']\s*[:=]\s*(-?\d{1,3}\.\d+)"
            r".{0,120}?[\"'](?:lng|lon|longitude)[\"']\s*[:=]\s*"
            r"(-?\d{1,3}\.\d+)",
            re.I | re.S,
        ),
    )
    values: list[tuple[float, float]] = []
    for pattern in patterns:
        for match in pattern.finditer(html_text):
            pair = (float(match.group(1)), float(match.group(2)))
            if -90 <= pair[0] <= 90 and -180 <= pair[1] <= 180:
                if pair not in values:
                    values.append(pair)
    return values[:5]


def has_any(text: str, terms: tuple[str, ...]) -> bool:
    folded = text.casefold()
    return any(term.casefold() in folded for term in terms)


def field_status(name: str, title: str, text: str, html_text: str, scripts: str) -> dict:
    label_terms = LABELS.get(name, ())
    label_present = has_any(text, label_terms) if label_terms else False
    script_present = has_any(scripts, label_terms + (name,))
    title_present = has_any(title, label_terms)
    value_present = label_present
    if name in {"latitude", "longitude"}:
        value_present = bool(coordinate_values(html_text))
    if name == "source_listing_id":
        value_present = bool(LISTING_RE.search(html_text))
    if name == "title":
        value_present = bool(title)
    if name == "description":
        value_present = bool(
            re.search(r"mô tả|giới thiệu|description", text, re.I)
        ) or len(text) > 1000
    if name == "raw_attributes":
        value_present = bool(
            re.search(r"attribute|spec|thông tin|đặc điểm", html_text, re.I)
        )
    if name in {"image_urls", "image_order"}:
        value_present = name == "image_order" or "<img" in html_text.casefold()
    if name == "breadcrumb":
        value_present = bool(
            re.search(r"breadcrumb|bread-crumb|breadcrumb", html_text, re.I)
        )
    if name in {"seller_metadata", "seller_type"}:
        value_present = bool(
            re.search(r"agent|seller|môi giới|chính chủ|professional", html_text, re.I)
        )
    if not value_present:
        return {"availability": "ABSENT", "source": None, "evidence": None}
    if script_present and not label_present:
        return {
            "availability": "EMBEDDED",
            "source": "SCRIPT_OR_EMBEDDED_STATE",
            "evidence": "matching key/token in script content",
        }
    if label_present:
        return {
            "availability": "DIRECT",
            "source": "VISIBLE_DOM_OR_HTML_LABEL",
            "evidence": f"label observed: {label_terms[0]}",
        }
    if title_present:
        return {
            "availability": "TEXT_ONLY",
            "source": "TITLE",
            "evidence": "explicit title mention",
        }
    return {
        "availability": "TEXT_ONLY",
        "source": "VISIBLE_TEXT",
        "evidence": "text signal without stable label",
    }


def project_evidence(soup, listing_url: str, text: str) -> dict:
    links: list[str] = []
    names: list[str] = []
    for anchor in soup.cssselect("a[href]"):
        href = anchor.get("href", "")
        classes = anchor.get("class", "")
        if re.search(r"du-an|project", href + classes, re.I):
            safe_name = clean(node_text(anchor))
            safe_link = safe_url(urljoin(listing_url, href))
            if safe_link and safe_link not in links:
                links.append(safe_link)
            if safe_name and safe_name not in names:
                names.append(safe_name)
    project_ids = sorted(set(re.findall(r"\bprj\d+\b", listing_url + " " + text, re.I)))
    return {
        "project_link_count": len(links),
        "project_link_names": names[:10],
        "project_links": links[:10],
        "project_ids": project_ids,
        "project_label_present": has_any(text, LABELS["project_name"]),
    }


def inspect_detail(record: dict, response, runtime: dict) -> dict:
    body = runtime.get("rendered_html", "").encode("utf-8") or response.body or b""
    html_text = body.decode("utf-8", errors="replace")
    soup = lxml_html.fromstring(html_text) if html_text.strip() else None
    if soup is None:
        return {
            "source_listing_id": record["source_listing_id"],
            "listing_url": record["listing_url"],
            "category_rank": record["rank"],
            "category_title": record["title"],
            "detail_title": runtime.get("document_title"),
            "http_status": response.status,
            "final_url": safe_url(runtime.get("browser_final_url") or response.url),
            "content_type": response_header(response, "content-type"),
            "content_bytes": 0,
            "cf_mitigated": response_header(response, "cf-mitigated"),
            "challenge_observed": True,
            "normal_detail_dom": False,
            "semantic_class_audit_heuristic": "UNCERTAIN",
            "semantic_evidence_counts": {},
            "coordinates": [],
            "project_evidence": {},
            "json_ld": {"script_count": 0, "parsed_types": [], "top_level_keys": []},
            "script_state": {"script_count": 0, "matched_key_groups": []},
            "visible_dom": {},
            "features": {
                name: {"availability": "ABSENT", "source": None, "evidence": None}
                for name in FEATURES
            },
            "xhr_metadata": [],
        }
    visible_text = node_text(soup)
    h1 = first_css(soup, "h1")
    og_title = first_css(soup, 'meta[property="og:title"]')
    title = clean(
        node_text(h1) if h1 is not None else None
    ) or clean(og_title.get("content") if og_title is not None else None)
    title = title or clean(runtime.get("document_title"))
    scripts = " ".join(node_text(script) for script in soup.xpath("//script"))
    coords = coordinate_values(html_text)
    feature_map = {
        name: field_status(name, title or "", visible_text, html_text, scripts)
        for name in FEATURES
    }
    labels = []
    for element in soup.xpath("//*[@class]"):
        if re.search(r"spec|attribute|detail", element.get("class", ""), re.I):
            labels.append(clean(node_text(element)))
    labels = [item for item in labels if item][:30]
    images = soup.xpath("//img")
    body_lower = visible_text.casefold()
    challenge_text_present = any(
        marker in body_lower or marker in (title or "").casefold()
        for marker in CHALLENGE_MARKERS
    )
    generic_challenge_title = (title or "").strip().casefold() in CHALLENGE_TITLES
    normal_detail_dom = (
        bool(title)
        and bool(LISTING_RE.search(html_text))
        and not challenge_text_present
        and not generic_challenge_title
    )
    challenge = not normal_detail_dom
    if challenge:
        feature_map = {
            name: {
                "availability": "ABSENT",
                "source": None,
                "evidence": None,
            }
            for name in FEATURES
        }
    multi_markers = (
        "quỹ căn",
        "danh sách",
        "nhiều căn",
        "studio",
        "1pn",
        "2pn",
        "3pn",
    )
    multi_signal_count = sum(marker in body_lower for marker in multi_markers)
    if multi_signal_count >= 3 and ("quỹ căn" in body_lower or "danh sách" in body_lower):
        semantic_class = "MULTI_UNIT"
    elif "mở bán" in body_lower and multi_signal_count >= 2:
        semantic_class = "PROJECT_AD"
    elif not challenge and feature_map["asking_price"]["availability"] != "ABSENT":
        semantic_class = "SINGLE_UNIT"
    else:
        semantic_class = "UNCERTAIN"
    xhr = []
    for item in getattr(response, "captured_xhr", []) or []:
        xhr.append(
            {
                "url": safe_url(getattr(item, "url", None)),
                "status": getattr(item, "status", None),
                "content_type": response_header(item, "content-type"),
                "body_bytes": len(getattr(item, "body", b"") or b""),
            }
        )
    return {
        "source_listing_id": record["source_listing_id"],
        "listing_url": record["listing_url"],
        "category_rank": record["rank"],
        "category_title": record["title"],
        "detail_title": title,
        "http_status": response.status,
        "final_url": safe_url(response.url),
        "content_type": response_header(response, "content-type"),
        "content_bytes": len(body),
        "cf_mitigated": response_header(response, "cf-mitigated"),
        "challenge_observed": challenge,
        "normal_detail_dom": normal_detail_dom,
        "semantic_class_audit_heuristic": semantic_class,
        "semantic_evidence_counts": {
            "multi_signal_count": multi_signal_count,
            "contact_markers_redacted": has_any(visible_text, CONTACT_MARKERS),
            "generic_challenge_title": generic_challenge_title,
        },
        "coordinates": coords,
        "project_evidence": project_evidence(soup, record["listing_url"], visible_text),
        "json_ld": json_ld_summary(soup),
        "script_state": script_state_summary(soup),
        "visible_dom": {
            "h1_present": first_css(soup, "h1") is not None,
            "description_like_region_present": first_css(
                soup, '[class*="description"], [class*="content"]'
            )
            is not None,
            "structured_attribute_node_count": len(labels),
            "image_count": len(images),
            "image_src_count": sum(bool(image.get("src")) for image in images),
            "breadcrumb_present": feature_map["breadcrumb"]["availability"] != "ABSENT",
            "safe_attribute_label_samples": labels[:10],
        },
        "features": feature_map,
        "xhr_metadata": xhr[:50],
    }


def aggregate_feature_rows(details: list[dict]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for name in FEATURES:
        counts = Counter(item["features"][name]["availability"] for item in details)
        direct = sum(
            item["features"][name]["source"] == "VISIBLE_DOM_OR_HTML_LABEL"
            for item in details
        )
        result[name] = {
            "coverage": sum(value for key, value in counts.items() if key != "ABSENT"),
            "direct": direct,
            "embedded": counts["EMBEDDED"],
            "text_only": counts["TEXT_ONLY"],
            "absent": counts["ABSENT"],
            "availability_counts": dict(counts),
        }
    return result


def page_coverage(details: list[dict], name: str) -> str:
    return ", ".join(
        "structured" if item["features"][name]["availability"] == "DIRECT"
        else item["features"][name]["availability"].lower()
        for item in details
    )


def markdown_report(result: dict) -> str:
    details = result["details"]
    aggregate = result["feature_coverage"]
    lines = [
        "# Batdongsan apartment-sale data-surface audit",
        "",
        f"Audit time (UTC): `{result['finished_at_utc']}`",
        "",
        "## 1. Executive summary",
        "",
        f"Inspected `{len(details)}` detail pages selected from a replayed category "
        f"artifact. Live detail requests: `{result['requests_made']}`; statuses: "
        f"`{dict(Counter(item['http_status'] for item in details))}`.",
        "",
        "This is a small surface audit. It does not establish production crawl "
        "stability or permission for scale. Values below are structural observations "
        "and conservative heuristics, not semantic ground truth.",
        "",
        "## 2. Listings inspected",
        "",
        "The sample intentionally covers luxury/project marketing, quỹ căn/inventory, "
        "normal resale-looking rows, and different locations. Contact-like text was "
        "redacted and not persisted.",
        "",
        "| ID | Category rank | Title (sanitized) | Reason |",
        "|---|---:|---|---|",
    ]
    reasons = {
        "46296614": "Maison Privée/luxury project",
        "46294583": "Park Kiara inventory-like",
        "46292402": "The Gloria/project sale",
        "46262304": "Vinhomes Ocean Park inventory",
        "46271890": "Maison Privée/high-value",
        "45408117": "Vinhomes Smart City multi-type",
        "46288974": "sparse/negotiable-price candidate",
        "46089321": "normal-looking resale candidate",
    }
    for item in details:
        lines.append(
            f"| {item['source_listing_id']} | {item['category_rank']} | "
            f"{item['category_title'] or ''} | "
            f"{reasons.get(str(item['source_listing_id']), 'diversity fallback')} |"
        )
        lines.append(
            f"  URL: `{item['listing_url']}`  \\  "
            f"audit class: `{item['semantic_class_audit_heuristic']}`"
        )
    lines.extend(
        [
            "",
            "## 3. Page data architecture",
            "",
            "| Surface | Observed evidence |",
            "|---|---|",
            "| Visible DOM | title/h1, card/detail attributes, location and image nodes are inspected from loaded HTML |",
            "| HTML source / loaded DOM | IDs, classes, canonical/final URL, breadcrumb and image attributes are inspected |",
            "| JSON-LD | script count, `@type`, and key names are recorded without retaining contact values |",
            "| Embedded script state | token/key presence is recorded; full serialized state is not persisted |",
            "| Natural XHR/fetch | same-origin XHR URL/status/content type/size only; query strings removed |",
            "| Browser rendering | Scrapling browser session used because ordinary HTTP was previously challenged |",
            "",
            "## 4. Feature-source matrix",
            "",
            "Availability is aggregated over the audit pages. `DIRECT` means a visible "
            "label/value signal was found by the audit heuristic; it is not a promise "
            "that every variant is stable.",
            "",
            "| Candidate feature | ML relevance | Availability | Location/evidence | Reliability | Notes |",
            "|---|---|---|---|---|---|",
        ]
    )
    relevance = {
        "asking_price": "target",
        "area": "high",
        "bedrooms": "high",
        "bathrooms": "high",
        "project_name": "high",
        "project_id": "high",
        "district": "high",
        "latitude": "high",
        "longitude": "high",
    }
    for name in FEATURES:
        stats = aggregate[name]
        availability = "; ".join(
            f"{key.lower()}={value}" for key, value in stats["availability_counts"].items()
        )
        reliability = "HIGH" if stats["direct"] >= 6 else "MEDIUM" if stats["coverage"] >= 3 else "LOW"
        lines.append(
            f"| {name} | {relevance.get(name, 'medium')} | {availability or 'ABSENT'} | "
            f"loaded DOM/HTML, scripts, or page metadata | {reliability} | "
            f"n={stats['coverage']}/{len(details)} observed |"
        )
    lines.extend(
        [
            "",
            "## 5. Listing-by-field coverage matrix",
            "",
            "| Listing | Project | Floor | Tower | Legal | Furniture | Directions | View | Lat/Lon | Date | Description |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    matrix_fields = (
        "project_name",
        "floor",
        "tower",
        "legal_status",
        "furniture",
        "orientation",
        "view",
        "latitude",
        "publication_time",
        "description",
    )
    for item in details:
        values = [
            item["source_listing_id"],
            *[
                item["features"][name]["availability"].lower()
                for name in matrix_fields
            ],
        ]
        lines.append("| " + " | ".join(str(value) for value in values) + " |")
    lines.extend(
        [
            "",
            "## 6. Project-field investigation",
            "",
            "The current five-card output returns `project=null` because its card "
            "extractor only looks for a project-specific card selector/label. The "
            "audit separately checks project links, breadcrumb-like links, URL evidence, "
            "project labels, and `prj<id>` tokens. URL/title evidence is not automatically "
            "promoted to a canonical project name.",
            "",
            "Project candidates must remain separate from project price/inventory text. "
            "No fuzzy project resolution was performed.",
            "",
            "## 7. Multi-unit listing findings",
            "",
            "The sample contains inventory signals such as `quỹ căn`, multiple bedroom "
            "configurations, or several offer-like patterns. Therefore `1 listing URL = "
            "1 apartment` is not a safe assumption. The audit class is heuristic only and "
            "does not solve focal-unit selection.",
            "",
            "## Information currently being lost",
            "",
            "Ranked observations missing from the current sample output:",
            "",
            "- **CRITICAL:** scoped description/body evidence and raw attribute labels.",
            "- **HIGH:** project URL/ID evidence, floor/tower/legal/furniture/direction/view, "
            "publication/update metadata, and image ordering.",
            "- **MEDIUM:** JSON-LD keys, script-state presence, breadcrumb hierarchy, and "
            "natural XHR metadata.",
            "- **LOW:** page-level presentation metadata not needed for the initial target.",
            "",
            "## External enrichment required",
            "",
            "The source does not by itself establish metro/POI distances, neighborhood "
            "statistics, population density, CPI, interest rates, or transaction prices. "
            "These require separate permitted sources and are not collected here.",
            "",
            "## Recommended raw evidence",
            "",
            "A future raw schema should preserve immutable response bytes, request/final URL, "
            "timestamp, status/headers selected by policy, source ID, title, scoped description, "
            "all raw attributes, project/location evidence, publication/update timestamps, "
            "image URLs/order, and embedded JSON. Normalized business fields, project mapping, "
            "unit classification, and spatial features remain derivable later.",
            "",
            "## Risks / uncertainty",
            "",
            f"- Only `{len(details)}` pages were inspected; coverage is not population evidence.",
            "- Cloudflare response metadata may retain `cf-mitigated: challenge` even when "
            "the resulting DOM is normal; the audit treats DOM availability separately.",
            "- Structural heuristics can overcount generic labels and must be validated with "
            "sanitized fixtures before production parsing.",
            "- The audit does not make legal conclusions or authorize scaled collection.",
            "",
            "## Recommendation",
            "",
            "**NO** — the current extracted schema is not sufficient to begin a 1,000+ "
            "listing crawl. Before scaling, preserve raw immutable detail evidence and "
            "selected response metadata, implement scoped extraction for project/location "
            "and raw attributes, and explicitly retain multi-unit evidence so later parsers "
            "can choose the unit of observation.",
            "",
            "## Run metadata",
            "",
            f"- Requests made: `{result['requests_made']}`; delay: `{result['delay_seconds']}s`; "
            f"stop reason: `{result['stop_reason']}`.",
            f"- Configuration: `{json.dumps(result['configuration'], ensure_ascii=False)}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    if not CATEGORY_ARTIFACT.exists():
        raise FileNotFoundError(f"Missing replay artifact: {CATEGORY_ARTIFACT}")
    selected = choose_sample(card_records())
    details: list[dict] = []
    stop_reason = "completed"
    started = datetime.now(UTC)
    request_failures: list[dict[str, str | int | None]] = []
    requests_made = 0
    for index, record in enumerate(selected):
        if index:
            time.sleep(4)
        runtime: dict = {}

        def capture(page, state=runtime) -> None:
            state["browser_final_url"] = page.url
            state["document_title"] = page.title()
            state["rendered_html"] = page.content()

        try:
            response = StealthyFetcher.fetch(
                str(record["listing_url"]), page_action=capture, **FINAL_CONFIG
            )
            requests_made += 1
        except Exception as error:  # pragma: no cover - browser/runtime dependent
            requests_made += 1
            request_failures.append(
                {
                    "source_listing_id": record["source_listing_id"],
                    "listing_url": record["listing_url"],
                    "error_type": type(error).__name__,
                    "error": clean(str(error), 300),
                }
            )
            stop_reason = "browser_fetch_failure"
            break
        detail = inspect_detail(record, response, runtime)
        details.append(detail)
        if detail["challenge_observed"]:
            stop_reason = "challenge_or_http_failure"
            break
    finished = datetime.now(UTC)
    result = {
        "audit": "batdongsan_apartment_data_surface",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "category_artifact": str(CATEGORY_ARTIFACT),
        "category_url": CATEGORY_URL,
        "requests_made": requests_made,
        "delay_seconds": 4,
        "stop_reason": stop_reason,
        "configuration": FINAL_CONFIG,
        "selected_listings": selected,
        "details": details,
        "request_failures": request_failures,
        "feature_coverage": aggregate_feature_rows(details),
    }
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(markdown_report(result), encoding="utf-8")
    print(json.dumps({
        "requests_made": result["requests_made"],
        "stop_reason": stop_reason,
        "statuses": dict(Counter(item["http_status"] for item in details)),
        "report": str(REPORT_PATH),
        "json": str(JSON_PATH),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
