"""Conservative, offline parsing for Batdongsan project pages.

The functions in this module only parse already stored HTML.  They do not
fetch pages and they deliberately recognize only Batdongsan project URLs whose
path ends in ``-pj<digits>``.  Listing URLs (``-pr<digits>``) and other hosts
are ignored by the directory parser and rejected by the detail parser.

The returned dictionaries are intentionally source-oriented.  Values are raw
evidence with a ``field_evidence`` entry and a ``source_fields`` map.  No
project asking-price field is produced; a project-page price is not a safe
model feature.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from copy import deepcopy
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from avm.parsing.project_field_extraction import extract_project_fields

PARSER_VERSION = "batdongsan-project-v0.4.34"
SOURCE = "batdongsan"

_PROJECT_PATH_RE = re.compile(r"-pj(?P<id>\d+)(?:\.html)?/?$", re.IGNORECASE)
_LISTING_PATH_RE = re.compile(r"-pr\d+(?:\.html)?/?(?:$|/)", re.IGNORECASE)
_GENERIC_NAMES = {
    "chi tiet",
    "xem chi tiet",
    "xem du an",
    "view project",
    "project detail",
    "detail",
}

_DETAIL_FIELDS = (
    "title",
    "location",
    "developer_legal_entity",
    "description",
    "status",
    "scale",
    "amenities",
)

_LOCATION_LABELS = (
    "dia chi",
    "vi tri",
    "dia diem",
    "location",
    "address",
)
_DEVELOPER_LABELS = (
    "chu dau tu",
    "chu dau tu phap ly",
    "legal developer",
    "legal investor",
    "investor legal entity",
)
_DESCRIPTION_LABELS = ("mo ta", "thong tin du an", "description")
_STATUS_LABELS = (
    "tinh trang",
    "trang thai",
    "tien do",
    "status",
    "progress",
)
_SCALE_LABELS = (
    "quy mo",
    "so toa",
    "so block",
    "so thap",
    "so can",
    "so can ho",
    "so tang",
    "dien tich khu dat",
)
_AMENITY_LABELS = ("tien ich", "amenities", "utilities")
_MAP_ACTION_SELECTORS = (
    ".re__project-map-link",
    ".js__header-map-link",
    'a[href*="tab-location"]',
)
_FEATURE_REMOVE_SELECTORS = (
    "script",
    "style",
    "noscript",
    "iframe",
    "form",
    "button",
    '[role="button"]',
    '[class*="contact"]',
    '[class*="phone"]',
    '[class*="hotline"]',
    '[class*="price"]',
    'a[href^="tel:"]',
    'a[href^="mailto:"]',
)
_FEATURE_TEXT_BLOCKS = {
    "blockquote",
    "figcaption",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "p",
}
_CONTACT_TEXT_RE = re.compile(
    r"\b(?:hotline|phone|contact|email|lien he|dang ky|goi ngay|"
    r"nhan tu van|tu van mien phi|so dien thoai)\b"
)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s().-]*\d){8,10}(?!\d)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}")
_PRICE_TEXT_RE = re.compile(
    r"\b(?:gia ban|gia tu|gia tham khao|gia du kien|gia trung binh|"
    r"gia dao dong|muc gia|bang gia|don gia|price)\b"
)
_MONEY_RE = re.compile(
    r"\b\d[\d.,]*\s*(?:ty|trieu|tr|vnd|dong)\b|"
    r"\b\d[\d.,]*\s*(?:d|dong)\s*/\s*m(?:2|²)\b"
)
_STATUS_PLACEHOLDERS = ("dang cap nhat", "updating")


def parse_project_directory(html: str, source_url: str) -> list[dict]:
    """Extract unique Batdongsan project links from a directory page.

    The directory parser is deliberately permissive about the surrounding
    HTML but strict about links: only same-site URLs ending in ``-pj<digits>``
    become records.  Invalid, off-domain, listing, and duplicate links are
    skipped.  A missing card name is represented as ``None`` and listed in
    ``missing_fields`` rather than guessed from unrelated page text.
    """

    soup = BeautifulSoup(html or "", "html.parser")
    records: list[dict] = []
    seen_ids: set[str] = set()

    for anchor in soup.select("a[href]"):
        href = anchor.get("href")
        if not isinstance(href, str):
            continue
        parsed = _validated_project_url(href, base_url=source_url)
        if parsed is None:
            continue
        project_url, source_project_id = parsed
        if source_project_id in seen_ids:
            continue
        seen_ids.add(source_project_id)

        name, name_source = _directory_name(anchor)
        evidence: dict[str, dict[str, object]] = {
            "source_project_id": {
                "value": source_project_id,
                "source": "href",
            },
            "source_url": {"value": project_url, "source": "href"},
        }
        if name is not None:
            evidence["name"] = {"value": name, "source": name_source}

        records.append(
            _base_project_record(
                source_project_id=source_project_id,
                source_url=project_url,
                name=name,
                field_evidence=evidence,
                missing_fields=["name"] if name is None else [],
            )
        )
    return records


def parse_project_detail(html: str, source_url: str) -> dict:
    """Parse conservative metadata from one stored project-detail page.

    ``source_url`` must be a Batdongsan project URL with a ``-pj<digits>``
    identifier.  Every supported field is either extracted from an explicit
    selector/label or returned as ``None``.  The parser never creates an
    asking-price feature from a project page.
    """

    parsed_url = _validated_project_url(source_url)
    if parsed_url is None:
        raise ValueError(
            "source_url must be a Batdongsan project URL ending in -pj<digits>"
        )
    project_url, source_project_id = parsed_url
    soup = BeautifulSoup(html or "", "html.parser")

    evidence: dict[str, dict[str, object]] = {}
    source_fields: dict[str, str] = {}

    title, title_source = _title(soup)
    _record_field(evidence, source_fields, "title", title, title_source)

    location_claims = _collect_field_claims(
        soup,
        field="location",
        labels=_LOCATION_LABELS,
        selectors=(
            ".re__project-address",
            '[data-field="location"]',
            '[data-field="address"]',
            ".project-location",
            ".project-address",
            ".re__prj-address",
            "address",
        ),
    )
    location, location_source = _first_claim(location_claims)
    _record_field(evidence, source_fields, "location", location, location_source)

    developer, developer_source = _field_value(
        soup,
        labels=_DEVELOPER_LABELS,
        selectors=(
            '[data-field="developer"]',
            '[data-field="investor"]',
            ".project-developer",
            ".project-investor",
            ".developer",
            ".investor",
        ),
    )
    _record_field(
        evidence,
        source_fields,
        "developer_legal_entity",
        developer,
        developer_source,
    )

    description_claims = _collect_field_claims(
        soup,
        field="description",
        labels=_DESCRIPTION_LABELS,
        selectors=(
            ".js__prj-detail-content",
            ".re__detail-content",
            '[data-field="description"]',
            ".project-description",
            ".project-overview",
            ".description",
        ),
    )
    description, description_source = _first_claim(description_claims)
    _record_field(
        evidence, source_fields, "description", description, description_source
    )

    # The page also contains compact cards for *other* projects with the same
    # status class. Limit claims to the current project's header when present.
    status_root = soup.select_one(".project-main-info") or soup
    status_claims = _collect_field_claims(
        status_root,
        field="status",
        labels=_STATUS_LABELS,
        selectors=(
            ".re__prj-tag-info",
            '[data-field="status"]',
            ".project-status",
            ".project-progress",
            ".status",
        ),
    )
    status, status_source, status_review_reason = _canonical_status(status_claims)
    _record_field(evidence, source_fields, "status", status, status_source)

    scale, scale_evidence = _scale(soup)
    if scale:
        public_scale = {
            key: value for key, value in scale.items() if not key.startswith("_")
        }
        evidence["scale"] = {
            "value": public_scale,
            "source": scale_evidence,
        }
        source_fields["scale"] = scale_evidence
    else:
        public_scale = scale

    fact_description = _project_fact_description(soup) or description
    extracted, extracted_claims, extraction_status, extraction_reasons = (
        extract_project_fields(
            location=location if isinstance(location, str) else None,
            scale=scale,
            description=fact_description if isinstance(fact_description, str) else None,
            project_name=title if isinstance(title, str) else None,
            status=status if isinstance(status, str) else None,
        )
    )
    for field, value in extracted.items():
        if value is None:
            continue
        claim = next(
            (
                claim
                for claim in extracted_claims.get(field, [])
                if claim["value"] == value
            ),
            None,
        )
        field_source = (
            (location_source if field == "address" else str(claim["source"]))
            if claim
            else "missing"
        )
        _record_field(evidence, source_fields, field, value, field_source)

    amenity_claims = _collect_field_claims(
        soup,
        field="amenities",
        labels=_AMENITY_LABELS,
        selectors=(
            ".re__prj-facilities",
            '[data-field="amenities"]',
            ".project-amenities",
            ".amenities",
            ".utilities",
        ),
    )
    amenities, amenities_source = _first_claim(amenity_claims)
    if amenities:
        evidence["amenities"] = {
            "value": amenities,
            "source": amenities_source,
        }
        source_fields["amenities"] = amenities_source

    missing_fields = [
        field
        for field in _DETAIL_FIELDS
        if field not in evidence or evidence[field]["value"] in (None, [], {})
    ]
    field_review_reasons = (
        {"status": [status_review_reason]} if status_review_reason else {}
    )
    field_review_reasons.update(extraction_reasons)

    all_claims = _all_field_claims(
        title=title,
        title_source=title_source,
        developer=developer,
        developer_source=developer_source,
        location_claims=location_claims,
        description_claims=description_claims,
        status_claims=status_claims,
        scale=scale,
        scale_source=scale_evidence,
        amenity_claims=amenity_claims,
    )
    all_claims.update({k: v for k, v in extracted_claims.items() if v})

    result = _base_project_record(
        source_project_id=source_project_id,
        source_url=project_url,
        name=title,
        field_evidence=evidence,
        missing_fields=missing_fields,
    )
    result.update(
        {
            "title": title,
            "location": location,
            "developer_legal_entity": developer,
            "description": description,
            "status": status,
            "status_claim_review_status": "unverified",
            "scale": public_scale,
            "amenities": amenities,
            "source_fields": source_fields,
            "developer_claim_raw": developer,
            "developer_legal_role_status": "unverified",
            **extracted,
            "field_extraction_status": extraction_status,
            "field_claims": all_claims,
            "field_conflicts": _field_conflicts(
                {
                    "location": location_claims,
                    "status": status_claims,
                    "description": description_claims,
                    "amenities": amenity_claims,
                    **extracted_claims,
                }
            ),
            "field_review_reasons": field_review_reasons,
        }
    )
    return result


def _base_project_record(
    *,
    source_project_id: str,
    source_url: str,
    name: str | None,
    field_evidence: dict[str, dict[str, object]],
    missing_fields: list[str],
) -> dict:
    return {
        "source": SOURCE,
        "source_project_id": source_project_id,
        "source_url": source_url,
        "project_url": source_url,
        "name": name,
        "project_name_raw": name,
        "field_evidence": field_evidence,
        "source_fields": {
            key: str(value["source"])
            for key, value in field_evidence.items()
            if value.get("source") is not None
        },
        "missing_fields": list(missing_fields),
        "provenance": {
            "source": SOURCE,
            "source_url": source_url,
            "source_project_id": source_project_id,
            "parser_version": PARSER_VERSION,
        },
    }


def _validated_project_url(
    value: str, *, base_url: str | None = None
) -> tuple[str, str] | None:
    if not isinstance(value, str) or not value.strip():
        return None
    absolute = urljoin(base_url, value.strip()) if base_url else value.strip()
    absolute, _ = urldefrag(absolute)
    parsed = urlparse(absolute)
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme.lower() != "https"
        or not _is_batdongsan_host(host)
        or parsed.netloc.lower() != host
    ):
        return None
    path = parsed.path.rstrip("/")
    if not path.startswith("/du-an-") and not path.startswith("/du-an/"):
        return None
    if _LISTING_PATH_RE.search(path):
        return None
    match = _PROJECT_PATH_RE.search(path)
    if match is None:
        return None
    canonical = parsed._replace(path=path, fragment="").geturl()
    return canonical, match.group("id")


def _is_batdongsan_host(host: str) -> bool:
    return host in {"batdongsan.com.vn", "www.batdongsan.com.vn"}


def _directory_name(anchor: Tag) -> tuple[str | None, str]:
    for attribute in ("data-project-name", "title", "aria-label"):
        value = _clean_text(anchor.get(attribute))
        if value and not _is_generic_name(value):
            return value, f"anchor_{attribute}"

    value = _clean_text(anchor.get_text(" ", strip=True))
    if value and not _is_generic_name(value):
        return value, "anchor_text"

    for parent in _parents(anchor, limit=4):
        if not _looks_like_project_card(parent):
            continue
        for selector in (
            "[data-project-name]",
            "h2",
            "h3",
            "h4",
            ".project-title",
            ".project-name",
            "[class*='title']",
            "[class*='name']",
            "img[alt]",
        ):
            node = parent.select_one(selector)
            candidate = _clean_text(node.get("data-project-name") if node else None)
            if candidate is None and node is not None:
                candidate = _clean_text(
                    node.get("alt") or node.get_text(" ", strip=True)
                )
            if candidate and not _is_generic_name(candidate):
                return candidate, f"card_{selector}"
    return None, "missing"


def _title(soup: BeautifulSoup) -> tuple[str | None, str]:
    for selector in ("main h1", "article h1", "h1"):
        node = soup.select_one(selector)
        value = _clean_text(node.get_text(" ", strip=True)) if node else None
        if value:
            return value, selector
    meta = soup.select_one('meta[property="og:title"], meta[name="title"]')
    value = _clean_text(meta.get("content")) if meta else None
    if value:
        return value, "meta:title"
    node = soup.select_one("title")
    value = _clean_text(node.get_text(" ", strip=True)) if node else None
    return value, "title"


def _field_value(
    soup: BeautifulSoup,
    *,
    labels: Iterable[str],
    selectors: tuple[str, ...],
) -> tuple[str | None, str]:
    for selector in selectors:
        node = soup.select_one(selector)
        value = _value_from_node(node, labels=labels)
        if value:
            return value, f"selector:{selector}"
    value, source = _labeled_value(soup, labels)
    return value, source


def _collect_field_claims(
    soup: BeautifulSoup,
    *,
    field: str,
    labels: Iterable[str],
    selectors: tuple[str, ...],
) -> list[dict[str, object]]:
    claims: list[dict[str, object]] = []
    seen_claims: set[tuple[str, str]] = set()
    seen_nodes: set[int] = set()

    for selector in selectors:
        for node in soup.select(selector):
            node_key = id(node)
            if node_key in seen_nodes:
                continue
            seen_nodes.add(node_key)
            value = _claim_value_from_node(node, field=field, labels=labels)
            _append_claim(
                claims,
                seen_claims,
                value=value,
                source=f"selector:{selector}",
            )

    for _, value, source in _all_labeled_values(soup, labels):
        cleaned = _claim_value_from_text(value, field=field)
        _append_claim(
            claims,
            seen_claims,
            value=cleaned,
            source=source,
        )
    return claims


def _claim_value_from_node(
    node: Tag, *, field: str, labels: Iterable[str]
) -> str | list[str] | None:
    if field == "location":
        return _location_text(node)
    if field == "description":
        return _safe_feature_text(node)
    if field == "amenities":
        return _amenity_values_from_node(node)
    value = _value_from_node(node, labels=labels)
    return _claim_value_from_text(value, field=field)


def _claim_value_from_text(value: str | None, *, field: str) -> str | list[str] | None:
    if not value:
        return None
    if field == "location":
        return _location_text(value)
    if field == "description":
        return _safe_feature_string(value)
    if field == "amenities":
        return _amenity_values_from_text(value)
    cleaned = _clean_text(value)
    if cleaned and _contains_sensitive_feature_text(cleaned):
        return None
    return cleaned


def _append_claim(
    claims: list[dict[str, object]],
    seen: set[tuple[str, str]],
    *,
    value: str | list[str] | None,
    source: str,
) -> None:
    if value is None or value == []:
        return
    signature = (source, repr(value))
    if signature in seen:
        return
    seen.add(signature)
    claims.append({"value": value, "source": source})


def _first_claim(
    claims: list[dict[str, object]], *, predicate=None
) -> tuple[object | None, str]:
    for claim in claims:
        value = claim["value"]
        if predicate is None or predicate(value):
            return value, str(claim["source"])
    return None, "missing"


def _all_field_claims(
    *,
    title: str | None,
    title_source: str,
    developer: str | None,
    developer_source: str,
    location_claims: list[dict[str, object]],
    description_claims: list[dict[str, object]],
    status_claims: list[dict[str, object]],
    scale: dict[str, str] | None,
    scale_source: str,
    amenity_claims: list[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    claims = {
        "location": location_claims,
        "description": description_claims,
        "status": status_claims,
        "amenities": amenity_claims,
    }
    if title:
        claims["title"] = [{"value": title, "source": title_source}]
    if developer:
        claims["developer_legal_entity"] = [
            {"value": developer, "source": developer_source}
        ]
    if scale:
        claims["scale"] = [{"value": scale, "source": scale_source}]
    return {
        field: field_claims for field, field_claims in claims.items() if field_claims
    }


def _field_conflicts(
    claims_by_field: dict[str, list[dict[str, object]]],
) -> dict[str, list[dict[str, object]]]:
    conflicts: dict[str, list[dict[str, object]]] = {}
    for field, claims in claims_by_field.items():
        distinct_values = {repr(claim["value"]) for claim in claims}
        if len(distinct_values) > 1:
            conflicts[field] = claims
    return conflicts


def _location_text(node: Tag | str) -> str | None:
    if isinstance(node, Tag):
        clone = deepcopy(node)
        for selector in _MAP_ACTION_SELECTORS:
            for action in clone.select(selector):
                action.decompose()
        text = clone.get_text(" ", strip=True)
    else:
        text = node
    cleaned = _clean_text(text)
    if not cleaned:
        return None
    cleaned = re.sub(r"\s*[,|–-]?\s*xem\s+bản\s+đồ\b", "", cleaned, flags=re.I)
    cleaned = _clean_text(cleaned)
    if not cleaned or _contains_sensitive_feature_text(cleaned):
        return None
    return cleaned


def _safe_feature_text(
    node: Tag, *, preserve_block_boundaries: bool = False
) -> str | None:
    clone = deepcopy(node)
    for selector in _FEATURE_REMOVE_SELECTORS:
        for unwanted in clone.select(selector):
            unwanted.decompose()
    for selector in _MAP_ACTION_SELECTORS:
        for action in clone.select(selector):
            action.decompose()

    lines = _feature_text_lines(clone)
    safe_lines = [
        safe for line in lines if (safe := _safe_feature_line(line)) is not None
    ]
    result = (
        "\n".join(safe_lines)
        if preserve_block_boundaries
        else _clean_text(" ".join(safe_lines))
    )
    return None if result and _contains_sensitive_feature_text(result) else result


def _project_fact_description(soup: BeautifulSoup) -> str | None:
    """Exclude cross-project comparison tables from typed project facts."""

    node = soup.select_one(".js__prj-detail-content")
    if node is None:
        return None
    clone = deepcopy(node)
    for table in clone.select("table"):
        first_row = table.select_one("tr")
        if first_row is None:
            continue
        first_cell = first_row.find(["th", "td"])
        if first_cell is not None and _fold(first_cell.get_text(" ", strip=True)) == (
            "du an"
        ):
            table.decompose()
    return _safe_feature_text(clone, preserve_block_boundaries=True)


def _safe_feature_string(value: str) -> str | None:
    lines = [line for line in re.split(r"[\r\n]+", value) if line.strip()]
    safe_lines = [
        safe for line in lines if (safe := _safe_feature_line(line)) is not None
    ]
    result = _clean_text(" ".join(safe_lines))
    return None if result and _contains_sensitive_feature_text(result) else result


def _feature_text_lines(node: Tag) -> list[str]:
    lines: list[str] = []

    def visit(container: Tag) -> None:
        direct_text: list[str] = []

        def flush() -> None:
            value = _clean_text(" ".join(direct_text))
            if value:
                lines.append(value)
            direct_text.clear()

        for child in container.children:
            if isinstance(child, NavigableString):
                direct_text.append(str(child))
            elif isinstance(child, Tag):
                flush()
                if child.name in _FEATURE_TEXT_BLOCKS:
                    value = _clean_text(child.get_text(" ", strip=True))
                    if value:
                        lines.append(value)
                else:
                    visit(child)
        flush()

    visit(node)
    return lines


def _safe_feature_line(value: str) -> str | None:
    cleaned = _clean_text(value)
    if not cleaned:
        return None
    cleaned = re.sub(r"\s*[,|–-]?\s*xem\s+bản\s+đồ\b", "", cleaned, flags=re.I)
    cleaned = _clean_text(cleaned)
    if not cleaned or _contains_sensitive_feature_text(cleaned):
        return None
    return cleaned


def _contains_sensitive_feature_text(value: str) -> bool:
    folded = _fold(value)
    return bool(
        _CONTACT_TEXT_RE.search(folded)
        or _PHONE_RE.search(value)
        or _EMAIL_RE.search(value)
        or _PRICE_TEXT_RE.search(folded)
        or _MONEY_RE.search(folded)
    )


def _is_clear_status(value: object) -> bool:
    if not isinstance(value, str):
        return False
    folded = _fold(value)
    return not any(placeholder in folded for placeholder in _STATUS_PLACEHOLDERS)


def _canonical_status(
    claims: list[dict[str, object]],
) -> tuple[str | None, str, str | None]:
    usable = [
        claim
        for claim in claims
        if isinstance(claim["value"], str) and _is_clear_status(claim["value"])
    ]
    distinct_values = {" ".join(_fold(str(claim["value"])).split()) for claim in usable}
    if len(distinct_values) > 1:
        return None, "missing", "status_ambiguous"
    if not usable:
        reason = "status_placeholder" if claims else None
        return None, "missing", reason
    claim = usable[0]
    return str(claim["value"]), str(claim["source"]), None


def _amenity_values_from_node(node: Tag) -> list[str] | None:
    items: list[str] = []
    list_items = node.select("li")
    if list_items:
        for item in list_items:
            value = _safe_feature_text(item)
            if value:
                items.extend(_split_values(value))
    else:
        value = _safe_feature_text(node)
        if value:
            items.extend(_split_values(value))
    cleaned = _unique_amenities(items)
    return cleaned or None


def _amenity_values_from_text(value: str) -> list[str] | None:
    safe = _safe_feature_string(value)
    if not safe:
        return None
    cleaned = _unique_amenities(_split_values(safe))
    return cleaned or None


def _unique_amenities(values: Iterable[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = _clean_text(value)
        if not item or _fold(item).rstrip(":-") in _AMENITY_LABELS:
            continue
        if _contains_sensitive_feature_text(item):
            continue
        if item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def _scale(soup: BeautifulSoup) -> tuple[dict[str, str] | None, str]:
    values = _all_labeled_values(soup, _SCALE_LABELS)
    if not values:
        return None, "missing"
    scale: dict[str, str] = {}
    sources: list[str] = []
    for label, value, source in values:
        folded = _fold(label)
        if folded.startswith("quy mo"):
            key = "raw"
        elif "so toa" in folded or "so block" in folded or "so thap" in folded:
            key = "number_of_towers"
        elif "so can ho" in folded:
            key = "number_of_units"
            scale.setdefault("_number_of_units_label", label)
        elif "so can" in folded:
            key = "number_of_units"
            scale.setdefault("_number_of_units_label", label)
        elif "so tang" in folded:
            key = "number_of_floors"
        elif "dien tich khu dat" in folded:
            key = "land_area_raw"
        else:
            key = "raw"
        scale.setdefault(key, value)
        sources.append(source)
    return scale, ";".join(dict.fromkeys(sources))


def _amenities(soup: BeautifulSoup) -> tuple[list[str] | None, str]:
    selectors = (
        '[data-field="amenities"]',
        ".project-amenities",
        ".amenities",
        ".utilities",
    )
    for selector in selectors:
        node = soup.select_one(selector)
        values = _list_values(node) if node else []
        if values:
            return values, f"selector:{selector}"

    values = _all_labeled_values(soup, _AMENITY_LABELS)
    if not values:
        return None, "missing"
    label, value, source = values[0]
    del label
    split = _split_values(value)
    return (split or [value]), source


def _record_field(
    evidence: dict[str, dict[str, object]],
    source_fields: dict[str, str],
    field: str,
    value: str | None,
    source: str,
) -> None:
    if value:
        evidence[field] = {"value": value, "source": source}
        source_fields[field] = source


def _labeled_value(
    soup: BeautifulSoup, labels: Iterable[str]
) -> tuple[str | None, str]:
    values = _all_labeled_values(soup, labels)
    if not values:
        return None, "missing"
    _, value, source = values[0]
    return value, source


def _all_labeled_values(
    soup: BeautifulSoup, labels: Iterable[str]
) -> list[tuple[str, str, str]]:
    wanted = tuple(_fold(label) for label in labels)
    found: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    for row in soup.select(
        "tr, li, dt, dd, dl > div, .item, .info-item, .project-info-item, [data-field]"
    ):
        label, value = _row_label_value(row, wanted)
        if label and value:
            key = (label, value)
            if key not in seen:
                seen.add(key)
                found.append((label, value, "label:" + label))

    for node in soup.find_all(["span", "strong", "b", "label"]):
        label_text = _clean_text(node.get_text(" ", strip=True))
        if not label_text or not _matches_label(label_text, wanted):
            continue
        value = _sibling_value(node)
        if value:
            key = (label_text, value)
            if key not in seen:
                seen.add(key)
                found.append((label_text, value, "label:" + label_text))
    return found


def _row_label_value(
    row: Tag, wanted: tuple[str, ...]
) -> tuple[str | None, str | None]:
    data_field = _clean_text(row.get("data-field"))
    if data_field and _matches_label(data_field, wanted):
        value = _value_from_node(row, labels=wanted)
        return data_field, value

    label_node = row.select_one("th, dt, .label, [class*='label']")
    label_text = (
        _clean_text(label_node.get_text(" ", strip=True)) if label_node else None
    )
    if label_text is None:
        label_text = _clean_text(
            row.select_one("strong, b").get_text(" ", strip=True)
            if row.select_one("strong, b")
            else None
        )
    if not label_text or not _matches_label(label_text, wanted):
        return None, None

    value_node = row.select_one(".value, [class*='value'], dd, td[itemprop='value']")
    if value_node is None:
        value_node = row.select_one("td")
        if value_node is label_node:
            value_node = None
    value = _clean_text(value_node.get_text(" ", strip=True)) if value_node else None
    if not value:
        value = _strip_label(row.get_text(" ", strip=True), label_text)
    return label_text, value


def _value_from_node(node: Tag | None, *, labels: Iterable[str]) -> str | None:
    if node is None:
        return None
    value_node = node.select_one(
        ".value, [class*='value'], dd, [data-value], [data-content]"
    )
    if value_node is not None and value_node is not node:
        value = _clean_text(
            value_node.get("data-value")
            or value_node.get("data-content")
            or value_node.get_text(" ", strip=True)
        )
        if value:
            return value
    text = _clean_text(node.get_text(" ", strip=True))
    for label in labels:
        text = _strip_label(text, label)
    return text


def _sibling_value(node: Tag) -> str | None:
    for sibling in node.find_next_siblings():
        value = _clean_text(sibling.get_text(" ", strip=True))
        if value:
            return value
    parent = node.parent
    if isinstance(parent, Tag):
        children = [child for child in parent.find_all(recursive=False)]
        try:
            index = children.index(node)
        except ValueError:
            index = -1
        if index >= 0:
            for sibling in children[index + 1 :]:
                value = _clean_text(sibling.get_text(" ", strip=True))
                if value:
                    return value
        return _strip_label(
            parent.get_text(" ", strip=True), node.get_text(" ", strip=True)
        )
    return None


def _list_values(node: Tag | None) -> list[str]:
    if node is None:
        return []
    values = [
        value
        for child in node.select("li")
        if (value := _clean_text(child.get_text(" ", strip=True)))
    ]
    if values:
        return list(dict.fromkeys(values))
    return _split_values(_clean_text(node.get_text(" ", strip=True)))


def _split_values(value: str | None) -> list[str]:
    if not value:
        return []
    return list(
        dict.fromkeys(
            item.strip()
            for item in re.split(r"[\n;|•]+|\s*,\s*", value)
            if item.strip()
        )
    )


def _parents(node: Tag, *, limit: int) -> list[Tag]:
    values: list[Tag] = []
    current = node.parent
    while isinstance(current, Tag) and len(values) < limit:
        values.append(current)
        current = current.parent
    return values


def _matches_label(value: str, wanted: tuple[str, ...]) -> bool:
    folded = _fold(value).rstrip(":-")
    return any(folded == label for label in wanted)


def _strip_label(value: str | None, label: str) -> str | None:
    if not value:
        return None
    result = value.strip()
    pattern = re.compile(r"^\s*" + re.escape(label) + r"\s*[:\-]?\s*", re.I)
    stripped = pattern.sub("", result, count=1)
    return _clean_text(stripped)


def _is_generic_name(value: str) -> bool:
    return _fold(value).rstrip(":-") in _GENERIC_NAMES


def _looks_like_project_card(node: Tag) -> bool:
    if node.name in {"article", "li"}:
        return True
    class_value = node.get("class") or []
    if isinstance(class_value, list | tuple):
        class_text = " ".join(str(value) for value in class_value)
    else:
        class_text = str(class_value)
    marker = " ".join(
        value for value in (class_text, node.get("id"), node.get("data-role")) if value
    )
    folded = _fold(marker)
    return any(token in folded for token in ("card", "project", "item"))


def _clean_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.replace("\xa0", " ").split()).strip()
    return cleaned or None


def _fold(value: str | None) -> str:
    normalized = unicodedata.normalize("NFKD", value or "")
    folded = "".join(char for char in normalized if not unicodedata.combining(char))
    return folded.lower().replace("đ", "d").replace("Đ", "D")
