"""Audit stored project HTML against frozen parser output, without network access."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from avm.parsing.batdongsan_project import (
    _CONTACT_TEXT_RE,
    _EMAIL_RE,
    _MONEY_RE,
    _PHONE_RE,
    _PRICE_TEXT_RE,
    _fold,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / (
    "data/quality/"
    "batdongsan_project_snapshot_manifest_frozen_20260930_dc9217d1dd96.json"
)
DEFAULT_RECORDS = (
    ROOT
    / (
        "data/processed/"
        "batdongsan_project_source_records_batdongsan-project-v0.4.0"
        "__20260930_dc9217d1dd96.json"
    )
)
DEFAULT_SNAPSHOT_ROOT = ROOT / "data/raw/project_html"
DEFAULT_OUTPUT = (
    ROOT / "data/quality/batdongsan_project_parser_audit_v0.4.0_1162.json"
)
SCHEMA_VERSION = "batdongsan-project-parser-audit-v3"
PROJECT_ID_RE = re.compile(r"-pj(?P<id>\d+)(?:\.html)?/?$", re.IGNORECASE)
DETAIL_FIELDS = (
    "title",
    "location",
    "developer_legal_entity",
    "description",
    "status",
    "scale",
    "amenities",
)
FEATURE_FIELDS = ("description", "amenities")
FIELD_LABELS = {
    "location": ("địa chỉ", "vị trí", "địa điểm", "location", "address"),
    "developer_legal_entity": (
        "chủ đầu tư",
        "chủ đầu tư pháp lý",
        "legal developer",
        "legal investor",
        "investor legal entity",
    ),
    "description": ("mô tả", "thông tin dự án", "description"),
    "status": ("tình trạng", "trạng thái", "tiến độ", "status", "progress"),
    "scale": (
        "quy mô",
        "số tòa",
        "số block",
        "số tháp",
        "số căn",
        "số căn hộ",
        "số tầng",
        "diện tích khu đất",
    ),
    "amenities": ("tiện ích", "amenities", "utilities"),
}
FIELD_SELECTORS = {
    "title": (
        "main h1",
        "article h1",
        "h1",
        'meta[property="og:title"]',
        'meta[name="title"]',
        "title",
    ),
    "location": (
        ".re__project-address",
        '[data-field="location"]',
        '[data-field="address"]',
        ".project-location",
        ".project-address",
        ".re__prj-address",
        "address",
    ),
    "developer_legal_entity": (
        '[data-field="developer"]',
        '[data-field="investor"]',
        ".project-developer",
        ".project-investor",
        ".developer",
        ".investor",
    ),
    "description": (
        ".js__prj-detail-content",
        ".re__detail-content",
        '[data-field="description"]',
        ".project-description",
        ".project-overview",
        ".description",
    ),
    "status": (
        ".re__prj-tag-info",
        '[data-field="status"]',
        ".project-status",
        ".project-progress",
        ".status",
    ),
    "scale": ('[data-field="scale"]',),
    "amenities": (
        ".re__prj-facilities",
        '[data-field="amenities"]',
        ".project-amenities",
        ".amenities",
        ".utilities",
    ),
}

PROJECT_FIELDS = (
    "construction_start_year",
    "completion_year",
    "handover_year",
    "num_towers",
    "num_floors",
    "total_units",
    "land_area",
    "address",
)
PROJECT_FIELD_STATUSES = (
    "parsed",
    "present_structured_not_parsed",
    "present_text_candidate",
    "present_ambiguous",
    "source_placeholder",
    "source_missing_after_scan",
    "filtered",
)
PROJECT_FIELD_LABELS = {
    "construction_start_year": (
        "khoi cong",
        "nam khoi cong",
        "thoi gian khoi cong",
        "bat dau xay dung",
        "nam bat dau xay dung",
    ),
    "completion_year": (
        "nam hoan thanh",
        "thoi gian hoan thanh",
        "ngay hoan thanh",
        "nam hoan thien",
        "thoi gian hoan thien",
    ),
    "handover_year": (
        "nam ban giao",
        "thoi gian ban giao",
        "ngay ban giao",
        "ban giao",
    ),
    "num_towers": ("so toa", "so block", "so thap", "quy mo", "number of towers"),
    "num_floors": (
        "so tang",
        "so tang cao",
        "tong so tang",
        "quy mo",
        "number of floors",
    ),
    "total_units": (
        "so can",
        "so can ho",
        "tong so can",
        "tong so can ho",
        "quy mo",
        "number of units",
    ),
    "land_area": (
        "dien tich khu dat",
        "dien tich dat",
        "quy mo khu dat",
        "total land area",
    ),
    "address": ("dia chi", "vi tri", "dia diem", "location", "address"),
}
PROJECT_FIELD_LABEL_LOOKUP = {
    field: frozenset(
        _fold(label).rstrip(":-").strip().casefold() for label in labels
    )
    for field, labels in PROJECT_FIELD_LABELS.items()
}
PROJECT_FIELD_SELECTORS = {
    "address": FIELD_SELECTORS["location"],
    "construction_start_year": ('[data-field="construction_start_year"]',),
    "completion_year": ('[data-field="completion_year"]',),
    "handover_year": ('[data-field="handover_year"]',),
    "num_towers": ('[data-field="num_towers"]',),
    "num_floors": ('[data-field="num_floors"]',),
    "total_units": ('[data-field="total_units"]',),
    "land_area": ('[data-field="land_area"]',),
}
_YEAR = r"(?<!\d)(?:19\d{2}|20\d{2})(?!\d)"
_NUMBER = r"\d[\d.,]*(?:\s*[-–]\s*\d[\d.,]*)?"
PROJECT_TEXT_PATTERNS = {
    "construction_start_year": re.compile(
        rf"(?:khoi cong|bat dau xay dung|xay dung|thi cong)[^.!?;\n]{{0,100}}?"
        rf"(?P<candidate>{_YEAR})|(?P<candidate_before>{_YEAR})"
        rf"[^.!?;\n]{{0,100}}?(?:khoi cong|bat dau xay dung|xay dung|thi cong)"
    ),
    "completion_year": re.compile(
        rf"(?:hoan thanh|hoan thien|dua vao su dung|cat noc)"
        rf"[^.!?;\n]{{0,100}}?(?P<candidate>{_YEAR})|"
        rf"(?P<candidate_before>{_YEAR})[^.!?;\n]{{0,100}}?"
        rf"(?:hoan thanh|hoan thien|dua vao su dung|cat noc)"
    ),
    "handover_year": re.compile(
        rf"(?:ban giao|nhan ban giao)[^.!?;\n]{{0,100}}?(?P<candidate>{_YEAR})|"
        rf"(?P<candidate_before>{_YEAR})[^.!?;\n]{{0,100}}?(?:ban giao|nhan ban giao)"
    ),
    "num_towers": re.compile(
        rf"(?P<candidate>{_NUMBER})\s*(?:toa|block|thap|tower)s?\b"
    ),
    "num_floors": re.compile(
        rf"(?P<candidate>{_NUMBER})\s*(?:tang|lau|floor|storey)s?\b"
    ),
    "total_units": re.compile(
        rf"(?P<candidate>{_NUMBER})\s*(?:can(?:\s+ho)?|unit(?:s)?)\b"
    ),
    "land_area": re.compile(
        rf"(?:dien tich (?:khu )?dat|quy mo khu dat|total land area)"
        rf"[^.!?;\n]{{0,80}}?(?P<candidate>{_NUMBER}\s*(?:m2|m²|ha))|"
        rf"(?P<candidate_before>{_NUMBER}\s*(?:m2|m²|ha))"
        rf"[^.!?;\n]{{0,80}}?(?:dien tich (?:khu )?dat|quy mo khu dat|total land area)"
    ),
    "address": re.compile(r"(?!)"),
}
_PLACEHOLDER_RE = re.compile(
    r"^(?:-|--|n/?a|na|none|unknown|dang cap nhat|chua cap nhat|"
    r"chua co thong tin|chua xac dinh|updating|not available)$"
)
_RELATED_SCOPE_RE = re.compile(
    r"(?:related|similar|recommend|suggest|carousel|swiper|project[-_ ]?card|"
    r"re__prj[-_ ]?item|search[-_ ]?result|listing[-_ ]?item)",
    re.IGNORECASE,
)
_TEXT_REGION_SELECTORS = (
    ("description", ".js__prj-detail-content"),
    ("description", ".re__detail-content"),
    ("description", '[data-field="description"]'),
    ("description", ".project-description"),
    ("description", ".project-overview"),
    ("scale", "#tab-info"),
    ("scale", ".re__project-attr"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _node_text(node: Tag | None) -> str:
    return " ".join(node.get_text(" ", strip=True).split()) if node else ""


def _has_value(value: object) -> bool:
    if value is None or value == [] or value == {} or value == "":
        return False
    return True


def _status_review_reasons(row: dict[str, object]) -> list[str]:
    review_reasons = row.get("field_review_reasons")
    if not isinstance(review_reasons, dict):
        return []
    status_reasons = review_reasons.get("status")
    return status_reasons if isinstance(status_reasons, list) else []


def _field_claims(row: dict[str, object], field: str) -> list[dict[str, object]]:
    claims_by_field = row.get("field_claims")
    if not isinstance(claims_by_field, dict):
        return []
    claims = claims_by_field.get(field)
    return claims if isinstance(claims, list) else []


def _field_conflicts(row: dict[str, object], field: str) -> list[dict[str, object]]:
    conflicts_by_field = row.get("field_conflicts")
    if not isinstance(conflicts_by_field, dict):
        return []
    conflicts = conflicts_by_field.get(field)
    return conflicts if isinstance(conflicts, list) else []


def _value_sensitive_categories(value: str) -> list[str]:
    patterns = {
        "contact": lambda: bool(_CONTACT_TEXT_RE.search(_fold(value))),
        "phone": lambda: bool(_PHONE_RE.search(value)),
        "email": lambda: bool(_EMAIL_RE.search(value)),
        "price_keyword": lambda: bool(_PRICE_TEXT_RE.search(_fold(value))),
        "money": lambda: bool(_MONEY_RE.search(_fold(value))),
    }
    return [category for category, matches in patterns.items() if matches()]


def _source_label_values(soup: BeautifulSoup) -> set[str]:
    values: set[str] = set()
    for node in soup.select(
        "dt, th, label, .label, [class*='label'], span, strong, b, [data-field]"
    ):
        data_field = node.get("data-field")
        if data_field:
            values.add(_fold(str(data_field)).rstrip(":-"))
        text = _node_text(node)
        if text:
            values.add(_fold(text).rstrip(":-"))
    return values


def _source_signals(soup: BeautifulSoup) -> dict[str, dict[str, object]]:
    signals: dict[str, dict[str, object]] = {}
    source_labels = _source_label_values(soup)
    for field, selectors in FIELD_SELECTORS.items():
        root = soup.select_one(".project-main-info") if field == "status" else None
        nodes = (root or soup).select(", ".join(selectors))
        selector_node_count = sum(bool(_node_text(node)) for node in nodes)
        wanted = {_fold(label).rstrip(":-") for label in FIELD_LABELS.get(field, ())}
        label_present = bool(wanted & source_labels)
        signals[field] = {
            "selector_node_count": selector_node_count,
            "label_present": label_present,
            "any_source_signal": bool(selector_node_count or label_present),
        }
    return signals


def _project_field_value(row: dict[str, object], field: str) -> object:
    if field in row:
        value = row.get(field)
        return value if _has_value(value) else None

    # v0.2.x records used location and scale subkeys for these fields.
    value = None
    legacy_field = {
        "address": ("location",),
        "num_towers": ("scale", "number_of_towers"),
        "num_floors": ("scale", "number_of_floors"),
        "total_units": ("scale", "number_of_units"),
        "land_area": ("scale", "land_area_raw"),
    }.get(field)
    if legacy_field and legacy_field[0] == "scale":
        scale = row.get("scale")
        if isinstance(scale, dict):
            value = scale.get(legacy_field[1])
    elif legacy_field:
        value = row.get(legacy_field[0])
    return value if _has_value(value) else None


def _project_field_claims(
    row: dict[str, object], field: str
) -> list[dict[str, object]]:
    claims = _field_claims(row, field)
    return [claim for claim in claims if isinstance(claim, dict)]


def _project_field_review_reasons(row: dict[str, object], field: str) -> list[str]:
    review_reasons = row.get("field_review_reasons")
    if not isinstance(review_reasons, dict):
        return []
    reasons = review_reasons.get(field)
    if isinstance(reasons, str):
        return [reasons]
    if not isinstance(reasons, list):
        return []
    return [str(reason) for reason in reasons]


def _project_field_marker(row: dict[str, object], field: str) -> str | None:
    statuses = row.get("field_extraction_status")
    if not isinstance(statuses, dict):
        return None
    marker = statuses.get(field)
    if isinstance(marker, dict):
        marker = marker.get("status") or marker.get("code")
    return str(marker) if isinstance(marker, str) else None


def _filtered_marker_present(
    row: dict[str, object], field: str, marker: str | None, reasons: list[str]
) -> bool:
    if marker and marker.casefold() == "filtered":
        return True
    if any("filtered" in reason.casefold() for reason in reasons):
        return True
    return any(
        claim.get("filtered") is True for claim in _project_field_claims(row, field)
    )


def _is_source_placeholder(value: object) -> bool:
    if not isinstance(value, str):
        return False
    folded = " ".join(_fold(value).strip().casefold().split())
    return bool(_PLACEHOLDER_RE.fullmatch(folded))


def _has_related_ancestor(node: Tag) -> bool:
    current: Tag | None = node
    while isinstance(current, Tag):
        marker_parts = [
            str(current.get("id") or ""),
            str(current.get("data-role") or ""),
        ]
        classes = current.get("class") or []
        marker_parts.extend(str(value) for value in classes)
        if _RELATED_SCOPE_RE.search(" ".join(marker_parts)):
            return True
        current = current.parent if isinstance(current.parent, Tag) else None
    return False


def _field_label_matches(value: str, field: str) -> bool:
    folded = _fold(value).rstrip(":-").strip().casefold()
    return folded in PROJECT_FIELD_LABEL_LOOKUP[field]


def _structured_value(
    row: Tag, label_node: Tag | None, field: str
) -> tuple[str, str] | None:
    value_node = row.select_one(
        ".value, [class*='value'], dd, td[itemprop='value'], "
        "[data-value], [data-content]"
    )
    if value_node is not None and value_node is not label_node:
        value = (
            value_node.get("data-value")
            or value_node.get("data-content")
            or _node_text(value_node)
        )
    else:
        value = ""
    if not value and label_node is not None:
        for sibling in label_node.find_next_siblings():
            value = _node_text(sibling)
            if value:
                break
    if not value and label_node is not None:
        label_text = _node_text(label_node)
        row_text = _node_text(row)
        if label_text and row_text:
            value = re.sub(
                r"^\s*" + re.escape(label_text) + r"\s*[:\-]?\s*",
                "",
                row_text,
                count=1,
                flags=re.IGNORECASE,
            )
    if not value:
        return None
    label = (
        _node_text(label_node)
        if label_node is not None
        else str(row.get("data-field", ""))
    )
    source = "data-field:" + label if row.has_attr("data-field") else "label:" + label
    return " ".join(str(value).split()), source


def _structured_field_candidates(
    soup: BeautifulSoup, field: str
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    roots = soup.select(
        "#tab-info, .re__project-attr, .project-info, .project-attributes, "
        "[data-role='project-info']"
    )
    if not roots:
        root = soup.body or soup
        roots = [root]
    rows = soup.select(
        "tr, li, dt, dl > div, .item, .info-item, .project-info-item, "
        ".re__project-box-item, [data-field]"
    )
    for row in rows:
        if _has_related_ancestor(row) or not any(
            root is row or root in row.parents for root in roots
        ):
            continue
        data_field = str(row.get("data-field") or "")
        label_node = row.select_one("th, dt, .label, [class*='label']")
        if label_node is None:
            label_node = row.select_one("strong, b, label")
        label_text = _node_text(label_node) if label_node is not None else data_field
        if not label_text:
            continue
        matches = _field_label_matches(label_text, field) or (
            _fold(data_field).strip().casefold() == field.casefold()
        )
        if not matches:
            continue
        found = _structured_value(row, label_node, field)
        if found is None:
            continue
        raw, source = found
        if _fold(label_text).strip().casefold() == "quy mo":
            match = PROJECT_TEXT_PATTERNS[field].search(_fold(raw).casefold())
            if match is None:
                continue
            raw_candidate = next((group for group in match.groups() if group), raw)
        else:
            raw_candidate = raw
        candidates.append(
            {
                "raw": raw[:240],
                "normalized_candidate": _fold(raw_candidate).strip(),
                "source": source[:120],
                "rule_id": "html.structured_label.v1",
                "scope": "project_main_structured",
                "temporal_status": "unknown",
            }
        )

    for selector in PROJECT_FIELD_SELECTORS.get(field, ()):
        for node in soup.select(selector):
            if _has_related_ancestor(node):
                continue
            value = _node_text(node)
            if not value:
                value = str(node.get("content") or node.get("data-value") or "")
            if value:
                candidates.append(
                    {
                        "raw": value[:240],
                        "normalized_candidate": _fold(value).strip(),
                        "source": "selector:" + selector,
                        "rule_id": "html.structured_selector.v1",
                        "scope": "project_main_structured",
                        "temporal_status": "unknown",
                    }
                )

    deduped: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        key = (str(candidate["source"]), str(candidate["normalized_candidate"]))
        if key not in seen:
            seen.add(key)
            deduped.append(candidate)
    return deduped


def _field_text_regions(soup: BeautifulSoup) -> list[tuple[str, Tag]]:
    regions: list[tuple[str, Tag]] = []
    seen: set[int] = set()
    for scope, selector in _TEXT_REGION_SELECTORS:
        for node in soup.select(selector):
            if _has_related_ancestor(node) or id(node) in seen:
                continue
            seen.add(id(node))
            regions.append((scope, node))
    if not regions:
        root = soup.body or soup
        if isinstance(root, Tag):
            regions.append(("project_page_fallback", root))
    return regions


def _in_comparison_table(node: Tag) -> bool:
    for table in node.parents:
        if not isinstance(table, Tag) or table.name != "table":
            continue
        first_row = table.select_one("tr")
        first_cell = first_row.find(["th", "td"]) if first_row else None
        if first_cell is not None and _fold(first_cell.get_text(" ", strip=True)) == (
            "du an"
        ):
            return True
    return False


def _project_region_text(region: Tag) -> str:
    parts: list[str] = []
    for descendant in region.descendants:
        if not isinstance(descendant, NavigableString):
            continue
        parent = descendant.parent
        if (
            not isinstance(parent, Tag)
            or _has_related_ancestor(parent)
            or _in_comparison_table(parent)
        ):
            continue
        if parent.name in {
            "script",
            "style",
            "noscript",
            "iframe",
            "form",
            "nav",
            "footer",
        }:
            continue
        text = " ".join(str(descendant).split())
        folded = _fold(text)
        if text and not (_PRICE_TEXT_RE.search(folded) or _MONEY_RE.search(folded)):
            parts.append(text)
    return " ".join(parts)


def _temporal_status(text: str) -> str:
    folded = _fold(text).casefold()
    if any(
        term in folded
        for term in ("du kien", "ke hoach", "se ban", "se hoan", "duoc du kien")
    ):
        return "planned"
    if any(
        term in folded
        for term in ("da ban giao", "da hoan thanh", "da dua vao", "da khoi cong")
    ):
        return "actual"
    return "unknown"


def _text_field_candidates(soup: BeautifulSoup, field: str) -> list[dict[str, object]]:
    pattern = PROJECT_TEXT_PATTERNS[field]
    candidates: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()
    for scope, region in _field_text_regions(soup):
        if _has_related_ancestor(region):
            continue
        text = _project_region_text(region)
        if not text:
            continue
        # Split by sentence before matching so unrelated paragraphs don't combine.
        for sentence in re.split(r"(?<=[.!?])\s+|\s*;\s*|\n+", text):
            sentence = " ".join(sentence.split())
            if not sentence or len(sentence) > 500:
                continue
            match = pattern.search(_fold(sentence).casefold())
            if not match:
                continue
            normalized = next(
                (group for group in match.groups() if group),
                match.group(0),
            )
            normalized = " ".join(str(normalized).split())
            key = (normalized, sentence, scope)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                {
                    "raw": sentence[:240],
                    "normalized_candidate": normalized[:100],
                    "source": "html_text",
                    "rule_id": f"html.text_candidate.{field}.v1",
                    "scope": scope,
                    "temporal_status": _temporal_status(sentence),
                }
            )
    return candidates


def _prepare_project_field_scan(soup: BeautifulSoup) -> dict[str, object]:
    """Scan common DOM regions once and cache evidence for all target fields."""
    roots = soup.select(
        "#tab-info, .re__project-attr, .project-info, .project-attributes, "
        "[data-role='project-info']"
    )
    if not roots:
        roots = [soup.body or soup]
    rows = soup.select(
        "tr, li, dt, dl > div, .item, .info-item, .project-info-item, "
        ".re__project-box-item, [data-field]"
    )
    row_details: list[tuple[str, str, str, str]] = []
    all_field_labels = set().union(*PROJECT_FIELD_LABEL_LOOKUP.values())
    for row in rows:
        if _has_related_ancestor(row) or _in_comparison_table(row) or not any(
            root is row or root in row.parents for root in roots
        ):
            continue
        data_field = str(row.get("data-field") or "")
        label_node = row.select_one("th, dt, .label, [class*='label']")
        if label_node is None:
            label_node = row.select_one("strong, b, label")
        label_text = _node_text(label_node) if label_node is not None else data_field
        if not label_text:
            continue
        folded_label = _fold(label_text).rstrip(":-").strip().casefold()
        folded_data_field = _fold(data_field).strip().casefold()
        if (
            folded_label not in all_field_labels
            and folded_data_field not in PROJECT_FIELDS
        ):
            continue
        found = _structured_value(row, label_node, "")
        if found is None:
            continue
        raw, source = found
        row_details.append((label_text, data_field, raw, source))

    structured: dict[str, list[dict[str, object]]] = {
        field: [] for field in PROJECT_FIELDS
    }
    for field in PROJECT_FIELDS:
        candidates: list[dict[str, object]] = []
        for label_text, data_field, raw, source in row_details:
            matches = _field_label_matches(label_text, field) or (
                _fold(data_field).strip().casefold() == field.casefold()
            )
            if not matches:
                continue
            if _fold(label_text).strip().casefold() == "quy mo":
                match = PROJECT_TEXT_PATTERNS[field].search(_fold(raw).casefold())
                if match is None:
                    continue
                raw_candidate = next((group for group in match.groups() if group), raw)
            else:
                raw_candidate = raw
            candidates.append(
                {
                    "raw": raw[:240],
                    "normalized_candidate": _fold(raw_candidate).strip(),
                    "source": source[:120],
                    "rule_id": "html.structured_label.v1",
                    "scope": "project_main_structured",
                    "temporal_status": "unknown",
                }
            )

        for selector in PROJECT_FIELD_SELECTORS.get(field, ()):
            for node in soup.select(selector):
                if _has_related_ancestor(node):
                    continue
                value = _node_text(node)
                if not value:
                    value = str(node.get("content") or node.get("data-value") or "")
                if value:
                    candidates.append(
                        {
                            "raw": value[:240],
                            "normalized_candidate": _fold(value).strip(),
                            "source": "selector:" + selector,
                            "rule_id": "html.structured_selector.v1",
                            "scope": "project_main_structured",
                            "temporal_status": "unknown",
                        }
                    )

        deduped: list[dict[str, object]] = []
        seen: set[tuple[str, str]] = set()
        for candidate in candidates:
            key = (
                str(candidate["source"]),
                str(candidate["normalized_candidate"]),
            )
            if key not in seen:
                seen.add(key)
                deduped.append(candidate)
        structured[field] = deduped

    text_regions = _field_text_regions(soup)
    scanned_regions = [scope for scope, _ in text_regions]
    text_chunks: list[tuple[str, str]] = []
    for scope, region in text_regions:
        if _has_related_ancestor(region):
            continue
        text = _project_region_text(region)
        if not text:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|\s*;\s*|\n+", text):
            sentence = " ".join(sentence.split())
            if sentence and len(sentence) <= 500:
                text_chunks.append((scope, sentence))

    text_candidates: dict[str, list[dict[str, object]]] = {
        field: [] for field in PROJECT_FIELDS
    }
    for field in PROJECT_FIELDS:
        pattern = PROJECT_TEXT_PATTERNS[field]
        seen_text: set[tuple[str, str, str]] = set()
        for scope, sentence in text_chunks:
            match = pattern.search(_fold(sentence).casefold())
            if not match:
                continue
            normalized = next(
                (group for group in match.groups() if group),
                match.group(0),
            )
            normalized = " ".join(str(normalized).split())
            key = (normalized, sentence, scope)
            if key in seen_text:
                continue
            seen_text.add(key)
            text_candidates[field].append(
                {
                    "raw": sentence[:240],
                    "normalized_candidate": normalized[:100],
                    "source": "html_text",
                    "rule_id": f"html.text_candidate.{field}.v1",
                    "scope": scope,
                    "temporal_status": _temporal_status(sentence),
                }
            )

    return {
        "structured": structured,
        "text": text_candidates,
        "scanned_regions": scanned_regions,
    }


def _parser_claim_evidence(
    row: dict[str, object], field: str
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    structured: list[dict[str, object]] = []
    text: list[dict[str, object]] = []
    for claim in _project_field_claims(row, field):
        raw_value = claim.get("raw", claim.get("value"))
        raw = " ".join(str(raw_value or "").split())
        source = str(claim.get("source", "parser:field_claims"))
        scope = str(claim.get("scope", "unknown"))
        candidate = {
            "raw": raw[:240],
            "normalized_candidate": str(
                claim.get(
                    "normalized_candidate",
                    claim.get("candidate", claim.get("value", "")),
                )
            )[:120],
            "source": source[:120],
            "rule_id": str(claim.get("rule_id", "parser.field_claim"))[:120],
            "scope": scope[:120],
            "temporal_status": str(claim.get("temporal_status", "unknown"))[:40],
        }
        folded_source_scope = _fold(source + " " + scope).casefold()
        source_folded = source.casefold()
        text_scoped = any(
            token in folded_source_scope
            for token in ("description", "narrative", "text_candidate")
        ) or source_folded in {"description", "html_text"} or any(
            source_folded.startswith(f"selector:{selector}".casefold())
            for selector in FIELD_SELECTORS["description"]
        )
        if not text_scoped and (
            source.casefold().startswith(
                ("label:", "selector:", "data-field:", "scale.")
            )
            or "structured" in folded_source_scope
        ):
            structured.append(candidate)
        else:
            text.append(candidate)
    return structured, text


def _redact_report_value(value: object) -> object:
    """Remove contact details from emitted evidence while keeping raw inputs intact."""
    if isinstance(value, str):
        redacted = _PHONE_RE.sub("[PHONE REDACTED]", value)
        return _EMAIL_RE.sub("[EMAIL REDACTED]", redacted)
    if isinstance(value, list):
        return [_redact_report_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_report_value(item) for key, item in value.items()}
    return value


def _distinct_candidates(candidates: list[dict[str, object]], field: str) -> set[str]:
    values: set[str] = set()
    for candidate in candidates:
        value = str(candidate.get("normalized_candidate", "")).strip().casefold()
        if not value or _is_source_placeholder(candidate.get("raw")):
            continue
        if field != "address":
            numbers = re.findall(
                r"\d+(?:[.,]\d+)*(?:\s*[-–]\s*\d+(?:[.,]\d+)*)?", value
            )
            value = "|".join(numbers) if numbers else value
        values.add(value)
    return values


def _classify_project_field(
    row: dict[str, object],
    field: str,
    soup: BeautifulSoup,
    *,
    scan_complete: bool,
    scan_cache: dict[str, object] | None = None,
) -> dict[str, object]:
    parsed_value = _project_field_value(row, field)
    marker = _project_field_marker(row, field)
    reasons = _project_field_review_reasons(row, field)
    parser_structured, parser_text = _parser_claim_evidence(row, field)
    if scan_cache is None:
        html_structured = _structured_field_candidates(soup, field)
        html_text = _text_field_candidates(soup, field)
        scanned_regions = [scope for scope, _ in _field_text_regions(soup)]
    else:
        structured_by_field = scan_cache["structured"]
        text_by_field = scan_cache["text"]
        html_structured = structured_by_field[field]
        html_text = text_by_field[field]
        scanned_regions = scan_cache["scanned_regions"]
    structured = parser_structured + html_structured
    text = parser_text + html_text
    claims = _project_field_claims(row, field)
    conflicts_by_field = row.get("field_conflicts")
    conflicts = (
        conflicts_by_field.get(field) if isinstance(conflicts_by_field, dict) else None
    )
    filtered = _filtered_marker_present(row, field, marker, reasons)
    marker_folded = marker.casefold() if marker else ""
    placeholder_reason = any("placeholder" in reason.casefold() for reason in reasons)
    ambiguous_reason = any(
        "ambiguous" in reason.casefold() or "conflict" in reason.casefold()
        for reason in reasons
    )

    all_candidates = structured + text
    placeholders = [
        candidate
        for candidate in all_candidates
        if _is_source_placeholder(candidate.get("raw"))
        or _is_source_placeholder(candidate.get("normalized_candidate"))
    ]
    non_placeholders = [
        candidate for candidate in all_candidates if candidate not in placeholders
    ]
    distinct_values = _distinct_candidates(all_candidates, field)
    ambiguous = (
        marker_folded in {"present_ambiguous", "ambiguous"}
        or ambiguous_reason
        or bool(conflicts)
        or len(distinct_values) > 1
        or bool(placeholders and non_placeholders)
    )

    if _has_value(parsed_value):
        status = "parsed"
    elif filtered:
        status = "filtered"
    elif ambiguous:
        status = "present_ambiguous"
    elif (
        marker_folded == "source_placeholder"
        or placeholder_reason
        or (placeholders and not non_placeholders)
    ):
        status = "source_placeholder"
    elif marker_folded == "present_structured_not_parsed" or structured:
        status = "present_structured_not_parsed"
    elif marker_folded == "present_text_candidate" or text:
        status = "present_text_candidate"
    elif scan_complete:
        status = "source_missing_after_scan"
    else:
        # An incomplete scan is never reported as source-missing.
        status = "present_ambiguous"

    evidence = []
    evidence_seen: set[tuple[str, str, str]] = set()
    for candidate in all_candidates:
        key = (
            str(candidate.get("source", "")),
            str(candidate.get("normalized_candidate", "")),
            str(candidate.get("raw", "")),
        )
        if key not in evidence_seen:
            evidence_seen.add(key)
            evidence.append(_redact_report_value(candidate))
    field_evidence = row.get("field_evidence")
    parsed_evidence = (
        field_evidence.get(field) if isinstance(field_evidence, dict) else None
    )
    return {
        "status": status,
        "parsed_value": _redact_report_value(parsed_value),
        "parser_extraction_status": marker,
        "review_reasons": reasons,
        "claim_count": len(claims),
        "parsed_evidence": _redact_report_value(parsed_evidence),
        "candidates": evidence[:25],
        "scan_complete": scan_complete,
        "scanned_regions": scanned_regions,
    }


def _raw_field_text(soup: BeautifulSoup, field: str) -> str:
    selectors = FIELD_SELECTORS.get(field, ())
    if not selectors:
        return ""
    return " ".join(
        text for node in soup.select(", ".join(selectors)) if (text := _node_text(node))
    )


def _sensitive_categories(row: dict[str, object]) -> dict[str, list[str]]:
    values_by_field: dict[str, list[str]] = {
        "title": [row["title"]] if isinstance(row.get("title"), str) else [],
        "location": [row["location"]] if isinstance(row.get("location"), str) else [],
        "description": [row["description"]]
        if isinstance(row.get("description"), str)
        else [],
        "amenities": [
            value for value in row.get("amenities", []) if isinstance(value, str)
        ]
        if isinstance(row.get("amenities"), list)
        else [],
    }
    matches: dict[str, list[str]] = {}
    for field, values in values_by_field.items():
        categories = sorted(
            {
                category
                for value in values
                for category in _value_sensitive_categories(value)
            }
        )
        if categories:
            matches[field] = categories
    return matches


def _sensitive_summary(details: list[dict[str, object]]) -> dict[str, object]:
    by_field: dict[str, Counter[str]] = {}
    records_with_sensitive: Counter[str] = Counter()
    feature_value_count = 0
    feature_match_count = 0
    feature_records_with_match = 0

    for row in details:
        matches = _sensitive_categories(row)
        for field, categories in matches.items():
            by_field.setdefault(field, Counter()).update(categories)
            records_with_sensitive[field] += 1
        feature_values = [
            value
            for field in FEATURE_FIELDS
            for value in (
                [row.get(field)]
                if isinstance(row.get(field), str)
                else row.get(field, [])
                if isinstance(row.get(field), list)
                else []
            )
            if isinstance(value, str)
        ]
        feature_value_count += len(feature_values)
        feature_matches = _sensitive_categories(
            {
                "description": row.get("description"),
                "amenities": row.get("amenities"),
            }
        )
        feature_categories = [
            category
            for categories in feature_matches.values()
            for category in categories
        ]
        feature_match_count += len(feature_categories)
        feature_records_with_match += bool(feature_categories)

    return {
        "by_field_category": {
            field: dict(sorted(counts.items()))
            for field, counts in sorted(by_field.items())
        },
        "records_by_field": dict(sorted(records_with_sensitive.items())),
        "feature_fields": list(FEATURE_FIELDS),
        "feature_text_values_scanned": feature_value_count,
        "feature_text_matches": feature_match_count,
        "feature_records_with_matches": feature_records_with_match,
    }


def audit(
    manifest_path: Path, records_path: Path, snapshot_root: Path
) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = json.loads(records_path.read_text(encoding="utf-8"))
    manifest_sha256 = _sha256(manifest_path)
    if records.get("manifest_sha256") != manifest_sha256:
        raise ValueError("Source records do not match the project manifest")
    artifact_parser_version = records.get("parser_version")
    if not isinstance(artifact_parser_version, str) or not artifact_parser_version:
        raise ValueError("Source records do not contain a parser version")
    snapshots = manifest["snapshots"]
    details = records.get("detail_records", records.get("snapshots"))
    if not isinstance(details, list):
        raise ValueError("Source records do not contain a snapshot record list")
    if len(snapshots) != len(details):
        raise ValueError("Snapshot count differs from detail record count")
    by_path = {row["provenance"]["snapshot_path"]: row for row in details}
    if len(by_path) != len(details):
        raise ValueError("Duplicate detail record snapshot path")
    if any(
        row.get("provenance", {}).get("parser_version") != artifact_parser_version
        for row in details
    ):
        raise ValueError("A source record has a different parser version")

    root = snapshot_root.resolve()
    issues: list[dict[str, object]] = []
    issue_counts: Counter[str] = Counter()
    parsed_coverage: Counter[str] = Counter()
    project_field_status_counts: dict[str, Counter[str]] = {
        field: Counter({status: 0 for status in PROJECT_FIELD_STATUSES})
        for field in PROJECT_FIELDS
    }
    source_aggregate = {
        field: Counter(
            {
                "records_with_selector_signal": 0,
                "selector_nodes": 0,
                "records_with_label_signal": 0,
                "records_with_any_signal": 0,
            }
        )
        for field in DETAIL_FIELDS
    }
    field_conflict_records: Counter[str] = Counter()
    conflicting_claim_count: Counter[str] = Counter()
    claim_records: Counter[str] = Counter()
    claim_count: Counter[str] = Counter()
    claim_sources: dict[str, Counter[str]] = {}
    review_reason_counts: Counter[str] = Counter()
    status_claim_records = 0
    status_ambiguous_records = 0
    status_placeholder_review_records = 0
    status_unresolved_with_claims = 0
    project_id_counts: Counter[str] = Counter()
    project_id_mismatches = 0
    snapshot_hashes_verified = 0
    manifest_paths_seen: set[str] = set()

    for entry in snapshots:
        relative_path = entry["snapshot_path"]
        if relative_path in manifest_paths_seen:
            raise ValueError(f"Duplicate manifest snapshot path: {relative_path}")
        manifest_paths_seen.add(relative_path)
        path = (root / relative_path).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("Snapshot path escapes project raw directory")
        if entry.get("kind") != "detail":
            raise ValueError(
                f"Manifest entry is not a detail snapshot: {relative_path}"
            )
        row = by_path[relative_path]
        if row["source_url"] != entry["source_url"]:
            raise ValueError(f"Source URL mismatch: {relative_path}")
        provenance = row.get("provenance", {})
        if provenance.get("source_url") != entry["source_url"]:
            raise ValueError(f"Provenance source URL mismatch: {relative_path}")
        if provenance.get("snapshot_path") != relative_path:
            raise ValueError(f"Provenance snapshot path mismatch: {relative_path}")
        source_project_id = row.get("source_project_id")
        url_match = PROJECT_ID_RE.search(entry["source_url"].split("?", 1)[0])
        manifest_project_id = url_match.group("id") if url_match else None
        if manifest_project_id != source_project_id:
            project_id_mismatches += 1
        if provenance.get("source_project_id") != source_project_id:
            project_id_mismatches += 1
        if not isinstance(source_project_id, str):
            raise ValueError(f"Missing project ID for snapshot: {relative_path}")
        project_id_counts[source_project_id] += 1
        snapshot_hash = _sha256(path)
        if provenance.get("snapshot_sha256") != snapshot_hash:
            raise ValueError(f"Snapshot body hash mismatch: {relative_path}")
        snapshot_hashes_verified += 1

        html = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        signals = _source_signals(soup)
        scan_complete = bool(html.strip()) and (
            provenance.get("parser_version") == artifact_parser_version
        )
        project_field_scan = _prepare_project_field_scan(soup)
        project_field_audit = {
            field: _classify_project_field(
                row,
                field,
                soup,
                scan_complete=scan_complete,
                scan_cache=project_field_scan,
            )
            for field in PROJECT_FIELDS
        }
        for field, field_audit in project_field_audit.items():
            project_field_status_counts[field][str(field_audit["status"])] += 1
        raw_feature_categories = {
            field: _value_sensitive_categories(_raw_field_text(soup, field))
            for field in FEATURE_FIELDS
        }
        for field in DETAIL_FIELDS:
            signal = signals[field]
            source_aggregate[field]["records_with_selector_signal"] += bool(
                signal["selector_node_count"]
            )
            source_aggregate[field]["selector_nodes"] += int(
                signal["selector_node_count"]
            )
            source_aggregate[field]["records_with_label_signal"] += bool(
                signal["label_present"]
            )
            source_aggregate[field]["records_with_any_signal"] += bool(
                signal["any_source_signal"]
            )
            parsed_coverage[field] += _has_value(row.get(field))
            claims = _field_claims(row, field)
            conflicts = _field_conflicts(row, field)
            if claims:
                claim_records[field] += 1
                claim_count[field] += len(claims)
                sources = claim_sources.setdefault(field, Counter())
                sources.update(str(claim.get("source", "unknown")) for claim in claims)
            if conflicts:
                field_conflict_records[field] += 1
                conflicting_claim_count[field] += len(conflicts)

        status_claims = _field_claims(row, "status")
        if status_claims:
            status_claim_records += 1
        status_reasons = _status_review_reasons(row)
        review_reason_counts.update(str(reason) for reason in status_reasons)
        if "status_ambiguous" in status_reasons:
            status_ambiguous_records += 1
        if "status_placeholder" in status_reasons:
            status_placeholder_review_records += 1
        if status_claims and not _has_value(row.get("status")) and not status_reasons:
            status_unresolved_with_claims += 1

        codes: list[str] = []
        gap_codes = {
            "title": "TITLE_SELECTOR_GAP",
            "location": "ADDRESS_SELECTOR_GAP",
            "developer_legal_entity": "DEVELOPER_SELECTOR_GAP",
            "description": "DESCRIPTION_SELECTOR_GAP",
            "status": "STATUS_SELECTOR_GAP",
            "scale": "SCALE_SELECTOR_GAP",
            "amenities": "AMENITIES_SELECTOR_GAP",
        }
        for field, code in gap_codes.items():
            if not signals[field]["any_source_signal"] or _has_value(row.get(field)):
                continue
            if field == "status" and _field_claims(row, "status"):
                # Ambiguous, placeholder, and unresolved claims are review cases,
                # not evidence that the selector failed to find the source.
                continue
            if (
                field == "amenities"
                and signals[field]["label_present"]
                and not signals[field]["selector_node_count"]
            ):
                codes.append("AMENITIES_LABEL_UNPARSED")
                continue
            if field in FEATURE_FIELDS and raw_feature_categories[field]:
                codes.append(f"{field.upper()}_FILTERED_SENSITIVE")
            else:
                codes.append(code)

        if _field_conflicts(row, "location"):
            codes.append("ADDRESS_SOURCE_CONFLICT")
        if _field_conflicts(row, "description"):
            codes.append("DESCRIPTION_SOURCE_CONFLICT")
        if _field_conflicts(row, "status"):
            codes.append("STATUS_CLAIM_CONFLICT_REVIEW")
        if _field_conflicts(row, "amenities"):
            codes.append("AMENITIES_SOURCE_CONFLICT")
        if "status_ambiguous" in status_reasons:
            codes.append("STATUS_AMBIGUOUS_REVIEW")
        if "status_placeholder" in status_reasons:
            codes.append("STATUS_PLACEHOLDER_REVIEW")
        if not _has_value(row.get("developer_legal_entity")):
            codes.append("DEVELOPER_SOURCE_MISSING")
        elif str(row.get("source_fields", {}).get("developer_legal_entity", "")) == (
            "label:Ch? ??u t?"
        ):
            codes.append("DEVELOPER_LEGAL_ROLE_UNVERIFIED")
        if (
            not _has_value(row.get("scale"))
            and not signals["scale"]["any_source_signal"]
        ):
            codes.append("SCALE_MISSING_REVIEW")
        if not signals["amenities"]["any_source_signal"]:
            codes.append("AMENITIES_SOURCE_MISSING")
        issue_counts.update(codes)
        issues.append(
            {
                "source_project_id": source_project_id,
                "source_url": row["source_url"],
                "snapshot_path": relative_path,
                "snapshot_sha256": snapshot_hash,
                "fetched_at_utc": entry.get("fetched_at_utc"),
                "issue_codes": codes,
                "source_signals": signals,
                "parsed_missing_fields": row.get("missing_fields", []),
                "parsed_sources": row.get("source_fields", {}),
                "source_sensitive_categories": raw_feature_categories,
                "project_field_audit": project_field_audit,
            }
        )

    if project_id_mismatches:
        raise ValueError(f"Project ID mismatch for {project_id_mismatches} records")
    conflict_report = {
        "records_by_field": dict(sorted(field_conflict_records.items())),
        "conflicting_claims_by_field": dict(sorted(conflicting_claim_count.items())),
        "records_with_claims_by_field": dict(sorted(claim_records.items())),
        "claim_count_by_field": dict(sorted(claim_count.items())),
        "claim_sources_by_field": {
            field: dict(sorted(counts.items()))
            for field, counts in sorted(claim_sources.items())
        },
    }
    source_report = {
        field: dict(sorted(counts.items()))
        for field, counts in source_aggregate.items()
    }
    status_review_counts = {
        "records_with_claims": status_claim_records,
        "records_with_canonical_status": parsed_coverage["status"],
        "status_ambiguous": status_ambiguous_records,
        "status_placeholder": status_placeholder_review_records,
        "unresolved_with_claims_no_review_reason": status_unresolved_with_claims,
        "review_reasons": dict(sorted(review_reason_counts.items())),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "network_used": False,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "records_path": str(records_path),
        "records_sha256": _sha256(records_path),
        "parser_version": records["parser_version"],
        "snapshot_count": len(snapshots),
        "detail_record_count": len(details),
        "project_id_reconciliation": {
            "unique_project_ids": len(project_id_counts),
            "duplicate_project_id_count": sum(
                count > 1 for count in project_id_counts.values()
            ),
            "project_id_mismatches": project_id_mismatches,
            "snapshot_hashes_verified": snapshot_hashes_verified,
            "manifest_hash_matches_source_records": True,
        },
        "parsed_coverage": {field: parsed_coverage[field] for field in DETAIL_FIELDS},
        "project_field_audit": {
            "fields": list(PROJECT_FIELDS),
            "status_values": list(PROJECT_FIELD_STATUSES),
            "status_counts": {
                field: {status: counts[status] for status in PROJECT_FIELD_STATUSES}
                for field, counts in project_field_status_counts.items()
            },
            "records_by_status": {
                status: sum(
                    counts[status] for counts in project_field_status_counts.values()
                )
                for status in PROJECT_FIELD_STATUSES
            },
            "provenance_fields": [
                "source_project_id",
                "source_url",
                "snapshot_path",
                "snapshot_sha256",
                "fetched_at_utc",
            ],
        },
        "source_signals": source_report,
        "field_conflicts": conflict_report,
        "status_review_counts": status_review_counts,
        "sensitive_residuals": _sensitive_summary(details),
        "issue_counts": dict(sorted(issue_counts.items())),
        "issues": issues,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--snapshot-root", type=Path, default=DEFAULT_SNAPSHOT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = audit(args.manifest, args.records, args.snapshot_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: result[k] for k in ("snapshot_count", "issue_counts")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
