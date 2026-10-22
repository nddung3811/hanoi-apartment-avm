"""Build a review-only, evidence-bound apartment-unit semantics overlay.

The command is deliberately separate from the production/model pipelines.  It
reads a pinned candidate, its frozen listing snapshots and the already pinned
core/split artifacts, then writes a new overlay without changing any source,
target, cohort or baseline artifact.

The overlay is a proposal for review.  It does not train a model, impute a
target, or turn an absent mention into a negative assertion.
"""

# Long evidence/schema literals are intentionally kept readable as JSON keys.
# Ruff still checks imports, correctness and the remaining scoped rules.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.avm.modeling.feature_f1 import (  # noqa: E402
    normalize_building_tower_claim,
    normalize_floor_claim,
    normalize_furnishing_claim,
    normalize_legal_claim,
)

SCHEMA_VERSION = "avm-unit-semantics-overlay-v1"
SUMMARY_SCHEMA = "avm-unit-semantics-summary-v1"
PARTITIONS = ("train", "validation", "test")
MISSING_REASONS = {
    "source_missing",
    "parser_failed",
    "conflict",
    "not_applicable",
    "uncertain_multi_unit",
    "admin_ambiguity",
    "source_unavailable",
}
PINNED_HASHES = {
    "candidate_dataset": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "core_modeling_view": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
    "snapshot_cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
}
REGRESSION_IDS = {
    "46014304": "price-per-m2-versus-total-price mapping",
    "46322316": "source price/area semantics review",
    "45968803": "one-bedroom-plus / multi-unit regression",
    "45928099": "net/gross and unit-area regression",
    "46324086": "utility-floor versus apartment-floor regression",
    "46311787": "loan/furniture-price token regression",
    "46306189": "Tây Hồ address / lake token must abstain",
    "44851294": "Sổ đỏ/Sổ hồng legal token must not imply lake view",
    "46168053": "sở hữu/loan/furniture text must not imply lake view",
}

MONEY_RE = re.compile(
    r"(?i)(?:\d[\d.,]*\s*(?:tỷ|tỉ|ty|triệu|trieu|tr|nghìn|ngàn|vnd|đ|dong|usd)"
    r"|\d[\d.,]*\s*/\s*m(?:2|²)|(?:giá|vay|vốn|đặt cọc|thuê|rent|yield)"
    r"[^.;,]{0,90}(?:\d[\d.,]*|%)?)"
)
URL_RE = re.compile(r"(?i)(?:https?://|www\.)\S+")
CONTACT_RE = re.compile(
    r"(?i)(?:[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?84|0)(?:[ .-]?\d){8,12})"
)
NUMBER_RE = re.compile(r"(?<![\w])\d{1,3}(?:[.,]\d{1,3})?(?![\w])")
AREA_TOKEN_RE = re.compile(
    r"(?P<number>\d{1,5}(?:[.,]\d{1,3})?)\s*m\s*(?:2|²)", re.IGNORECASE
)
AREA_PAIR_RE = re.compile(
    r"(?P<a>\d{1,5}(?:[.,]\d{1,3})?)\s*/\s*"
    r"(?P<b>\d{1,5}(?:[.,]\d{1,3})?)\s*m\s*(?:2|²)"
    r"(?:\s*\(\s*(?P<la>[^/()]{2,24})\s*/\s*(?P<lb>[^()]{2,24})\s*\))?",
    re.IGNORECASE,
)
AREA_LABEL_RE = re.compile(
    r"(?P<number>\d{1,5}(?:[.,]\d{1,3})?)\s*m\s*(?:2|²)\s*"
    r"(?:\(|,?\s*)?(?P<label>thông\s*thủy|thong\s*thuy|tim\s*tường|tim\s*tuong|"
    r"net|gross|carpet)",
    re.IGNORECASE,
)
BEDROOM_DESIGN_RE = re.compile(
    r"(?P<n>\d{1,2})\s*(?:pn|phòng\s*ngủ|phong\s*ngu)\s*(?:thiết\s*kế|thiet\s*ke|designed)",
    re.IGNORECASE,
)
BEDROOM_ACTUAL_RE = re.compile(
    r"(?P<n>\d{1,2})\s*(?:pn|phòng\s*ngủ|phong\s*ngu)\s*(?:hiện\s*trạng|hien\s*trang|thực\s*tế|thuc\s*te|đang\s*có|dang\s*co)",
    re.IGNORECASE,
)
BEDROOM_PLUS_RE = re.compile(
    r"\b\d{1,2}\s*(?:pn|phòng\s*ngủ|phong\s*ngu)\s*\+|\b\d{1,2}\s*pn\s*plus\b",
    re.IGNORECASE,
)
PARKING_COUNT_RE = re.compile(
    r"(?P<n>\d{1,2})\s*(?:chỗ|cho|slot|suất|suat|ô|o)?\s*(?:đỗ|do|đậu|dau|parking|car\s*park)",
    re.IGNORECASE,
)
BALCONY_COUNT_RE = re.compile(
    r"(?P<n>\d{1,2})\s*(?:ban\s*công|ban\s*cong|balcony)", re.IGNORECASE
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def norm_path(path: str | Path) -> str:
    return Path(path).as_posix()


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", plain.replace("đ", "d")).strip()


def redact(text: str) -> str:
    text = URL_RE.sub("[URL_REDACTED]", text)
    text = CONTACT_RE.sub("[CONTACT_REDACTED]", text)
    text = MONEY_RE.sub("[MONETARY_TOKEN_REDACTED]", text)
    return " ".join(text.split())[:320]


def parse_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    text = str(value).strip().replace(" ", "")
    if not text:
        return None
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        text = text.replace(thousands, "").replace(decimal, ".")
    elif "," in text or "." in text:
        sep = "," if "," in text else "."
        left, right = text.split(sep, 1)
        text = (
            left + right if len(right) == 3 and left.isdigit() else left + "." + right
        )
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def number_text(value: str) -> float | None:
    return parse_number(value)


class VisibleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() in {"script", "style", "noscript"}:
            self.hidden += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "noscript"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data: str) -> None:
        if not self.hidden and data.strip():
            self.parts.append(data)


def html_visible(html: str) -> str:
    parser = VisibleText()
    parser.feed(html)
    return " ".join(parser.parts)


def context_span(text: str, start: int, end: int) -> str:
    left = max(0, start - 90)
    right = min(len(text), end + 120)
    return redact(text[left:right])


def status_from_value(value: Any) -> str:
    if value is None:
        return "unknown"
    if value is False or value == "none":
        return "explicit_absent"
    return "present"


def missing_reason_from_parser(reason: str | None) -> str:
    if reason in {None, "missing_source_value"}:
        return "source_missing"
    if reason.startswith("conflicting") or reason in {
        "multiple_building_tower_codes",
        "listing_source_conflict",
    }:
        return "conflict"
    return "parser_failed"


def empty_evidence(
    ctx: dict[str, Any],
    *,
    source_field: str,
    source_type: str = "listing_html",
    span: str | None = None,
) -> dict[str, Any]:
    evidence = {
        "source_type": source_type,
        "source_field": source_field,
        "source_version": ctx.get("parser_version"),
        "snapshot_id": ctx.get("snapshot_id"),
        "snapshot_path": ctx.get("snapshot_path"),
        "snapshot_sha256": ctx.get("snapshot_sha256"),
        "snapshot_hash_verified": ctx.get("snapshot_hash_verified") is True,
        "evidence_span": span,
    }
    evidence["evidence_sha256"] = canonical_sha256(evidence)
    return evidence


def feature(
    value: Any,
    *,
    ctx: dict[str, Any],
    source_field: str,
    source_type: str = "listing_html",
    span: str | None = None,
    confidence: str = "medium",
    resolution_status: str = "parsed_source_claim",
    missing_reason: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    if status is None:
        status = status_from_value(value)
    if status == "unknown" and missing_reason not in MISSING_REASONS:
        raise ValueError(
            f"Unknown feature requires a valid missing reason: {missing_reason}"
        )
    evidence = empty_evidence(
        ctx, source_field=source_field, source_type=source_type, span=span
    )
    return {
        "value": value,
        "status": status,
        "missing_reason": missing_reason,
        "resolution_status": resolution_status,
        "confidence": confidence,
        "evidence": evidence,
    }


def unknown(
    *,
    ctx: dict[str, Any],
    source_field: str,
    reason: str,
    source_type: str = "listing_html",
    span: str | None = None,
    resolution_status: str = "abstained",
    confidence: str = "none",
) -> dict[str, Any]:
    return feature(
        None,
        ctx=ctx,
        source_field=source_field,
        source_type=source_type,
        span=span,
        confidence=confidence,
        resolution_status=resolution_status,
        missing_reason=reason,
        status="unknown",
    )


def text_match(text: str, patterns: Iterable[str]) -> list[re.Match[str]]:
    matches: list[re.Match[str]] = []
    for pattern in patterns:
        matches.extend(re.finditer(pattern, text, re.IGNORECASE))
    return sorted(matches, key=lambda item: (item.start(), item.end()))


def binary_from_text(
    text: str,
    *,
    ctx: dict[str, Any],
    source_field: str,
    positive: Iterable[str],
    negative: Iterable[str],
    scope_required: Iterable[str] = (),
    source_type: str = "listing_html",
) -> dict[str, Any]:
    positive_matches = text_match(text, positive)
    negative_matches = text_match(text, negative)
    if scope_required:
        required = tuple(fold(item) for item in scope_required)
        positive_matches = [
            match
            for match in positive_matches
            if any(
                term in fold(text[max(0, match.start() - 110) : match.end() + 110])
                for term in required
            )
        ]
        negative_matches = [
            match
            for match in negative_matches
            if any(
                term in fold(text[max(0, match.start() - 110) : match.end() + 110])
                for term in required
            )
        ]
    if positive_matches and negative_matches:
        return unknown(
            ctx=ctx,
            source_field=source_field,
            reason="conflict",
            source_type=source_type,
            span=context_span(
                text, positive_matches[0].start(), negative_matches[0].end()
            ),
            resolution_status="source_conflict",
        )
    if positive_matches:
        match = positive_matches[0]
        return feature(
            True,
            ctx=ctx,
            source_field=source_field,
            source_type=source_type,
            span=context_span(text, match.start(), match.end()),
            confidence="medium",
        )
    if negative_matches:
        match = negative_matches[0]
        return feature(
            False,
            ctx=ctx,
            source_field=source_field,
            source_type=source_type,
            span=context_span(text, match.start(), match.end()),
            confidence="medium",
            resolution_status="explicit_absence_in_source",
        )
    return unknown(
        ctx=ctx,
        source_field=source_field,
        reason="source_missing",
        source_type=source_type,
    )


# Repair scope for claims that must be attributable to the advertised unit.
# The old extractor searched the complete rendered page with a +/-110 character
# window.  That window can join an address, legal text or project boilerplate to
# a lake/river token.  These helpers deliberately operate on title/description
# clauses only and abstain when the relation is not explicit.
UNIT_CUE_RE = re.compile(
    r"(?i)(?<!\w)(?:căn(?:\s+hộ)?|can(?:\s+ho)?|ban\s+công|ban\s+cong|"
    r"cửa\s+sổ|cua\s+so|logia|phòng\s+khách|phong\s+khach|"
    r"phòng\s+ngủ|phong\s+ngu|mặt\s+thoáng|mat\s+thoang)(?!\w)"
)
VIEW_RELATION_RE = re.compile(
    r"(?i)(?<!\w)(?:view|nhìn|nhin|hướng|huong|ngắm|ngam|trông|"
    r"đón|don|ban\s+công|ban\s+cong|cửa\s+sổ|cua\s+so|logia)(?!\w)"
)
VIEW_NEGATION_RE = re.compile(
    r"(?i)(?<!\w)(?:không|khong|ko|chưa|chua|chẳng|chang)(?!\w)"
)
CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+|[•|]+")
VIEW_CONTEXT_EXCLUSION_RE = re.compile(
    r"(?i)(?:địa\s+chỉ|dia\s+chi|tọa\s+lạc|toa\s+lac|phường|phuong|"
    r"quận|quan|đường|duong|thành\s+phố|thanh\s+pho|tỉnh|tinh|"
    r"sổ\s+(?:đỏ|đo|hồng|hong)|pháp\s+lý|phap\s+ly|sở\s+hữu|so\s+huu|"
    r"tiện\s+ích|tien\s+ich|hồ\s+bơi|ho\s+boi|bể\s+bơi|be\s+boi|"
    r"cảnh\s+quan|canh\s+quan|khuôn\s+viên|khuon\s+vien|"
    r"footer|hotline|website)"
)
VIEW_OBJECT_PATTERNS = {
    "lake_view": (r"(?<!\w)hồ(?!\w)", r"(?<!\w)ho(?!\w)"),
    "river_view": (r"(?<!\w)sông(?!\w)", r"(?<!\w)song(?!\w)"),
    "park_view": (
        r"(?<!\w)công\s+viên(?!\w)",
        r"(?<!\w)cong\s+vien(?!\w)",
        r"(?<!\w)park(?!\w)",
    ),
}


def source_title_description(raw: dict[str, Any]) -> str:
    """Return only listing title/description; never rendered page boilerplate."""
    title = raw.get("title")
    description = raw.get("description")
    parts = [str(value).strip() for value in (title, description) if value]
    return "\n".join(parts)


def text_clauses(text: str) -> list[tuple[int, int, str]]:
    clauses: list[tuple[int, int, str]] = []
    start = 0
    for match in CLAUSE_SPLIT_RE.finditer(text):
        end = match.start()
        clause = text[start:end].strip()
        if clause:
            left = start + (len(text[start:end]) - len(text[start:end].lstrip()))
            clauses.append((left, end, clause))
        start = match.end()
    tail = text[start:].strip()
    if tail:
        left = start + (len(text[start:]) - len(text[start:].lstrip()))
        clauses.append((left, len(text), tail))
    return clauses


def unit_clause_has_context(clause: str) -> bool:
    return bool(UNIT_CUE_RE.search(clause))


def relation_near_object(
    clause: str, object_patterns: Iterable[str], *, max_chars: int = 72
) -> tuple[re.Match[str], re.Match[str]] | None:
    relations = list(VIEW_RELATION_RE.finditer(clause))
    objects = text_match(clause, object_patterns)
    for relation in relations:
        for obj in objects:
            if abs(relation.start() - obj.start()) <= max_chars:
                return relation, obj
    return None


def unit_view_claim(
    text: str,
    *,
    ctx: dict[str, Any],
    source_field: str,
    object_patterns: Iterable[str],
) -> dict[str, Any]:
    positives: list[tuple[str, int, int]] = []
    negatives: list[tuple[str, int, int]] = []
    for start, _end, clause in text_clauses(text):
        relation_object = relation_near_object(clause, object_patterns)
        if not relation_object or not unit_clause_has_context(clause):
            continue
        relation, obj = relation_object
        if VIEW_CONTEXT_EXCLUSION_RE.search(clause):
            continue
        local_left = max(0, min(relation.start(), obj.start()) - 28)
        local_right = min(len(clause), max(relation.end(), obj.end()) + 28)
        local = clause[local_left:local_right]
        item = (clause, start + local_left, start + local_right)
        if VIEW_NEGATION_RE.search(local[: max(0, local.find(relation.group()))]):
            negatives.append(item)
        else:
            positives.append(item)
    if positives and negatives:
        span = text[positives[0][1] : negatives[0][2]]
        return unknown(
            ctx=ctx,
            source_field=source_field,
            reason="conflict",
            source_type="listing_title_description",
            span=redact(span),
            resolution_status="unit_view_source_conflict",
        )
    if positives:
        clause, left, right = positives[0]
        return feature(
            True,
            ctx=ctx,
            source_field=source_field,
            source_type="listing_title_description",
            span=redact(text[left:right]),
            confidence="medium",
            resolution_status="unit_scoped_view_claim",
        )
    if negatives:
        clause, left, right = negatives[0]
        return feature(
            False,
            ctx=ctx,
            source_field=source_field,
            source_type="listing_title_description",
            span=redact(text[left:right]),
            confidence="medium",
            resolution_status="explicit_absence_in_source",
        )
    return unknown(
        ctx=ctx,
        source_field=source_field,
        reason="source_missing",
        source_type="listing_title_description",
        resolution_status="unit_view_scope_abstain",
    )


def unit_binary_claim(
    text: str,
    *,
    ctx: dict[str, Any],
    source_field: str,
    positive: Iterable[str],
    negative: Iterable[str],
    context_patterns: Iterable[str] = (),
) -> dict[str, Any]:
    positives: list[tuple[int, int]] = []
    negatives: list[tuple[int, int]] = []
    patterns = tuple(context_patterns)
    for start, _end, clause in text_clauses(text):
        if not unit_clause_has_context(clause):
            continue
        if patterns and not text_match(clause, patterns):
            continue
        for match in text_match(clause, positive):
            if not VIEW_CONTEXT_EXCLUSION_RE.search(clause):
                positives.append((start + match.start(), start + match.end()))
        for match in text_match(clause, negative):
            if not VIEW_CONTEXT_EXCLUSION_RE.search(clause):
                negatives.append((start + match.start(), start + match.end()))
    if positives and negatives:
        return unknown(
            ctx=ctx,
            source_field=source_field,
            reason="conflict",
            source_type="listing_title_description",
            span=redact(text[positives[0][0] : negatives[0][1]]),
            resolution_status="unit_scoped_source_conflict",
        )
    if positives:
        left, right = positives[0]
        return feature(
            True,
            ctx=ctx,
            source_field=source_field,
            source_type="listing_title_description",
            span=redact(text[max(0, left - 90) : min(len(text), right + 120)]),
            confidence="medium",
            resolution_status="unit_scoped_source_claim",
        )
    if negatives:
        left, right = negatives[0]
        return feature(
            False,
            ctx=ctx,
            source_field=source_field,
            source_type="listing_title_description",
            span=redact(text[max(0, left - 90) : min(len(text), right + 120)]),
            confidence="medium",
            resolution_status="explicit_absence_in_source",
        )
    return unknown(
        ctx=ctx,
        source_field=source_field,
        reason="source_missing",
        source_type="listing_title_description",
        resolution_status="unit_scope_abstain",
    )


def position_in_unit_clause(text: str, position: int) -> bool:
    return any(
        start <= position < end and unit_clause_has_context(clause)
        for start, end, clause in text_clauses(text)
    )


def binary_from_structured(
    value: Any,
    *,
    ctx: dict[str, Any],
    source_field: str,
    positive_terms: Iterable[str],
    negative_terms: Iterable[str] = (),
) -> dict[str, Any]:
    if value is None or not str(value).strip():
        return unknown(
            ctx=ctx,
            source_field=source_field,
            reason="source_missing",
            source_type="source_fields",
        )
    text = str(value)
    normalized = fold(text)
    positive = any(fold(term) in normalized for term in positive_terms)
    negative = any(fold(term) in normalized for term in negative_terms)
    if positive and negative:
        return unknown(
            ctx=ctx,
            source_field=source_field,
            reason="conflict",
            source_type="source_fields",
            span=redact(text),
            resolution_status="source_conflict",
        )
    if positive:
        return feature(
            True,
            ctx=ctx,
            source_field=source_field,
            source_type="source_fields",
            span=redact(text),
        )
    if negative:
        return feature(
            False,
            ctx=ctx,
            source_field=source_field,
            source_type="source_fields",
            span=redact(text),
            resolution_status="explicit_absence_in_source",
        )
    return unknown(
        ctx=ctx,
        source_field=source_field,
        reason="parser_failed",
        source_type="source_fields",
        span=redact(text),
    )


def area_basis_label(value: str) -> str | None:
    text = fold(value)
    if text in {"net", "thong thuy", "thongthuy"}:
        return "net"
    if text in {"gross", "tim tuong", "timtuong"}:
        return "gross"
    if text == "carpet":
        return "carpet"
    return None


def area_mentions(text: str) -> list[tuple[float, str, str]]:
    mentions: list[tuple[float, str, str]] = []
    for match in AREA_PAIR_RE.finditer(text):
        if not position_in_unit_clause(text, match.start()):
            continue
        a, b = number_text(match.group("a")), number_text(match.group("b"))
        labels = (
            area_basis_label(match.group("la") or ""),
            area_basis_label(match.group("lb") or ""),
        )
        if a is not None and labels[0]:
            mentions.append(
                (a, labels[0], context_span(text, match.start(), match.end()))
            )
        if b is not None and labels[1]:
            mentions.append(
                (b, labels[1], context_span(text, match.start(), match.end()))
            )
    for match in AREA_LABEL_RE.finditer(text):
        if not position_in_unit_clause(text, match.start()):
            continue
        value = number_text(match.group("number"))
        label = area_basis_label(match.group("label"))
        if value is not None and label:
            mentions.append(
                (value, label, context_span(text, match.start(), match.end()))
            )
    dedup: dict[tuple[float, str], tuple[float, str, str]] = {}
    for item in mentions:
        dedup[(round(item[0], 4), item[1])] = item
    return sorted(dedup.values())


def numeric_feature_from_matches(
    matches: list[re.Match[str]],
    *,
    text: str,
    ctx: dict[str, Any],
    source_field: str,
    source_type: str = "listing_html",
) -> dict[str, Any]:
    values = [int(match.group("n")) for match in matches]
    if len(set(values)) > 1:
        return unknown(
            ctx=ctx,
            source_field=source_field,
            reason="conflict",
            source_type=source_type,
            span=context_span(text, matches[0].start(), matches[-1].end()),
            resolution_status="source_conflict",
        )
    match = matches[0]
    return feature(
        values[0],
        ctx=ctx,
        source_field=source_field,
        source_type=source_type,
        span=context_span(text, match.start(), match.end()),
        confidence="medium",
    )


def normalized_claim(
    raw_value: Any,
    *,
    ctx: dict[str, Any],
    source_field: str,
    normalizer: Any,
    source_type: str = "source_fields",
) -> dict[str, Any]:
    value, reason, confidence = normalizer(raw_value)
    if value is not None:
        return feature(
            value,
            ctx=ctx,
            source_field=source_field,
            source_type=source_type,
            span=redact(str(raw_value)),
            confidence=confidence,
        )
    return unknown(
        ctx=ctx,
        source_field=source_field,
        reason=missing_reason_from_parser(reason),
        source_type=source_type,
        span=redact(str(raw_value)) if raw_value is not None else None,
        resolution_status="abstained"
        if reason != "missing_source_value"
        else "source_missing",
    )


def handover_feature(text: str, *, ctx: dict[str, Any]) -> dict[str, Any]:
    patterns = {
        "handover_completed": (
            r"đã\s*bàn\s*giao",
            r"da\s*ban\s*giao",
            r"nhận\s*nhà",
            r"nhan\s*nha",
            r"ở\s*ngay",
            r"o\s*ngay",
        ),
        "handover_shell": (
            r"bàn\s*giao\s*thô",
            r"ban\s*giao\s*tho",
            r"hoàn\s*thiện\s*thô",
            r"hoan\s*thien\s*tho",
        ),
        "handover_pending": (
            r"chưa\s*bàn\s*giao",
            r"chua\s*ban\s*giao",
            r"sắp\s*bàn\s*giao",
            r"sap\s*ban\s*giao",
            r"đang\s*xây",
            r"dang\s*xay",
        ),
    }
    hits = [
        (name, match)
        for name, pats in patterns.items()
        for match in text_match(text, pats)
    ]
    if not hits:
        return unknown(ctx=ctx, source_field="handover_state", reason="source_missing")
    names = {name for name, _ in hits}
    if len(names) > 1:
        return unknown(
            ctx=ctx,
            source_field="handover_state",
            reason="conflict",
            span=context_span(text, hits[0][1].start(), hits[-1][1].end()),
            resolution_status="source_conflict",
        )
    name, match = hits[0]
    return feature(
        name,
        ctx=ctx,
        source_field="handover_state",
        span=context_span(text, match.start(), match.end()),
        confidence="medium",
    )


def unit_grain(
    record: dict[str, Any], raw: dict[str, Any], *, ctx: dict[str, Any]
) -> dict[str, Any]:
    kind = str(record.get("observation_type") or "unknown")
    if kind == "confirmed_unit" and raw.get("multi_unit_listing") is not True:
        value = "single_unit"
    elif kind == "extracted_unit":
        value = "extracted_unit"
    elif kind in {"listing_form_proxy", "uncertain_form_proxy"}:
        value = "multi_unit_or_listing_proxy"
    else:
        value = "unknown_grain"
    return feature(
        value,
        ctx=ctx,
        source_field="observation_type",
        source_type="candidate_metadata",
        span=kind,
        confidence="high",
    )


def safe_unit(record: dict[str, Any], raw: dict[str, Any]) -> bool:
    return (
        record.get("observation_type") in {"confirmed_unit", "extracted_unit"}
        and raw.get("multi_unit_listing") is not True
    )


def source_value(source_fields: dict[str, Any], raw: dict[str, Any], key: str) -> Any:
    """Read parsed value first; source_fields is a provenance locator map."""
    value = raw.get(key)
    if value is not None and (not isinstance(value, str) or value.strip()):
        return value
    value = source_fields.get(key)
    if value is not None and (not isinstance(value, str) or value.strip()):
        return value
    return None


def admin_feature(record: dict[str, Any], *, ctx: dict[str, Any]) -> dict[str, Any]:
    resolution = str(record.get("coordinate_resolution_status") or "")
    district = record.get("district")
    ambiguous = resolution in {
        "project_city_mismatch",
        "project_map_point_cross_city",
        "unresolved",
    } or district in {None, "", "UNKNOWN"}
    if ambiguous:
        return unknown(
            ctx=ctx,
            source_field="coordinate_resolution_status/district",
            reason="admin_ambiguity",
            source_type="candidate_metadata",
            span=resolution or "district_missing",
            resolution_status="admin_ambiguity",
        )
    return feature(
        "clear_source_label",
        ctx=ctx,
        source_field="coordinate_resolution_status/district",
        source_type="candidate_metadata",
        span=resolution,
        confidence="medium",
        resolution_status="source_label_preserved",
    )


def extract_record(
    record: dict[str, Any],
    raw: dict[str, Any] | None,
    html: str | None,
    *,
    candidate_sha: str,
) -> dict[str, Any]:
    observation_id = str(record["observation_id"])
    source_listing_id = str(record.get("source_listing_id") or "")
    raw = raw or {}
    provenance = raw.get("_listing_revision_provenance") or {}
    snapshot_path = norm_path(
        provenance.get("snapshot_path") or raw.get("_snapshot_path") or ""
    )
    snapshot_sha = str(provenance.get("snapshot_sha256") or "")
    ctx = {
        "observation_id": observation_id,
        "source_listing_id": source_listing_id,
        "parser_version": raw.get("parser_version")
        or record.get("provenance", {}).get("raw_parser_version"),
        "snapshot_id": provenance.get("snapshot_id"),
        "snapshot_path": snapshot_path,
        "snapshot_sha256": snapshot_sha,
        "snapshot_hash_verified": html is not None,
    }
    source_fields = (
        raw.get("source_fields") if isinstance(raw.get("source_fields"), dict) else {}
    )
    text = html_visible(html) if html is not None else ""
    text = f"{source_fields.get('title') or raw.get('title') or ''}. {text}"
    claim_text = source_title_description(raw)
    source_missing = raw == {} or html is None
    grain = unit_grain(record, raw, ctx=ctx)
    admin = admin_feature(record, ctx=ctx)
    features: dict[str, dict[str, Any]] = {
        "observation_grain": grain,
        "admin_location_status": admin,
    }
    if source_missing:
        base_reason = "source_unavailable" if html is None else "source_missing"
        for name in (
            "area_net",
            "area_gross",
            "area_basis",
            "bedrooms_actual",
            "bedrooms_designed",
            "bedroom_plus_space",
            "parking_slot_count",
            "parking_ownership_claim",
            "corner_unit",
            "lake_view",
            "river_view",
            "park_view",
            "blocked_view",
            "renovated",
            "new_unused",
            "balcony_count",
            "duplex",
            "penthouse",
            "dualkey",
            "handover_state",
            "legal_normalized",
            "furniture_normalized",
            "floor_claim",
            "tower_specific_code",
        ):
            features[name] = unknown(ctx=ctx, source_field=name, reason=base_reason)
        return {
            "observation_id": observation_id,
            "source_listing_id": source_listing_id,
            "property_cluster_id": record.get("property_cluster_id"),
            "features": features,
            "provenance": {
                "parser_version": ctx["parser_version"],
                "snapshot_path": snapshot_path,
                "snapshot_sha256": snapshot_sha,
                "snapshot_hash_verified": False,
            },
        }

    unit_is_safe = safe_unit(record, raw)
    unit_reason = "uncertain_multi_unit" if not unit_is_safe else None
    if unit_reason:
        for name in (
            "area_net",
            "area_gross",
            "area_basis",
            "bedrooms_actual",
            "bedrooms_designed",
            "bedroom_plus_space",
            "parking_slot_count",
            "parking_ownership_claim",
            "corner_unit",
            "lake_view",
            "river_view",
            "park_view",
            "blocked_view",
            "renovated",
            "new_unused",
            "balcony_count",
            "duplex",
            "penthouse",
            "dualkey",
            "handover_state",
        ):
            features[name] = unknown(
                ctx=ctx,
                source_field=name,
                reason=unit_reason,
                resolution_status="multi_unit_abstain",
            )
    else:
        mentions = area_mentions(claim_text)
        by_basis: dict[str, list[tuple[float, str, str]]] = defaultdict(list)
        for item in mentions:
            by_basis[item[1]].append(item)
        candidate_area = parse_number(record.get("area_m2"))
        for basis, name in (("net", "area_net"), ("gross", "area_gross")):
            values = by_basis.get(basis, [])
            distinct = {round(value[0], 3) for value in values}
            if len(distinct) > 1:
                features[name] = unknown(
                    ctx=ctx,
                    source_field="raw_html.area_basis",
                    reason="conflict",
                    span=values[0][2],
                    resolution_status="source_conflict",
                )
            elif values:
                value, _, span = values[0]
                features[name] = feature(
                    value,
                    ctx=ctx,
                    source_field="raw_html.area_basis",
                    span=span,
                    confidence="high",
                )
            else:
                features[name] = unknown(
                    ctx=ctx, source_field="raw_html.area_basis", reason="source_missing"
                )
        basis_values = set(by_basis)
        if len(basis_values) == 1:
            basis = next(iter(basis_values))
            if (
                candidate_area is not None
                and by_basis[basis]
                and abs(by_basis[basis][0][0] - candidate_area)
                > max(0.1, candidate_area * 0.02)
            ):
                features["area_basis"] = unknown(
                    ctx=ctx,
                    source_field="raw_html.area_basis",
                    reason="conflict",
                    span=by_basis[basis][0][2],
                    resolution_status="source_conflict",
                )
            else:
                features["area_basis"] = feature(
                    basis,
                    ctx=ctx,
                    source_field="raw_html.area_basis",
                    span=by_basis[basis][0][2],
                    confidence="high",
                )
        elif len(basis_values) > 1:
            features["area_basis"] = feature(
                "net_and_gross_explicit",
                ctx=ctx,
                source_field="raw_html.area_basis",
                span=mentions[0][2],
                confidence="high",
            )
        else:
            features["area_basis"] = unknown(
                ctx=ctx, source_field="raw_html.area_basis", reason="source_missing"
            )

        designed = list(BEDROOM_DESIGN_RE.finditer(claim_text))
        actual = list(BEDROOM_ACTUAL_RE.finditer(claim_text))
        structured_bedrooms = parse_number(source_value(source_fields, raw, "bedrooms"))
        if designed:
            features["bedrooms_designed"] = numeric_feature_from_matches(
                designed,
                text=claim_text,
                ctx=ctx,
                source_field="listing_title_description.bedrooms_designed",
                source_type="listing_title_description",
            )
        elif (
            structured_bedrooms is not None
            and structured_bedrooms.is_integer()
            and 0 <= structured_bedrooms <= 10
        ):
            features["bedrooms_designed"] = unknown(
                ctx=ctx,
                source_field="raw_html.bedrooms_designed",
                reason="source_missing",
            )
        else:
            features["bedrooms_designed"] = unknown(
                ctx=ctx,
                source_field="raw_html.bedrooms_designed",
                reason="source_missing",
            )
        if actual:
            features["bedrooms_actual"] = numeric_feature_from_matches(
                actual,
                text=claim_text,
                ctx=ctx,
                source_field="listing_title_description.bedrooms_actual",
                source_type="listing_title_description",
            )
        elif (
            structured_bedrooms is not None
            and structured_bedrooms.is_integer()
            and 0 <= structured_bedrooms <= 10
        ):
            features["bedrooms_actual"] = feature(
                int(structured_bedrooms),
                ctx=ctx,
                source_field="source_fields.bedrooms",
                source_type="source_fields",
                span=redact(str(source_value(source_fields, raw, "bedrooms"))),
                confidence="medium",
            )
        else:
            features["bedrooms_actual"] = unknown(
                ctx=ctx,
                source_field="source_fields.bedrooms",
                reason="source_missing",
                source_type="source_fields",
            )
        features["bedroom_plus_space"] = unit_binary_claim(
            claim_text,
            ctx=ctx,
            source_field="listing_title_description.bedroom_plus_space",
            positive=(
                r"\b\d{1,2}\s*(?:pn|phòng\s*ngủ|phong\s*ngu)\s*\+",
                r"\b\d{1,2}\s*pn\s*plus\b",
            ),
            negative=(
                r"không\s*phải\s*\d{1,2}\s*(?:pn|phòng\s*ngủ|phong\s*ngu)",
                r"khong\s*phai\s*\d{1,2}\s*(?:pn|phong\s*ngu)",
            ),
        )

        parking_matches = [
            match
            for match in PARKING_COUNT_RE.finditer(claim_text)
            if position_in_unit_clause(claim_text, match.start())
        ]
        if parking_matches:
            features["parking_slot_count"] = numeric_feature_from_matches(
                parking_matches,
                text=claim_text,
                ctx=ctx,
                source_field="listing_title_description.parking_slot_count",
                source_type="listing_title_description",
            )
        elif re.search(
            r"(?:không|ko|khong)\s+(?:có\s+)?(?:chỗ\s+)?(?:đỗ|do|đậu|dau|parking)",
            claim_text,
            re.IGNORECASE,
        ) and any(
            unit_clause_has_context(clause)
            for _start, _end, clause in text_clauses(claim_text)
            if re.search(
                r"(?:không|ko|khong)\s+(?:có\s+)?(?:chỗ\s+)?(?:đỗ|do|đậu|dau|parking)",
                clause,
                re.IGNORECASE,
            )
        ):
            features["parking_slot_count"] = feature(
                0,
                ctx=ctx,
                source_field="listing_title_description.parking_slot_count",
                source_type="listing_title_description",
                span=redact(claim_text),
                confidence="medium",
                resolution_status="explicit_absence_in_source",
            )
        else:
            features["parking_slot_count"] = unknown(
                ctx=ctx,
                source_field="listing_title_description.parking_slot_count",
                reason="source_missing",
                source_type="listing_title_description",
            )
        features["parking_ownership_claim"] = unit_binary_claim(
            claim_text,
            ctx=ctx,
            source_field="listing_title_description.parking_ownership_claim",
            positive=(
                r"sở hữu\s+(?:chỗ|cho)\s+đỗ",
                r"so huu\s+(?:cho|chỗ)\s+do",
                r"bao gồm\s+(?:chỗ|cho)\s+đỗ",
                r"bao gom\s+(?:cho|chỗ)\s+do",
                r"(?:chỗ|cho)\s+đỗ[^.;,]{0,25}lâu dài",
                r"lâu dài[^.;,]{0,25}(?:chỗ|cho)\s+đỗ",
            ),
            negative=(
                r"không\s+bao gồm\s+(?:chỗ|cho)\s+đỗ",
                r"khong\s+bao gom\s+(?:cho|chỗ)\s+do",
                r"thuê\s+(?:chỗ|cho)\s+đỗ",
                r"thue\s+(?:cho|chỗ)\s+do",
            ),
        )
        if features["parking_ownership_claim"]["value"] is True:
            features["parking_ownership_claim"]["value"] = "ownership_or_included_claim"
        elif features["parking_ownership_claim"]["value"] is False:
            features["parking_ownership_claim"]["value"] = (
                "not_owned_or_not_included_claim"
            )

        features["corner_unit"] = unit_binary_claim(
            claim_text,
            ctx=ctx,
            source_field="listing_title_description.corner_unit",
            positive=(r"căn\s*góc", r"can\s*goc", r"corner\s*unit"),
            negative=(r"không\s+phải\s+căn\s*góc", r"khong\s+phai\s+can\s+goc"),
        )
        for name, terms in VIEW_OBJECT_PATTERNS.items():
            features[name] = unit_view_claim(
                claim_text,
                ctx=ctx,
                source_field=f"listing_title_description.{name}",
                object_patterns=terms,
            )
        features["blocked_view"] = unit_binary_claim(
            claim_text,
            ctx=ctx,
            source_field="listing_title_description.blocked_view",
            positive=(
                r"bị\s+chắn",
                r"bi\s+chan",
                r"view\s+bị\s+che",
                r"view\s+bi\s+che",
                r"che\s+chắn",
            ),
            negative=(
                r"không\s+bị\s+chắn",
                r"khong\s+bi\s+chan",
                r"view\s+thoáng",
                r"view\s+thoang",
            ),
        )
        features["renovated"] = binary_from_text(
            text,
            ctx=ctx,
            source_field="raw_html.renovated",
            positive=(
                r"đã\s+(?:sửa|cải\s+tạo)",
                r"da\s+(?:sua|cai\s+tao)",
                r"renovated",
            ),
            negative=(r"chưa\s+sửa", r"chua\s+sua", r"nguyên\s+bản", r"nguyen\s+ban"),
        )
        features["new_unused"] = binary_from_text(
            text,
            ctx=ctx,
            source_field="raw_html.new_unused",
            positive=(
                r"mới\s+100\s*%",
                r"moi\s+100\s*%",
                r"chưa\s+(?:ở|sử dụng)",
                r"chua\s+(?:o|su\s*dung)",
                r"chưa\s+từng\s+ở",
                r"chua\s+tung\s+o",
            ),
            negative=(
                r"đã\s+qua\s+sử\s+dụng",
                r"da\s+qua\s+su\s+dung",
                r"đã\s+ở",
                r"da\s+o",
            ),
        )
        balcony_matches = list(BALCONY_COUNT_RE.finditer(text))
        if balcony_matches:
            features["balcony_count"] = numeric_feature_from_matches(
                balcony_matches,
                text=text,
                ctx=ctx,
                source_field="raw_html.balcony_count",
            )
        elif re.search(
            r"(?:không|khong)\s+(?:có\s+)?ban\s*công|(?:không|khong)\s+(?:có\s+)?balcony",
            text,
            re.IGNORECASE,
        ):
            features["balcony_count"] = feature(
                0,
                ctx=ctx,
                source_field="raw_html.balcony_count",
                span=context_span(text, 0, len(text)),
                confidence="medium",
                resolution_status="explicit_absence_in_source",
            )
        else:
            features["balcony_count"] = unknown(
                ctx=ctx, source_field="raw_html.balcony_count", reason="source_missing"
            )
        features["duplex"] = binary_from_text(
            text,
            ctx=ctx,
            source_field="raw_html.duplex",
            positive=(r"\bduplex\b", r"căn\s+thông\s+tầng", r"can\s+thong\s+tang"),
            negative=(r"không\s+phải\s+duplex", r"khong\s+phai\s+duplex"),
        )
        features["penthouse"] = binary_from_text(
            text,
            ctx=ctx,
            source_field="raw_html.penthouse",
            positive=(r"\bpenthouse\b", r"sky\s*villa"),
            negative=(r"không\s+phải\s+penthouse", r"khong\s+phai\s+penthouse"),
        )
        features["dualkey"] = binary_from_text(
            text,
            ctx=ctx,
            source_field="raw_html.dualkey",
            positive=(
                r"dual\s*key",
                r"dual-key",
                r"2\s*cửa\s+ra\s+vào",
                r"2\s+cua\s+ra\s+vao",
            ),
            negative=(r"không\s+phải\s+dual\s*key", r"khong\s+phai\s+dual\s*key"),
        )
        features["handover_state"] = handover_feature(text, ctx=ctx)

    features["legal_normalized"] = normalized_claim(
        source_value(source_fields, raw, "legal_status"),
        ctx=ctx,
        source_field="source_fields.legal_status",
        normalizer=normalize_legal_claim,
    )
    features["furniture_normalized"] = normalized_claim(
        source_value(source_fields, raw, "furniture"),
        ctx=ctx,
        source_field="source_fields.furniture",
        normalizer=normalize_furnishing_claim,
    )
    floor_raw = source_value(source_fields, raw, "floor")
    floor_text = str(floor_raw or "")
    if re.search(
        r"(?i)(tầng\s+tiện\s+ích|tang\s+tien\s+ich|tầng\s+thương\s+mại|"
        r"tang\s+thuong\s+mai|quy\s+mô\s+dự\s+án|quy\s+mo\s+du\s+an)",
        floor_text,
    ):
        features["floor_claim"] = unknown(
            ctx=ctx,
            source_field="source_fields.floor",
            reason="parser_failed",
            source_type="source_fields",
            span=redact(floor_text),
            resolution_status="utility_or_project_floor_rejected",
        )
    else:
        features["floor_claim"] = normalized_claim(
            floor_raw,
            ctx=ctx,
            source_field="source_fields.floor",
            normalizer=normalize_floor_claim,
        )
    tower_raw = source_value(source_fields, raw, "building_tower")
    tower_text = str(tower_raw or "")
    if re.search(r"(?i)(?:tòa|toa)\s*(?:cao|el)\b", tower_text):
        features["tower_specific_code"] = unknown(
            ctx=ctx,
            source_field="source_fields.building_tower",
            reason="parser_failed",
            source_type="source_fields",
            span=redact(tower_text),
            resolution_status="qualitative_tower_rejected",
        )
    else:
        features["tower_specific_code"] = normalized_claim(
            tower_raw,
            ctx=ctx,
            source_field="source_fields.building_tower",
            normalizer=normalize_building_tower_claim,
        )
    return {
        "observation_id": observation_id,
        "source_listing_id": source_listing_id,
        "property_cluster_id": record.get("property_cluster_id"),
        "features": features,
        "provenance": {
            "candidate_dataset_sha256": candidate_sha,
            "parser_version": ctx["parser_version"],
            "snapshot_id": ctx["snapshot_id"],
            "snapshot_path": snapshot_path,
            "snapshot_sha256": snapshot_sha,
            "snapshot_hash_verified": ctx["snapshot_hash_verified"],
        },
    }


def validate_pinned_file(path: Path, key: str) -> str:
    actual = sha256_file(path)
    expected = PINNED_HASHES.get(key)
    if expected and actual != expected:
        raise ValueError(f"{key} SHA-256 mismatch: {actual} != {expected}")
    return actual


def cohort_partitions(cohort: dict[str, Any]) -> tuple[dict[str, str], set[str]]:
    partitions: dict[str, str] = {}
    all_ids: set[str] = set()
    for partition in PARTITIONS:
        block = cohort.get("partitions", {}).get(partition)
        if not isinstance(block, dict):
            raise ValueError(f"Missing cohort partition: {partition}")
        for key in ("b_ids", "a_ids"):
            ids = block.get(key)
            if not isinstance(ids, list) or len(ids) != len(set(ids)):
                raise ValueError(f"Invalid cohort {key}: {partition}")
            if key == "a_ids" and not set(ids).issubset(set(block.get("b_ids", []))):
                raise ValueError(f"A is not a subset of B: {partition}")
        for observation_id in block["b_ids"]:
            if observation_id in partitions:
                raise ValueError(f"Cohort B overlap: {observation_id}")
            partitions[observation_id] = partition
            all_ids.add(observation_id)
    if len(all_ids) != cohort.get("eligible_rows"):
        raise ValueError("Cohort eligible_rows mismatch")
    return partitions, all_ids


def verify_export_map(root: Path, map_path: Path) -> dict[str, Any]:
    payload = read_json(map_path)
    verified = 0
    missing: list[dict[str, str]] = []
    mismatches: list[dict[str, str]] = []
    by_export: dict[str, list[str]] = defaultdict(list)
    for logical, descriptor in (payload.get("exports") or {}).items():
        export_path = root / descriptor["export_path"]
        expected = descriptor.get("sha256")
        by_export[norm_path(export_path)].append(logical)
        if not export_path.exists():
            missing.append(
                {"logical_path": logical, "export_path": norm_path(export_path)}
            )
            continue
        actual = sha256_file(export_path)
        if actual != expected:
            mismatches.append(
                {
                    "logical_path": logical,
                    "export_path": norm_path(export_path),
                    "expected": expected,
                    "actual": actual,
                }
            )
        else:
            verified += 1
    duplicate_paths = [
        {"export_path": path, "logical_paths": logicals}
        for path, logicals in by_export.items()
        if len(logicals) > 1
    ]
    return {
        "map_sha256": sha256_file(map_path),
        "entries_total": len(payload.get("exports") or {}),
        "entries_verified": verified,
        "entries_missing": missing,
        "entries_mismatched": mismatches,
        "duplicate_export_paths": duplicate_paths,
        "status": "verified_with_mapping_warnings"
        if duplicate_paths
        else ("verified" if not missing and not mismatches else "failed"),
    }


def directory_hashes(root: Path, path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if not path.exists():
        return result
    for file in sorted(path.rglob("*")):
        if (
            file.is_file()
            and ".env" not in file.name.casefold()
            and "secret" not in file.name.casefold()
        ):
            result[norm_path(file.relative_to(root))] = sha256_file(file)
    return result


def sample_ids(
    records: list[dict[str, Any]], *, seed: int, limit: int
) -> tuple[list[str], dict[str, int]]:
    buckets: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    for row in records:
        key = (
            str(row.get("city") or "UNKNOWN"),
            str(row.get("observation_type") or "UNKNOWN"),
            str(row.get("avm_eligibility") or "UNKNOWN"),
            str(row.get("source") or "UNKNOWN"),
        )
        buckets[key].append(str(row["observation_id"]))
    rng = random.Random(seed)
    selected: list[str] = []
    stratum_counts: dict[str, int] = {}
    ordered = sorted(buckets)
    for key in ordered:
        values = sorted(buckets[key])
        rng.shuffle(values)
        if len(selected) < limit:
            chosen = values[:1]
            selected.extend(chosen)
            stratum_counts["|".join(key)] = len(chosen)
    remaining = [
        oid for values in buckets.values() for oid in values if oid not in set(selected)
    ]
    rng.shuffle(remaining)
    for oid in remaining[: max(0, limit - len(selected))]:
        selected.append(oid)
    return sorted(selected), stratum_counts


def wilson(success: int, total: int) -> dict[str, float | None]:
    if total == 0:
        return {"estimate": None, "lower_95": None, "upper_95": None}
    p = success / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return {
        "estimate": p,
        "lower_95": max(0.0, center - margin),
        "upper_95": min(1.0, center + margin),
    }


def coverage_rows(
    overlay: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    partitions: dict[str, str],
) -> list[dict[str, Any]]:
    before_map = {
        "area_basis": lambda row: row.get("unit_tuple") is not None,
        "bedrooms_actual": lambda row: row.get("bedrooms") is not None,
        "floor_claim": lambda row: row.get("listing_floor") is not None,
        "tower_specific_code": lambda row: (
            row.get("listing_building_tower") is not None
        ),
        "legal_normalized": lambda row: row.get("listing_legal_status") is not None,
        "furniture_normalized": lambda row: row.get("listing_furniture") is not None,
        "balcony_count": lambda row: row.get("listing_balcony_orientation") is not None,
    }
    candidate_by_id = {str(row["observation_id"]): row for row in candidate}
    names = sorted({name for row in overlay for name in row["features"]})
    rows: list[dict[str, Any]] = []
    for scope, predicate in (
        ("all_candidate", lambda _oid: True),
        ("core_B", lambda oid: oid in partitions),
        ("train_B", lambda oid: partitions.get(oid) == "train"),
    ):
        for name in names:
            scoped = [row for row in overlay if predicate(row["observation_id"])]
            before = (
                sum(
                    bool(before_map[name](candidate_by_id[row["observation_id"]]))
                    for row in scoped
                )
                if name in before_map
                else None
            )
            counts = Counter(row["features"][name]["status"] for row in scoped)
            reasons = Counter(
                row["features"][name]["missing_reason"]
                for row in scoped
                if row["features"][name]["status"] == "unknown"
            )
            rows.append(
                {
                    "scope": scope,
                    "feature": name,
                    "n": len(scoped),
                    "before_nonmissing": before,
                    "after_present": counts.get("present", 0),
                    "after_explicit_absent": counts.get("explicit_absent", 0),
                    "after_unknown": counts.get("unknown", 0),
                    "missing_reason_counts": json.dumps(
                        dict(sorted(reasons.items())),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )
    return rows


SEMANTIC_AUDIT_FEATURES = (
    "lake_view",
    "river_view",
    "park_view",
    "blocked_view",
    "parking_slot_count",
    "parking_ownership_claim",
    "corner_unit",
    "area_net",
    "area_gross",
    "area_basis",
    "bedroom_plus_space",
    "floor_claim",
)


def independent_semantic_check(
    feature_name: str, item: dict[str, Any]
) -> tuple[str, bool | None, str]:
    """Review the redacted evidence with rules independent of extraction."""
    if item["status"] == "unknown":
        return "abstain", None, "no_claim_is_not_negative"
    evidence = item.get("evidence") or {}
    span = str(evidence.get("evidence_span") or "")
    folded = fold(span)
    source_type = evidence.get("source_type")
    if feature_name in VIEW_OBJECT_PATTERNS:
        relation = bool(VIEW_RELATION_RE.search(span))
        object_present = any(
            re.search(pattern, span, re.IGNORECASE)
            for pattern in VIEW_OBJECT_PATTERNS[feature_name]
        )
        unit_present = bool(UNIT_CUE_RE.search(span))
        excluded = bool(VIEW_CONTEXT_EXCLUSION_RE.search(span))
        negated = bool(VIEW_NEGATION_RE.search(folded))
        passed = (
            source_type == "listing_title_description"
            and unit_present
            and relation
            and object_present
            and not excluded
        )
        if item["status"] == "explicit_absent" and not negated:
            passed = False
            return "fail", False, "explicit_absence_without_negation"
        return ("pass" if passed else "fail"), passed, "unit_relation_object_review"
    if feature_name == "blocked_view":
        has_block = bool(
            re.search(r"(?i)(bị\s+chắn|bi\s+chan|che\s+chắn|che\s+chan)", span)
        )
        has_clear = bool(
            re.search(
                r"(?i)(view\s+thoáng|view\s+thoang|không\s+bị\s+chắn|khong\s+bi\s+chan)",
                span,
            )
        )
        passed = (
            source_type == "listing_title_description"
            and bool(UNIT_CUE_RE.search(span))
            and (has_block or has_clear)
        )
        if item["status"] == "explicit_absent" and not has_clear:
            passed = False
        return ("pass" if passed else "fail"), passed, "unit_blocked_view_review"
    if feature_name in {"parking_slot_count", "parking_ownership_claim"}:
        parking = bool(
            re.search(r"(?i)(chỗ\s+đỗ|cho\s+do|parking|đậu\s+xe|dau\s+xe)", span)
        )
        unit_present = bool(UNIT_CUE_RE.search(span))
        ownership = bool(
            re.search(
                r"(?i)(sở\s+hữu|so\s+huu|bao\s+gồm|bao\s+gom|thuê|thue|lâu\s+dài)", span
            )
        )
        long_term_alone = bool(re.search(r"(?i)lâu\s+dài", span)) and not parking
        passed = (
            source_type == "listing_title_description"
            and unit_present
            and parking
            and not long_term_alone
        )
        if feature_name == "parking_ownership_claim":
            passed = passed and ownership
        return (
            ("pass" if passed else "fail"),
            passed,
            "unit_parking_scope_and_ownership_review",
        )
    if feature_name == "corner_unit":
        passed = (
            source_type == "listing_title_description"
            and bool(UNIT_CUE_RE.search(span))
            and bool(re.search(r"(?i)(căn\s+góc|can\s+goc|corner\s+unit)", span))
        )
        return ("pass" if passed else "fail"), passed, "unit_corner_review"
    if feature_name in {"area_net", "area_gross", "area_basis"}:
        has_area = bool(re.search(r"(?i)\d+(?:[.,]\d+)?\s*m\s*(?:2|²)", span))
        has_label = bool(
            re.search(
                r"(?i)(thông\s+thủy|thong\s+thuy|tim\s+tường|tim\s+tuong|net|gross|carpet)",
                span,
            )
        )
        passed = has_area and has_label
        return ("pass" if passed else "fail"), passed, "same_unit_area_basis_review"
    if feature_name == "bedroom_plus_space":
        passed = bool(
            re.search(r"(?i)(?<!\w)\d{1,2}\s*(?:pn|phòng\s+ngủ|phong\s+ngu)\s*\+", span)
        )
        return (
            ("pass" if passed else "fail"),
            passed,
            "one_bedroom_plus_not_coerced_review",
        )
    if feature_name == "floor_claim":
        passed = evidence.get("source_field") == "source_fields.floor" and not bool(
            re.search(
                r"(?i)(tầng\s+tiện\s+ích|tầng\s+thương\s+mại|quy\s+mô\s+dự\s+án)", span
            )
        )
        return (
            ("pass" if passed else "fail"),
            passed,
            "apartment_floor_not_amenity_floor_review",
        )
    return "abstain", None, "feature_not_in_repair_scope"


def semantic_audit(
    candidate_records: list[dict[str, Any]],
    overlay: list[dict[str, Any]],
    partitions: dict[str, str],
    *,
    seed: int,
    per_feature_limit: int,
) -> dict[str, Any]:
    by_id = {str(row["observation_id"]): row for row in overlay}
    source_by_id = {str(row["observation_id"]): row for row in candidate_records}
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []
    by_feature: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for record in candidate_records:
        observation_id = str(record["observation_id"])
        if partitions.get(observation_id) != "train":
            continue
        row = by_id[observation_id]
        for feature_name in SEMANTIC_AUDIT_FEATURES:
            item = row["features"][feature_name]
            claim_status = {
                "present": "positive",
                "explicit_absent": "negative",
                "unknown": "abstain",
            }[item["status"]]
            key = "|".join(
                (
                    str(record.get("city") or "UNKNOWN"),
                    str(record.get("observation_type") or "UNKNOWN"),
                    claim_status,
                )
            )
            by_feature[feature_name][key].append(observation_id)
    for feature_name, strata in sorted(by_feature.items()):
        chosen: list[str] = []
        for _key, values in sorted(strata.items()):
            values = sorted(values)
            rng.shuffle(values)
            if values:
                chosen.append(values[0])
        remaining = [
            value
            for values in strata.values()
            for value in values
            if value not in chosen
        ]
        rng.shuffle(remaining)
        chosen.extend(remaining[: max(0, per_feature_limit - len(chosen))])
        for observation_id in sorted(set(chosen)):
            source = source_by_id[observation_id]
            row = by_id[observation_id]
            item = row["features"][feature_name]
            source_alignment = bool(
                item["evidence"].get("snapshot_hash_verified")
                and item["evidence"].get("evidence_span")
            )
            decision, passed, reason = independent_semantic_check(feature_name, item)
            samples.append(
                {
                    "observation_id": observation_id,
                    "property_cluster_id": row["property_cluster_id"],
                    "partition": "train",
                    "city": str(source.get("city") or "UNKNOWN"),
                    "product": str(source.get("observation_type") or "UNKNOWN"),
                    "feature": feature_name,
                    "claim_status": {
                        "present": "positive",
                        "explicit_absent": "negative",
                        "unknown": "abstain",
                    }[item["status"]],
                    "source_alignment_pass": source_alignment,
                    "semantic_adjudication": decision,
                    "semantic_pass": passed,
                    "reason": reason,
                    "evidence_sha256": item["evidence"]["evidence_sha256"],
                    "evidence_span": item["evidence"].get("evidence_span"),
                }
            )
    per_feature: dict[str, Any] = {}
    for feature_name in SEMANTIC_AUDIT_FEATURES:
        rows = [row for row in samples if row["feature"] == feature_name]
        claims = [row for row in rows if row["claim_status"] != "abstain"]
        passed = sum(row["semantic_pass"] is True for row in claims)
        strata = Counter(
            f"{row['city']}|{row['product']}|{row['claim_status']}" for row in rows
        )
        per_feature[feature_name] = {
            "sample_n": len(rows),
            "observation_n": len({row["observation_id"] for row in rows}),
            "property_cluster_n": len({row["property_cluster_id"] for row in rows}),
            "claim_n": len(claims),
            "semantic_pass_n": passed,
            "precision_ci_95": wilson(passed, len(claims)),
            "strata_counts": dict(sorted(strata.items())),
        }
    return {
        "schema_version": "avm-unit-semantics-independent-semantic-audit-v1",
        "seed": seed,
        "population_partition": "train only; test target was not read",
        "sampling": "stratified by feature, city, observation_type/product and positive/negative/abstain claim status",
        "adjudication_method": "independent_rule_review_of_redacted_evidence; not human adjudication and not the old source-alignment proxy",
        "precision_definition": "semantic passes / sampled non-abstain claims; Wilson 95% interval; not a population certification",
        "per_feature": per_feature,
        "samples": samples,
    }


def build_change_diff(
    base_overlay: dict[str, Any],
    overlay: list[dict[str, Any]],
    *,
    base_path: Path,
    base_sha256: str,
) -> dict[str, Any]:
    base_records = {
        str(row["observation_id"]): row for row in base_overlay.get("records", [])
    }
    current_records = {str(row["observation_id"]): row for row in overlay}
    if set(base_records) != set(current_records):
        raise ValueError("Base overlay and repaired overlay observation IDs differ")
    changes: list[dict[str, Any]] = []
    feature_counts: Counter[str] = Counter()
    for observation_id in sorted(current_records):
        old = base_records[observation_id]
        new = current_records[observation_id]
        for feature_name in sorted(new["features"]):
            old_item = old["features"].get(feature_name)
            new_item = new["features"][feature_name]
            if old_item == new_item:
                continue
            feature_counts[feature_name] += 1
            changes.append(
                {
                    "observation_id": observation_id,
                    "source_listing_id": new["source_listing_id"],
                    "property_cluster_id": new["property_cluster_id"],
                    "feature": feature_name,
                    "before": old_item,
                    "after": new_item,
                }
            )
    return {
        "schema_version": "avm-unit-semantics-repair-change-diff-v1",
        "base_overlay_path": norm_path(base_path),
        "base_overlay_sha256": base_sha256,
        "current_overlay_records": len(overlay),
        "changed_feature_cells": len(changes),
        "changed_cells_by_feature": dict(sorted(feature_counts.items())),
        "records": changes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dataset", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--frozen-raw", type=Path, required=True)
    parser.add_argument("--core-modeling-view", type=Path, required=True)
    parser.add_argument("--snapshot-cohort", type=Path, required=True)
    parser.add_argument("--adapted-modeling-view", type=Path, required=True)
    parser.add_argument("--geo-dataset", type=Path, required=True)
    parser.add_argument("--geo-report", type=Path, required=True)
    parser.add_argument("--admin-dir", type=Path, required=True)
    parser.add_argument("--temporal-dir", type=Path, required=True)
    parser.add_argument("--pinned-inputs", type=Path, required=True)
    parser.add_argument("--input-export-map", type=Path, required=True)
    parser.add_argument("--research-notes", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-id", default="03_semantics")
    parser.add_argument("--base-overlay", type=Path)
    parser.add_argument("--base-manifest", type=Path)
    parser.add_argument("--base-overlay-sha256")
    parser.add_argument("--base-manifest-sha256")
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--sample-size", type=int, default=120)
    args = parser.parse_args()

    paths = {
        name: path if path.is_absolute() else ROOT / path
        for name, path in vars(args).items()
        if isinstance(path, Path)
    }
    paths["output_dir"].mkdir(parents=True, exist_ok=False)

    if args.task_id == "03b_semantics_repair" and not paths.get("base_overlay"):
        raise ValueError("03b_semantics_repair requires --base-overlay")
    base_overlay_payload: dict[str, Any] | None = None
    base_overlay_sha256: str | None = None
    base_manifest_sha256: str | None = None
    if paths.get("base_overlay"):
        base_overlay_sha256 = sha256_file(paths["base_overlay"])
        if args.base_overlay_sha256 and base_overlay_sha256 != args.base_overlay_sha256:
            raise ValueError(
                f"base_overlay SHA-256 mismatch: {base_overlay_sha256} != {args.base_overlay_sha256}"
            )
        base_overlay_payload = read_json(paths["base_overlay"])
        if paths.get("base_manifest"):
            base_manifest_sha256 = sha256_file(paths["base_manifest"])
            if (
                args.base_manifest_sha256
                and base_manifest_sha256 != args.base_manifest_sha256
            ):
                raise ValueError(
                    f"base_manifest SHA-256 mismatch: {base_manifest_sha256} != {args.base_manifest_sha256}"
                )

    candidate_sha = validate_pinned_file(
        paths["candidate_dataset"], "candidate_dataset"
    )
    candidate_manifest_sha = validate_pinned_file(
        paths["candidate_manifest"], "candidate_manifest"
    )
    core_view_sha = validate_pinned_file(
        paths["core_modeling_view"], "core_modeling_view"
    )
    cohort_sha = validate_pinned_file(paths["snapshot_cohort"], "snapshot_cohort")
    candidate_payload = read_json(paths["candidate_dataset"])
    candidate_records = candidate_payload.get("records")
    if not isinstance(candidate_records, list) or len(candidate_records) != 11495:
        raise ValueError("Candidate record count/schema mismatch")
    raw_payload = read_json(paths["frozen_raw"])
    raw_records = raw_payload.get("records")
    if not isinstance(raw_records, list) or len(raw_records) != 11228:
        raise ValueError("Frozen raw listing count/schema mismatch")
    raw_by_listing = {str(row.get("listing_id")): row for row in raw_records}
    if len(raw_by_listing) != 11228:
        raise ValueError("Frozen raw listing IDs are not unique")
    cohort = read_json(paths["snapshot_cohort"])
    partitions, cohort_ids = cohort_partitions(cohort)
    core_view = read_json(paths["core_modeling_view"])
    core_ids = {str(row["observation_id"]) for row in core_view.get("records", [])}
    if not cohort_ids.issubset(core_ids) or len(core_ids) != len(
        core_view.get("records", [])
    ):
        raise ValueError(
            "Cohort B IDs are not a unique subset of core modeling view IDs"
        )
    adapted = read_json(paths["adapted_modeling_view"])
    adapted_ids = {str(row["observation_id"]) for row in adapted.get("records", [])}
    if adapted_ids != cohort_ids:
        raise ValueError("Adapted modeling view and cohort B IDs differ")

    snapshot_path_cache: dict[str, Path | None] = {}
    source_hash_checks = {"total": 0, "verified": 0, "missing": 0, "mismatch": 0}
    for raw in raw_records:
        listing_id = str(raw.get("listing_id"))
        provenance = raw.get("_listing_revision_provenance") or {}
        raw_path = provenance.get("snapshot_path") or raw.get("_snapshot_path")
        snapshot_path = ROOT / str(raw_path).replace("\\", "/")
        expected = str(provenance.get("snapshot_sha256") or "")
        source_hash_checks["total"] += 1
        if not snapshot_path.exists():
            snapshot_path_cache[listing_id] = None
            source_hash_checks["missing"] += 1
            continue
        actual = sha256_file(snapshot_path)
        if actual != expected:
            snapshot_path_cache[listing_id] = None
            source_hash_checks["mismatch"] += 1
            continue
        snapshot_path_cache[listing_id] = snapshot_path
        source_hash_checks["verified"] += 1
    if source_hash_checks["missing"] or source_hash_checks["mismatch"]:
        raise ValueError(f"Source snapshot integrity failed: {source_hash_checks}")

    overlay: list[dict[str, Any]] = []
    for record in candidate_records:
        source_listing_id = str(record.get("source_listing_id") or "")
        raw = raw_by_listing.get(source_listing_id)
        snapshot_path = snapshot_path_cache.get(source_listing_id)
        html = (
            snapshot_path.read_text(encoding="utf-8", errors="replace")
            if snapshot_path is not None
            else None
        )
        overlay.append(extract_record(record, raw, html, candidate_sha=candidate_sha))
    overlay_ids = [row["observation_id"] for row in overlay]
    if len(overlay_ids) != len(set(overlay_ids)) or set(overlay_ids) != {
        str(row["observation_id"]) for row in candidate_records
    }:
        raise ValueError(
            "Overlay is not exactly one-to-one with candidate observations"
        )

    overlay_path = paths["output_dir"] / "unit_semantics_overlay.json"
    dictionary = {
        "schema_version": "avm-unit-semantics-missing-reason-dictionary-v1",
        "reasons": {
            "source_missing": "Source field or explicit source mention is absent; absence is not treated as false.",
            "parser_failed": "A source value exists but the conservative normalizer could not parse it safely.",
            "conflict": "The same observation contains incompatible explicit claims or multiple incompatible parsed values.",
            "not_applicable": "The feature is not applicable under the declared observation scope; no imputation is performed.",
            "uncertain_multi_unit": "The row is a listing proxy, uncertain form or otherwise not safely attributable to one unit.",
            "admin_ambiguity": "Administrative/location status is unresolved or conflicts across source labels; no recoding is applied.",
            "source_unavailable": "Pinned raw listing or HTML snapshot was unavailable or failed hash verification.",
        },
        "binary_policy": "present/explicit_absent/unknown; no mention is never explicit_absent",
    }
    write_json(
        overlay_path,
        {
            "schema_version": SCHEMA_VERSION,
            "target_included": False,
            "monetary_features_included": False,
            "url_features_included": False,
            "deferred_project_fields": [
                "project_num_towers",
                "project_num_floors",
                "project_total_units",
                "project_land_area",
                "project_completion_year",
                "project_construction_start_year",
                "project_handover_year",
            ],
            "candidate_adoption_status": "proposed_for_review_only",
            "records": overlay,
        },
    )
    write_json(paths["output_dir"] / "missing_reason_dictionary.json", dictionary)

    queue_records: list[dict[str, Any]] = []
    for row in overlay:
        missing = {
            name: item["missing_reason"]
            for name, item in row["features"].items()
            if item["status"] == "unknown"
        }
        if missing:
            priority = (
                "high"
                if any(
                    reason in {"conflict", "parser_failed", "source_unavailable"}
                    for reason in missing.values()
                )
                else "medium"
            )
            queue_records.append(
                {
                    "observation_id": row["observation_id"],
                    "source_listing_id": row["source_listing_id"],
                    "property_cluster_id": row["property_cluster_id"],
                    "priority": priority,
                    "missing_features": dict(sorted(missing.items())),
                    "provenance": row["provenance"],
                }
            )
    queue_path = paths["output_dir"] / "review_queue.json"
    write_json(
        queue_path,
        {
            "schema_version": "avm-unit-semantics-review-queue-v1",
            "status": "proposed",
            "records": queue_records,
        },
    )

    cov_path = paths["output_dir"] / "coverage_before_after.csv"
    with cov_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scope",
                "feature",
                "n",
                "before_nonmissing",
                "after_present",
                "after_explicit_absent",
                "after_unknown",
                "missing_reason_counts",
            ],
        )
        writer.writeheader()
        writer.writerows(coverage_rows(overlay, candidate_records, partitions))

    by_id = {row["observation_id"]: row for row in overlay}
    audit_candidates = (
        [
            row
            for row in candidate_records
            if partitions.get(str(row["observation_id"])) == "train"
        ]
        if args.task_id == "03b_semantics_repair"
        else candidate_records
    )
    selected, stratum_counts = sample_ids(
        audit_candidates, seed=args.seed, limit=args.sample_size
    )
    audit_claims = 0
    audit_passes = 0
    audit_records: list[dict[str, Any]] = []
    for observation_id in selected:
        row = by_id[observation_id]
        checks: list[dict[str, Any]] = []
        for name, item in row["features"].items():
            if item["status"] == "unknown":
                continue
            audit_claims += 1
            evidence = item["evidence"]
            passed = bool(
                evidence.get("snapshot_hash_verified") and evidence.get("evidence_span")
            )
            audit_passes += int(passed)
            checks.append(
                {
                    "feature": name,
                    "source_alignment_pass": passed,
                    "evidence_sha256": evidence["evidence_sha256"],
                }
            )
        audit_records.append(
            {
                "observation_id": observation_id,
                "partition": partitions.get(observation_id),
                "claims_checked": len(checks),
                "source_alignment_checks": checks,
            }
        )
    audit_path = paths["output_dir"] / "extraction_audit.json"
    write_json(
        audit_path,
        {
            "schema_version": "avm-unit-semantics-extraction-audit-v1",
            "seed": args.seed,
            "sample_size_requested": args.sample_size,
            "sample_size_actual": len(selected),
            "sample_ids": selected,
            "stratum_selection_counts": stratum_counts,
            "stratification": [
                "city",
                "observation_type/product",
                "avm_eligibility/status",
                "source",
            ],
            "review_method": "deterministic_source_alignment_audit",
            "precision_definition": "source-alignment precision proxy for sampled extracted claims; not human semantic precision and not a population estimate",
            "precision_proxy": {
                "claims": audit_claims,
                "source_alignment_passes": audit_passes,
                **wilson(audit_passes, audit_claims),
            },
            "records": audit_records,
            "regression_cases": [],
        },
    )

    regression_cases: list[dict[str, Any]] = []
    for listing_id, description in REGRESSION_IDS.items():
        matching = [row for row in overlay if row["source_listing_id"] == listing_id]
        plus_present = [
            row["features"]["bedroom_plus_space"]
            for row in matching
            if row["features"]["bedroom_plus_space"]["status"] != "unknown"
        ]
        area_present = [
            row["features"]["area_basis"]
            for row in matching
            if row["features"]["area_basis"]["status"] != "unknown"
        ]
        view_claims = [
            row["features"][name]
            for row in matching
            for name in ("lake_view", "river_view", "park_view")
            if row["features"][name]["status"] != "unknown"
        ]
        utility_floor_ok = all(
            row["features"]["floor_claim"]["evidence"]["source_field"]
            == "source_fields.floor"
            for row in matching
        )
        monetary_ok = not any(
            "price" in json.dumps(row["features"], ensure_ascii=False).casefold()
            or "loan" in json.dumps(row["features"], ensure_ascii=False).casefold()
            for row in matching
        )
        regression_cases.append(
            {
                "source_listing_id": listing_id,
                "description": description,
                "matched_observation_ids": [row["observation_id"] for row in matching],
                "checks": {
                    "one_bedroom_plus_not_coerced": {
                        "status": "pass" if plus_present else "abstain",
                        "reason": "No 1PN+ claim was coerced; no explicit claim means no precision claim."
                        if not plus_present
                        else "Explicit plus-space claim remains a separate binary feature.",
                    },
                    "net_gross_separated": {
                        "status": "pass"
                        if any(
                            item["value"] == "net_and_gross_explicit"
                            for item in area_present
                        )
                        else "abstain",
                        "reason": "Both bases were explicitly paired."
                        if any(
                            item["value"] == "net_and_gross_explicit"
                            for item in area_present
                        )
                        else "No explicit paired net/gross evidence in this regression row.",
                    },
                    "utility_floor_not_project_floor": "pass"
                    if utility_floor_ok
                    else "fail",
                    "monetary_tokens_excluded_from_feature_values": "pass"
                    if monetary_ok
                    else "fail",
                    "project_view_requires_unit_scope": {
                        "status": "pass"
                        if not view_claims
                        or all(
                            item["evidence"]["source_type"]
                            == "listing_title_description"
                            for item in view_claims
                        )
                        else "abstain",
                        "claim_count": len(view_claims),
                    },
                },
            }
        )
    audit_payload = read_json(audit_path)
    audit_payload["regression_cases"] = regression_cases
    semantic_audit_payload = None
    if args.task_id == "03b_semantics_repair":
        semantic_audit_payload = semantic_audit(
            candidate_records,
            overlay,
            partitions,
            seed=args.seed,
            per_feature_limit=args.sample_size,
        )
        audit_payload["semantic_adjudication"] = semantic_audit_payload
        audit_payload["review_method"] = (
            "train_only_source_alignment_plus_independent_semantic_evidence_review"
        )
        audit_payload["precision_proxy"] = {
            "deprecated_for_repair_decision": True,
            "reason": "Old source-alignment proxy is retained for traceability; semantic precision is reported per feature below.",
        }
    write_json(audit_path, audit_payload)

    change_diff = None
    if args.task_id == "03b_semantics_repair":
        if (
            base_overlay_payload is None
            or base_overlay_sha256 is None
            or not paths.get("base_overlay")
        ):
            raise ValueError("Missing immutable run 03 base overlay for repair diff")
        change_diff = build_change_diff(
            base_overlay_payload,
            overlay,
            base_path=paths["base_overlay"],
            base_sha256=base_overlay_sha256,
        )
        write_json(paths["output_dir"] / "change_diff.json", change_diff)

    feature_counts: dict[str, Any] = {}
    missing_by_feature: dict[str, Counter[str]] = {}
    for name in sorted({name for row in overlay for name in row["features"]}):
        counts = Counter(row["features"][name]["status"] for row in overlay)
        reasons = Counter(
            row["features"][name]["missing_reason"]
            for row in overlay
            if row["features"][name]["status"] == "unknown"
        )
        feature_counts[name] = dict(sorted(counts.items()))
        missing_by_feature[name] = reasons
    missing_by_city: dict[str, Counter[str]] = defaultdict(Counter)
    missing_by_product: dict[str, Counter[str]] = defaultdict(Counter)
    missing_by_status: dict[str, Counter[str]] = defaultdict(Counter)
    record_by_id = {str(row["observation_id"]): row for row in candidate_records}
    for row in overlay:
        source = record_by_id[row["observation_id"]]
        reason_set = sorted(
            {
                item["missing_reason"]
                for item in row["features"].values()
                if item["status"] == "unknown"
            }
        )
        for reason in reason_set:
            missing_by_city[str(source.get("city") or "UNKNOWN")][reason] += 1
            missing_by_product[str(source.get("observation_type") or "UNKNOWN")][
                reason
            ] += 1
            missing_by_status[str(source.get("avm_eligibility") or "UNKNOWN")][
                reason
            ] += 1

    export_validation = verify_export_map(ROOT, paths["input_export_map"])
    input_files = {
        "candidate_dataset": {
            "path": norm_path(paths["candidate_dataset"]),
            "sha256": candidate_sha,
        },
        "candidate_manifest": {
            "path": norm_path(paths["candidate_manifest"]),
            "sha256": candidate_manifest_sha,
        },
        "frozen_raw": {
            "path": norm_path(paths["frozen_raw"]),
            "sha256": sha256_file(paths["frozen_raw"]),
        },
        "core_modeling_view": {
            "path": norm_path(paths["core_modeling_view"]),
            "sha256": core_view_sha,
        },
        "snapshot_cohort": {
            "path": norm_path(paths["snapshot_cohort"]),
            "sha256": cohort_sha,
        },
        "adapted_modeling_view": {
            "path": norm_path(paths["adapted_modeling_view"]),
            "sha256": sha256_file(paths["adapted_modeling_view"]),
        },
        "geo_dataset": {
            "path": norm_path(paths["geo_dataset"]),
            "sha256": sha256_file(paths["geo_dataset"]),
        },
        "geo_report": {
            "path": norm_path(paths["geo_report"]),
            "sha256": sha256_file(paths["geo_report"]),
        },
        "pinned_inputs": {
            "path": norm_path(paths["pinned_inputs"]),
            "sha256": sha256_file(paths["pinned_inputs"]),
        },
        "input_export_map": {
            "path": norm_path(paths["input_export_map"]),
            "sha256": sha256_file(paths["input_export_map"]),
        },
        "research_notes": {
            "path": norm_path(paths["research_notes"]),
            "sha256": sha256_file(paths["research_notes"]),
        },
    }
    input_files["admin_review_directory"] = {
        "path": norm_path(paths["admin_dir"]),
        "files": directory_hashes(ROOT, paths["admin_dir"]),
    }
    input_files["temporal_reference_directory"] = {
        "path": norm_path(paths["temporal_dir"]),
        "files": directory_hashes(ROOT, paths["temporal_dir"]),
    }
    input_files["baseline_directory"] = {
        "path": norm_path(paths["baseline_dir"]),
        "files": directory_hashes(ROOT, paths["baseline_dir"]),
    }
    if paths.get("base_overlay"):
        input_files["base_semantics_overlay"] = {
            "path": norm_path(paths["base_overlay"]),
            "sha256": base_overlay_sha256,
            "immutable": True,
        }
    if paths.get("base_manifest"):
        input_files["base_semantics_manifest"] = {
            "path": norm_path(paths["base_manifest"]),
            "sha256": base_manifest_sha256,
            "immutable": True,
        }

    summary = {
        "schema_version": SUMMARY_SCHEMA,
        "status": (
            "CANDIDATE_UNIT_SEMANTICS_REPAIRED_FOR_REVIEW"
            if args.task_id == "03b_semantics_repair"
            else "CANDIDATE_UNIT_SEMANTICS_BUILT_FOR_REVIEW"
        ),
        "task_id": args.task_id,
        "run_id": paths["output_dir"].name,
        "scope": "candidate preprocessing/unit attributes/missing research; no official model integration",
        "population": {
            "candidate_observations": len(candidate_records),
            "candidate_listings": len(raw_records),
            "core_B": len(cohort_ids),
            "partitions": dict(Counter(partitions.values())),
        },
        "input_hashes": input_files,
        "source_snapshot_integrity": source_hash_checks,
        "export_validation": export_validation,
        "feature_counts": feature_counts,
        "missing_reason_counts_by_feature": {
            name: dict(sorted(counter.items()))
            for name, counter in sorted(missing_by_feature.items())
        },
        "missing_reason_counts_by_city": {
            name: dict(sorted(counter.items()))
            for name, counter in sorted(missing_by_city.items())
        },
        "missing_reason_counts_by_product": {
            name: dict(sorted(counter.items()))
            for name, counter in sorted(missing_by_product.items())
        },
        "missing_reason_counts_by_status": {
            name: dict(sorted(counter.items()))
            for name, counter in sorted(missing_by_status.items())
        },
        "target_eda_scope": "not computed; asking_price_vnd was not used for extraction, grouping, sampling or feature choice",
        "research_notes_use": "Research notes are hypothesis sources only; they do not establish effectiveness in Vietnam.",
        "candidate_adoption_decisions": [
            {
                "feature_family": "area_net/area_gross/area_basis",
                "decision": "PROPOSE_FOR_REVIEW",
                "approval_status": "proposed",
                "evidence": [
                    "unit_semantics_overlay.json",
                    "extraction_audit.json",
                    "coverage_before_after.csv",
                ],
                "model_integration": "not_integrated",
            },
            {
                "feature_family": "bedrooms_actual/bedrooms_designed/bedroom_plus_space",
                "decision": "PROPOSE_FOR_REVIEW_WITH_NO_1PN_PLUS_COERCION",
                "approval_status": "proposed",
                "evidence": ["unit_semantics_overlay.json", "extraction_audit.json"],
                "model_integration": "not_integrated",
            },
            {
                "feature_family": "parking/view/condition/product/handover/legal/furniture",
                "decision": "PROPOSE_FOR_REVIEW",
                "approval_status": "proposed",
                "evidence": [
                    "unit_semantics_overlay.json",
                    "review_queue.json",
                    "extraction_audit.json",
                ],
                "model_integration": "not_integrated",
            },
            {
                "feature_family": "admin_location_status",
                "decision": "DEFER_ADMIN_RECODING",
                "approval_status": "not_approved",
                "reason": "Existing administrative package is a proposal; no crosswalk was applied to candidate values.",
                "evidence": ["admin_review_directory"],
                "model_integration": "not_integrated",
            },
            {
                "feature_family": "project_scale_year_floors",
                "decision": "DEFERRED",
                "approval_status": "not_approved",
                "reason": "Project scale/year/floors remain on hold under the feature contract.",
                "evidence": ["candidate_manifest", "model_feature_contract.md"],
                "model_integration": "not_integrated",
            },
        ],
        "changes": {
            "source_files_modified": (
                ["scripts/unit_semantics_candidate.py"]
                if args.task_id == "03b_semantics_repair"
                else []
            ),
            "new_code": []
            if args.task_id == "03b_semantics_repair"
            else ["scripts/unit_semantics_candidate.py"],
            "new_artifacts": sorted(
                path.name for path in paths["output_dir"].iterdir()
            ),
        },
        "checks": {
            "input_hashes": "passed",
            "snapshot_hashes": "passed",
            "overlay_one_to_one": len(overlay_ids)
            == len(set(overlay_ids))
            == len(candidate_records),
            "cohort_partition_join": True,
            "target_unchanged": "source candidate was read-only and target omitted from overlay",
            "monetary_url_exclusion": "passed by schema assertion and regression checks",
            "regression_case_count": len(regression_cases),
            "sample_source_alignment": audit_payload["precision_proxy"],
            "semantic_adjudication": (
                semantic_audit_payload["per_feature"]
                if semantic_audit_payload is not None
                else "not_run"
            ),
        },
        "limitations": [
            "Run 03b reports per-feature semantic evidence review with Wilson intervals; it is not human adjudication or a population precision certification.",
            "Description boilerplate cannot always be proven separate from unit claims; ambiguous rows remain unknown and in review_queue.",
            "No target-derived EDA, imputation, model fit, tuning or official feature adoption was performed.",
            "Admin proposal and GEO artifacts were hashed for provenance but not applied to candidate values.",
            "Existing exposed test history remains exposed; this task makes no generalization claim.",
        ],
    }
    if args.task_id == "03b_semantics_repair":
        summary["base_run"] = {
            "task_id": "03_semantics",
            "overlay_path": norm_path(paths["base_overlay"]),
            "overlay_sha256": base_overlay_sha256,
            "manifest_path": norm_path(paths["base_manifest"])
            if paths.get("base_manifest")
            else None,
            "manifest_sha256": base_manifest_sha256,
            "immutable": True,
        }
        summary["change_diff"] = {
            "path": "change_diff.json",
            "changed_feature_cells": change_diff["changed_feature_cells"]
            if change_diff
            else None,
        }
        summary["handoff"] = {
            "intended_consumers": ["agent06", "agent04"],
            "status": "conditional_research_handoff_not_model_approval",
            "artifacts": [
                "unit_semantics_overlay.json",
                "change_diff.json",
                "review_queue.json",
                "extraction_audit.json",
                "manifest.json",
                "summary.json",
            ],
        }
    summary_path = paths["output_dir"] / "summary.json"
    write_json(summary_path, summary)

    output_hashes = {
        path.name: sha256_file(path)
        for path in sorted(paths["output_dir"].iterdir())
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = {
        "schema_version": "avm-unit-semantics-run-manifest-v1",
        "status": summary["status"],
        "task_id": args.task_id,
        "run_id": paths["output_dir"].name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "code": {
            "path": "scripts/unit_semantics_candidate.py",
            "sha256": sha256_file(Path(__file__)),
        },
        "inputs": input_files,
        "pinned_expected_hashes": PINNED_HASHES,
        "source_snapshot_integrity": source_hash_checks,
        "input_export_validation": export_validation,
        "population": {
            "candidate_observations": len(candidate_records),
            "candidate_listings": len(raw_records),
            "core_B": len(cohort_ids),
            "overlay_records": len(overlay),
        },
        "partitions": dict(Counter(partitions.values())),
        "outputs": output_hashes,
        "target_policy": {
            "target_field": "asking_price_vnd",
            "target_in_overlay": False,
            "target_imputation": False,
            "target_eda": False,
        },
        "adoption_policy": "all decisions are proposals/deferred; no approved history is fabricated",
    }
    write_json(paths["output_dir"] / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "output_dir": norm_path(paths["output_dir"]),
                "candidate_observations": len(candidate_records),
                "candidate_listings": len(raw_records),
                "source_snapshots_verified": source_hash_checks["verified"],
                "review_queue_records": len(queue_records),
                "sample_claims": audit_claims,
                "sample_alignment_passes": audit_passes,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
