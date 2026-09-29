"""Conservative numeric and milestone claims from one saved project page.

This module does not fetch data. A candidate is evidence, not necessarily a
project-level fact: phase, tower, planned and actual claims remain separate.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Any

FIELDS = (
    "address",
    "construction_start_year",
    "completion_year",
    "handover_year",
    "num_towers",
    "num_floors",
    "total_units",
    "land_area",
)

_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_COMPONENT_BLOCK = re.compile(r"\bkhoi\s+(?:[a-z0-9]\b|nha\b|can ho\b)")
_NUMBERED_ZONE = re.compile(r"\bkhu\s+\d+\b")
_EXTERNAL_WORK = re.compile(r"\b(?:tuyen duong|duong vanh dai|duong nay|cau |cao toc)")
_NUMBER = r"\d+(?:[.,]\d{1,3})*"
_TOWERS = re.compile(rf"\b(?P<n>{_NUMBER})\s*(?:toa|block|thap)\b")
_UNITS = re.compile(rf"\b(?P<n>{_NUMBER})\s*(?:can ho|can)\b")
_FLOORS = re.compile(r"\b(?P<n>\d{1,3})\s*(?:tang|lau)\b")
_FLOOR_RANGE = re.compile(
    r"\b(?P<lo>\d{1,3})\s*(?:-|den|toi)\s*(?P<hi>\d{1,3})\s*(?:tang|lau)\b"
)
_AREA = re.compile(rf"\b(?P<n>{_NUMBER})\s*(?P<unit>m2|ha)\b")
_YEAR_TRIGGERS = {
    "construction_start_year": re.compile(r"\b(?:khoi cong|bat dau xay dung)\b"),
    "completion_year": re.compile(r"\b(?:hoan thanh|hoan thien|dua vao su dung)\b"),
    "handover_year": re.compile(r"\bban giao\b"),
}
_PARTIAL_COMPLETION = (
    "phan ham",
    "phan tho",
    "ham mong",
    "cot",
    "dam san",
    "san tang",
    "hang muc",
    "he thong",
    "tien ich",
    "cac can ho",
    "shophouse",
    "cat noc",
    "giai doan",
    "phan khu",
    "zone ",
    "toa ",
    "thap ",
    "block ",
)
_PHASE = ("giai doan", "phan khu", "zone ", "toa ", "thap ", "block ")
_PLANNED = ("du kien", "ke hoach", "se ", "ky vong", "du tinh")


def fold(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return (
        "".join(c for c in normalized if not unicodedata.combining(c))
        .lower()
        .replace("đ", "d")
        .replace("²", "2")
    )


def _fold_with_offsets(value: str) -> tuple[str, list[int]]:
    """Fold Vietnamese text and retain offsets into the exact source string."""

    folded: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(value):
        for part in unicodedata.normalize("NFKD", char):
            if unicodedata.combining(part):
                continue
            lowered = part.lower().replace("\u0111", "d").replace("\u00b2", "2")
            folded.append(lowered)
            offsets.append(index)
    return "".join(folded), offsets


def local_number(raw: str, *, integer: bool = False) -> int | float | None:
    """Parse Vietnamese thousands and decimal separators without guessing."""

    text = raw.strip().replace(" ", "")
    if not re.fullmatch(_NUMBER, text):
        return None
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        text = text.replace(thousands, "").replace(decimal, ".")
    elif "," in text or "." in text:
        separator = "," if "," in text else "."
        parts = text.split(separator)
        if len(parts) > 2 or len(parts[-1]) == 3:
            text = "".join(parts)
        else:
            text = text.replace(separator, ".")
    value = float(text)
    if integer:
        return int(value) if value.is_integer() else None
    return int(value) if value.is_integer() else value


def _claim(
    value: int | float | str,
    *,
    raw: str,
    source: str,
    rule_id: str,
    scope: str = "project_unknown",
    temporal_status: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "value": value,
        "raw": raw,
        "source": source,
        "rule_id": rule_id,
        "scope": scope,
    }
    if temporal_status is not None:
        item["temporal_status"] = temporal_status
    return item


def _numeric_claims(
    field: str, text: str, source: str, *, structured: bool
) -> list[dict[str, Any]]:
    normalized, offsets = _fold_with_offsets(text)
    claims: list[dict[str, Any]] = []

    def snippet(match: re.Match[str]) -> str:
        start = max(0, match.start() - 55)
        end = min(len(offsets), match.end() + 55)
        return text[offsets[start] : offsets[end - 1] + 1]

    if field == "num_towers":
        for match in _TOWERS.finditer(normalized):
            value = local_number(match["n"], integer=True)
            if value is not None and 1 <= value <= 300:
                before = normalized[max(0, match.start() - 18) : match.start()]
                approximate = bool(
                    re.search(r"\b(?:khoang|gan|hon|tren|duoi|xap xi)\s*$", before)
                )
                claims.append(
                    _claim(
                        value,
                        raw=snippet(match),
                        source=source,
                        rule_id="tower_count_v1",
                        scope="approximate" if approximate else "project_unknown",
                    )
                )
    elif field == "total_units":
        for match in _UNITS.finditer(normalized):
            value = local_number(match["n"], integer=True)
            if value is not None and 1 <= value <= 1_000_000:
                before = normalized[max(0, match.start() - 18) : match.start()]
                approximate = bool(
                    re.search(r"\b(?:khoang|gan|hon|tren|duoi|xap xi)\s*$", before)
                )
                after = normalized[match.end() : match.end() + 35]
                low_rise = match.group().endswith("can") and bool(
                    re.match(r"\s*(?:nha\b|biet thu\b|lien ke\b|shophouse\b)", after)
                )
                claims.append(
                    _claim(
                        value,
                        raw=snippet(match),
                        source=source,
                        rule_id="unit_count_v1",
                        scope=(
                            "non_apartment_units"
                            if low_rise
                            else "approximate"
                            if approximate
                            else "project_unknown"
                        ),
                    )
                )
    elif field == "num_floors":
        ranges = list(_FLOOR_RANGE.finditer(normalized))
        for match in _FLOORS.finditer(normalized):
            n = int(match["n"])
            after = normalized[match.end() : match.end() + 30]
            if re.match(r"\s*(?:ham|tum)\b", after):
                continue
            if any(
                range_match.start() <= match.start() < range_match.end()
                for range_match in ranges
            ):
                continue
            if 1 <= n <= 150:
                component = bool(
                    re.match(
                        r"\s*(?:can ho|thuong mai|dich vu|van phong|ky thuat)\b",
                        after,
                    )
                )
                claims.append(
                    _claim(
                        n,
                        raw=snippet(match),
                        source=source,
                        rule_id="above_ground_floors_v1",
                        scope="component_floor" if component else "project_unknown",
                    )
                )
        for match in ranges:
            claims.append(
                _claim(
                    f"{match['lo']}-{match['hi']}",
                    raw=snippet(match),
                    source=source,
                    rule_id="floor_range_v1",
                    scope="tower_range",
                )
            )
    elif field == "land_area":
        for match in _AREA.finditer(normalized):
            before = normalized[max(0, match.start() - 45) : match.start()]
            after = normalized[match.end() : match.end() + 25]
            context = before + " " + after
            land_context = any(
                phrase in context
                for phrase in (
                    "dien tich dat",
                    "dien tich khu dat",
                    "quy mo dat",
                    "quy mo du an",
                    "tong dien tich",
                    "dat quy hoach",
                )
            )
            if source == "scale.raw" and match.start() < 10 and "gom" in after:
                land_context = True
            if not structured and not land_context:
                continue
            if any(
                phrase in before[-22:]
                for phrase in (
                    "dien tich san",
                    "dien tich can",
                    "dien tich tim tuong",
                    "mat san",
                    "dien tich xay dung",
                )
            ):
                continue
            if re.match(
                r"\s*(?:tong\s+)?dien tich\s+(?:san|xay dung)\b", after
            ):
                continue
            value = local_number(match["n"])
            if value is None:
                continue
            square_metres = float(value) * (10_000 if match["unit"] == "ha" else 1)
            if square_metres <= 0:
                continue
            claims.append(
                _claim(
                    int(square_metres) if square_metres.is_integer() else square_metres,
                    raw=snippet(match),
                    source=source,
                    rule_id="land_area_m2_v1",
                )
            )
    return claims


def _year_claims(
    field: str, description: str, *, status_context: bool = False
) -> list[dict[str, Any]]:
    normalized, offsets = _fold_with_offsets(description)
    claims: list[dict[str, Any]] = []
    trigger = _YEAR_TRIGGERS[field]
    for match in trigger.finditer(normalized):
        tail = normalized[match.end() : match.end() + 75]
        year = _YEAR.search(tail)
        if not year:
            continue
        between = tail[: year.start()]
        # A new sentence or heading before the year means it may be unrelated.
        if re.search(r"[!?]|\.(?!\d)", between):
            continue
        before = normalized[max(0, match.start() - 80) : match.start()]
        clause_before = re.split(r"[.!?]", before)[-1]
        nearby = clause_before + normalized[match.start() : match.end() + year.end()]
        if status_context:
            after_year = match.end() + year.end()
            nearby += normalized[after_year : after_year + 55]
        planned = any(term in nearby for term in _PLANNED) or "de kip" in nearby
        actual = "da " in clause_before[-35:] or any(
            term in nearby for term in ("vao nam", "ngay", "tu nam", "trong nam")
        )
        if field == "construction_start_year" and "khoi cong vao" in nearby:
            actual = True
        temporal_status = "planned" if planned else "actual" if actual else "unknown"
        scope = (
            "component_or_phase"
            if any(
                term in nearby
                for term in (
                    _PARTIAL_COMPLETION if field == "completion_year" else _PHASE
                )
            )
            or _COMPONENT_BLOCK.search(nearby)
            or _NUMBERED_ZONE.search(nearby)
            else "project_unknown"
        )
        if status_context and any(
            term in nearby for term in ("so hong", "giay chung nhan")
        ):
            scope = "legal_document"
        if status_context and field == "handover_year":
            other_event = (
                "hoan thanh",
                "dua vao van hanh",
                "mo ban",
                "dang ban",
            )
            if any(term in between for term in other_event):
                scope = "other_status_event"
            after_year_text = normalized[after_year : after_year + 55]
            if after_year_text.lstrip().startswith(":") and any(
                term in after_year_text for term in ("mo ban", "dang ban")
            ):
                scope = "sales_update"
        event_after = normalized[match.end() : match.end() + 35]
        if (
            field == "construction_start_year" and _EXTERNAL_WORK.search(event_after)
        ) or (
            field == "completion_year" and _EXTERNAL_WORK.search(clause_before[-55:])
        ):
            scope = "external_infrastructure"
        if field == "completion_year" and "dang " in clause_before[-12:]:
            temporal_status = "unknown"
        raw_start = max(0, match.start() - 55)
        raw_end = min(len(offsets), match.end() + year.end() + 55)
        claims.append(
            _claim(
                int(year.group()),
                raw=description[offsets[raw_start] : offsets[raw_end - 1] + 1],
                source="selector:.js__prj-detail-content",
                rule_id=f"{field}_phrase_v1",
                scope=scope,
                temporal_status=temporal_status,
            )
        )
    return claims


def extract_project_fields(
    *,
    location: str | None,
    scale: dict[str, str] | None,
    description: str | None,
    status: str | None = None,
) -> tuple[
    dict[str, int | float | str | None],
    dict[str, list[dict[str, Any]]],
    dict[str, str],
    dict[str, list[str]],
]:
    """Return safe values, all claims, extraction states and review reasons."""

    scale = scale or {}
    claims: dict[str, list[dict[str, Any]]] = defaultdict(list)
    values: dict[str, int | float | str | None] = dict.fromkeys(FIELDS)
    states: dict[str, str] = {}
    reasons: dict[str, list[str]] = {}

    if location:
        values["address"] = location
        claims["address"].append(
            _claim(
                location,
                raw=location,
                source="alias:location",
                rule_id="location_alias_v1",
            )
        )

    structured = {
        "num_towers": "number_of_towers",
        "num_floors": "number_of_floors",
        "total_units": "number_of_units",
        "land_area": "land_area_raw",
    }
    for field, key in structured.items():
        raw = scale.get(key)
        if raw:
            claims[field].extend(
                _numeric_claims(field, raw, f"scale.{key}", structured=True)
            )
            if field == "land_area" and re.search(
                rf"{_NUMBER}\s*[-–]\s*{_NUMBER}\s*(?:m2|ha)", fold(raw)
            ):
                claims[field].append(
                    _claim(
                        "area_range",
                        raw=raw,
                        source=f"scale.{key}",
                        rule_id="land_area_range_review_v1",
                    )
                )
        scale_raw = scale.get("raw")
        if scale_raw:
            claims[field].extend(
                _numeric_claims(field, scale_raw, "scale.raw", structured=False)
            )
        # Description supplies candidates, but is not promoted automatically.
        if description and field != "num_floors":
            claims[field].extend(
                _numeric_claims(field, description, "description", structured=False)
            )

    if description:
        for field in _YEAR_TRIGGERS:
            claims[field].extend(_year_claims(field, description))
    if status and "ban giao" in fold(status):
        for claim in _year_claims("handover_year", status, status_context=True):
            claim["source"] = "status"
            if "da ban giao" in fold(status):
                claim["temporal_status"] = "actual"
            claims["handover_year"].append(claim)

    for field in FIELDS:
        if field == "address":
            states[field] = "parsed" if location else "no_candidate_in_parsed_sections"
            continue
        field_claims = claims[field]
        if not field_claims:
            states[field] = "no_candidate_in_parsed_sections"
            continue
        preferred = [c for c in field_claims if str(c["source"]).startswith("scale.")]
        if field == "num_towers":
            preferred = [c for c in preferred if c["scope"] == "project_unknown"]
        elif field == "num_floors":
            preferred = [
                c
                for c in preferred
                if c["scope"] in {"project_unknown", "tower_range"}
            ]
        elif field == "total_units":
            preferred = [c for c in preferred if c["scope"] == "project_unknown"]
        if field in _YEAR_TRIGGERS:
            preferred = [
                c
                for c in field_claims
                if c["temporal_status"] == "actual" and c["scope"] == "project_unknown"
            ]
            if preferred and any(
                c["scope"] == "external_infrastructure" for c in field_claims
            ):
                states[field] = "present_ambiguous"
                reasons[field] = ["external_infrastructure_claim_near_project_claim"]
                continue
        if not preferred:
            states[field] = "present_text_candidate"
            continue
        distinct = {c["value"] for c in preferred}
        repeated_raw_counts = (
            field in {"num_towers", "total_units"}
            and sum(c["source"] == "scale.raw" for c in preferred) > 1
        )
        # A structured value that disagrees with raw scale is a source conflict.
        structured_values = {
            c["value"]
            for c in preferred
            if str(c["source"]).startswith("scale.number_")
            or c["source"] == "scale.land_area_raw"
        }
        raw_values = {c["value"] for c in preferred if c["source"] == "scale.raw"}
        if field == "num_floors" and any(isinstance(value, str) for value in distinct):
            distinct = set()
        if (
            repeated_raw_counts
            or len(distinct) != 1
            or (structured_values and raw_values and structured_values != raw_values)
        ):
            states[field] = "present_ambiguous"
            reasons[field] = ["conflicting_or_range_claims"]
            continue
        value = next(iter(distinct))
        values[field] = value
        states[field] = "parsed"
    return values, dict(claims), states, reasons
