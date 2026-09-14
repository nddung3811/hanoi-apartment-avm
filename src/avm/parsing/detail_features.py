"""Conservative extraction of non-target detail attributes from Mogi parses."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from avm.parsing.models import ParsedListing

DETAIL_FEATURE_PARSER_VERSION = "mogi-detail-features-v0.1"
HIGH_CONFIDENCE_THRESHOLD = 0.90
DETAIL_FEATURE_COLUMNS = (
    ("detail_feature_parser_version", "VARCHAR"),
    ("source", "VARCHAR"),
    ("source_listing_id", "VARCHAR"),
    ("listing_url", "VARCHAR"),
    ("crawl_timestamp", "VARCHAR"),
    ("floor_number", "INTEGER"),
    ("floor_band", "VARCHAR"),
    ("floor_source", "VARCHAR"),
    ("floor_confidence", "DOUBLE"),
    ("tower_raw", "VARCHAR"),
    ("tower_canonical_candidate", "VARCHAR"),
    ("tower_source", "VARCHAR"),
    ("tower_confidence", "DOUBLE"),
    ("legal_status_raw", "VARCHAR"),
    ("legal_status", "VARCHAR"),
    ("legal_source", "VARCHAR"),
    ("legal_confidence", "DOUBLE"),
    ("furniture_raw", "VARCHAR"),
    ("furniture", "VARCHAR"),
    ("furniture_source", "VARCHAR"),
    ("furniture_confidence", "DOUBLE"),
    ("condition_raw", "VARCHAR"),
    ("condition", "VARCHAR"),
    ("condition_source", "VARCHAR"),
    ("condition_confidence", "DOUBLE"),
    ("door_direction", "VARCHAR"),
    ("door_direction_source", "VARCHAR"),
    ("door_direction_confidence", "DOUBLE"),
    ("balcony_direction", "VARCHAR"),
    ("balcony_direction_source", "VARCHAR"),
    ("balcony_direction_confidence", "DOUBLE"),
    ("view_raw", "VARCHAR"),
    ("view_category", "VARCHAR"),
    ("view_source", "VARCHAR"),
    ("view_confidence", "DOUBLE"),
    ("corner_unit", "BOOLEAN"),
    ("corner_source", "VARCHAR"),
    ("corner_confidence", "DOUBLE"),
    ("multiple_exposure", "BOOLEAN"),
    ("multiple_exposure_source", "VARCHAR"),
    ("multiple_exposure_confidence", "DOUBLE"),
    ("feature_ambiguous_flags", "VARCHAR"),
    ("feature_evidence_json", "VARCHAR"),
)

_DIRECTION_PATTERNS = (
    ("Đông Bắc", "NE"),
    ("Đông Nam", "SE"),
    ("Tây Bắc", "NW"),
    ("Tây Nam", "SW"),
    ("Bắc", "N"),
    ("Đông", "E"),
    ("Nam", "S"),
    ("Tây", "W"),
)
_DIRECTION_RE = "|".join(re.escape(value) for value, _ in _DIRECTION_PATTERNS)
_DIRECTION_MAP = dict(_DIRECTION_PATTERNS)


@dataclass(frozen=True, slots=True)
class DetailFeatureInput:
    """Minimal replayed detail view needed by the feature extractor."""

    source: str
    source_listing_id: str
    url: str
    crawl_timestamp: datetime
    title_raw: str | None
    description_raw: str | None
    raw_attributes: tuple[tuple[str, str], ...]


def extract_mogi_detail_features(
    parsed: ParsedListing | DetailFeatureInput,
) -> dict[str, Any]:
    """Extract explicit detail attributes without reading target-bearing fields."""

    title = _clean(parsed.title_raw)
    description = _clean(parsed.description_raw)
    attributes = tuple(
        (str(key), _clean(value)) for key, value in parsed.raw_attributes
    )
    sources = _sources(attributes, title, description)
    ambiguous: list[str] = []
    evidence: dict[str, dict[str, str]] = {}

    floor_number, floor_band, floor_ev, floor_ambiguous = _extract_floor(sources)
    if floor_ev:
        evidence["floor"] = floor_ev
    if floor_ambiguous:
        ambiguous.append("floor")

    tower, tower_ev, tower_ambiguous = _extract_tower(sources)
    if tower_ev:
        evidence["tower"] = tower_ev
    if tower_ambiguous:
        ambiguous.append("tower")

    legal, legal_raw, legal_ev, legal_ambiguous = _extract_legal(sources)
    if legal_ev:
        evidence["legal"] = legal_ev
    if legal_ambiguous:
        ambiguous.append("legal")

    furniture, furniture_raw, furniture_ev, furniture_ambiguous = _extract_category(
        sources,
        "furniture",
        (
            (
                "FULL",
                (
                    "full nội thất",
                    "đầy đủ nội thất",
                    "nội thất đầy đủ",
                    "full đồ",
                    "đủ đồ",
                    "để lại hết nội thất",
                    "để lại toàn bộ nội thất",
                ),
            ),
            ("BASIC", ("nội thất cơ bản",)),
            ("UNFURNISHED", ("nhà thô", "chưa nội thất", "không nội thất")),
        ),
    )
    if furniture_ev:
        evidence["furniture"] = furniture_ev
    if furniture_ambiguous:
        ambiguous.append("furniture")

    condition, condition_raw, condition_ev, condition_ambiguous = _extract_category(
        sources,
        "condition",
        (
            ("NEEDS_RENOVATION", ("cần sửa", "cần cải tạo", "xuống cấp")),
            ("RENOVATED", ("đã sửa sang", "sửa đẹp", "đã cải tạo")),
            ("NEW", ("mới bàn giao", "mới xây", "chưa ở", "nhà mới")),
            ("GOOD", ("nhà đẹp", "ở ngay", "giữ gìn")),
        ),
    )
    if condition_ev:
        evidence["condition"] = condition_ev
    if condition_ambiguous:
        ambiguous.append("condition")

    door_direction, door_ev, door_ambiguous = _extract_direction(sources, "door")
    if door_ev:
        evidence["door_direction"] = door_ev
    if door_ambiguous:
        ambiguous.append("door_direction")

    balcony_direction, balcony_ev, balcony_ambiguous = _extract_direction(
        sources, "balcony"
    )
    if balcony_ev:
        evidence["balcony_direction"] = balcony_ev
    if balcony_ambiguous:
        ambiguous.append("balcony_direction")

    view_category, view_raw, view_ev, view_ambiguous = _extract_view(sources)
    if view_ev:
        evidence["view"] = view_ev
    if view_ambiguous:
        ambiguous.append("view")

    corner_unit, corner_ev = _extract_boolean(sources, "corner")
    if corner_ev:
        evidence["corner_unit"] = corner_ev
        if corner_ev["reason"] == "negated_or_ambiguous":
            ambiguous.append("corner_unit")

    multiple_exposure, exposure_ev = _extract_boolean(sources, "exposure")
    if exposure_ev:
        evidence["multiple_exposure"] = exposure_ev
        if exposure_ev["reason"] == "negated_or_ambiguous":
            ambiguous.append("multiple_exposure")

    result = {
        "detail_feature_parser_version": DETAIL_FEATURE_PARSER_VERSION,
        "source": parsed.source,
        "source_listing_id": parsed.source_listing_id,
        "listing_url": parsed.url,
        "crawl_timestamp": parsed.crawl_timestamp.isoformat(),
        "floor_number": floor_number,
        "floor_band": floor_band,
        "floor_source": floor_ev["source"] if floor_ev else None,
        "floor_confidence": _confidence(floor_ev),
        "tower_raw": tower,
        "tower_canonical_candidate": tower.upper() if tower else None,
        "tower_source": tower_ev["source"] if tower_ev else None,
        "tower_confidence": _confidence(tower_ev),
        "legal_status_raw": legal_raw,
        "legal_status": legal,
        "legal_source": legal_ev["source"] if legal_ev else None,
        "legal_confidence": _confidence(legal_ev),
        "furniture_raw": furniture_raw,
        "furniture": furniture,
        "furniture_source": furniture_ev["source"] if furniture_ev else None,
        "furniture_confidence": _confidence(furniture_ev),
        "condition_raw": condition_raw,
        "condition": condition,
        "condition_source": condition_ev["source"] if condition_ev else None,
        "condition_confidence": _confidence(condition_ev),
        "door_direction": door_direction,
        "door_direction_source": door_ev["source"] if door_ev else None,
        "door_direction_confidence": _confidence(door_ev),
        "balcony_direction": balcony_direction,
        "balcony_direction_source": (balcony_ev["source"] if balcony_ev else None),
        "balcony_direction_confidence": _confidence(balcony_ev),
        "view_raw": view_raw,
        "view_category": view_category,
        "view_source": view_ev["source"] if view_ev else None,
        "view_confidence": _confidence(view_ev),
        "corner_unit": corner_unit,
        "corner_source": corner_ev["source"] if corner_ev else None,
        "corner_confidence": _confidence(corner_ev),
        "multiple_exposure": multiple_exposure,
        "multiple_exposure_source": exposure_ev["source"] if exposure_ev else None,
        "multiple_exposure_confidence": _confidence(exposure_ev),
        "feature_ambiguous_flags": tuple(sorted(ambiguous)),
        "feature_evidence_json": json.dumps(
            evidence, ensure_ascii=False, sort_keys=True
        ),
    }
    return result


def audit_detail_features(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build coverage, provenance, ambiguity, and recommendation metrics."""

    feature_specs = {
        "floor_number": lambda row: row["floor_number"] is not None,
        "floor_band": lambda row: row["floor_band"] != "UNKNOWN",
        "tower": lambda row: row["tower_canonical_candidate"] is not None,
        "legal_status": lambda row: row["legal_status"] != "UNKNOWN",
        "furniture": lambda row: row["furniture"] != "UNKNOWN",
        "condition": lambda row: row["condition"] != "UNKNOWN",
        "door_direction": lambda row: row["door_direction"] != "UNKNOWN",
        "balcony_direction": lambda row: row["balcony_direction"] != "UNKNOWN",
        "view": lambda row: row["view_category"] != "UNKNOWN",
        "corner_unit": lambda row: row["corner_unit"] is True,
        "multiple_exposure": lambda row: row["multiple_exposure"] is True,
    }
    total = len(records)
    coverage: dict[str, Any] = {}
    for name, present in feature_specs.items():
        values = [row for row in records if present(row)]
        sources = Counter(
            _source_bucket(row.get(_source_field(name)))
            for row in values
            if row.get(_source_field(name))
        )
        ambiguous_count = sum(name in row["feature_ambiguous_flags"] for row in records)
        high_confidence = sum(
            float(row.get(_confidence_field(name)) or 0) >= HIGH_CONFIDENCE_THRESHOLD
            for row in values
        )
        conflict_rate = ambiguous_count / total if total else 0.0
        rate = len(values) / total if total else 0.0
        high_rate = high_confidence / total if total else 0.0
        recommendation, reason = _recommendation(rate, high_rate, conflict_rate)
        coverage[name] = {
            "detail_rows": total,
            "extracted_rows": len(values),
            "coverage_rate": rate,
            "high_confidence_rows": high_confidence,
            "high_confidence_rate": high_rate,
            "structured_source_rows": sources["STRUCTURED"],
            "title_source_rows": sources["TITLE"],
            "description_source_rows": sources["DESCRIPTION"],
            "ambiguous_or_conflict_rows": ambiguous_count,
            "conflict_rate": conflict_rate,
            "recommendation": recommendation,
            "recommendation_reason": reason,
        }
    return {
        "parser_version": DETAIL_FEATURE_PARSER_VERSION,
        "detail_rows": total,
        "coverage": coverage,
        "limitations": [
            "Coverage denominator is replayable detail parses, not all card rows.",
            "Missing text is retained as UNKNOWN; absence is not FALSE.",
            "No price, area, room, seller, or target-derived evidence is used.",
        ],
    }


def select_manual_review_sample(
    records: list[dict[str, Any]], *, size: int = 40
) -> list[dict[str, Any]]:
    """Select a deterministic review sample with ambiguous and normal cases."""

    if size < 1:
        return []
    ordered = sorted(
        records,
        key=lambda row: (
            not bool(row["feature_ambiguous_flags"]),
            -_extracted_count(row),
            row["source_listing_id"],
        ),
    )
    if len(ordered) <= size:
        return ordered
    selected = ordered[: min(size // 2, len(ordered))]
    remaining = ordered[min(size // 2, len(ordered)) :]
    stride = max(1, len(remaining) // max(1, size - len(selected)))
    selected.extend(remaining[index] for index in range(0, len(remaining), stride))
    return selected[:size]


def write_feature_parquet(records: list[dict[str, Any]], path: Path) -> None:
    """Persist detail feature records separately from canonical observations."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE detail_features ("
            + ", ".join(f"{name} {kind}" for name, kind in DETAIL_FEATURE_COLUMNS)
            + ")"
        )
        if records:
            connection.executemany(
                "INSERT INTO detail_features VALUES ("
                + ", ".join("?" for _ in DETAIL_FEATURE_COLUMNS)
                + ")",
                [
                    tuple(
                        _feature_value(record, name)
                        for name, _ in DETAIL_FEATURE_COLUMNS
                    )
                    for record in records
                ],
            )
        connection.execute(
            "COPY detail_features TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
            [str(path.resolve())],
        )


def write_v03_parquet(
    canonical_v02_path: Path,
    feature_path: Path,
    output_path: Path,
) -> None:
    """Join detail features to v0.2 without changing v0.2 or raw inputs."""

    feature_names = [
        name
        for name, _ in DETAIL_FEATURE_COLUMNS
        if name not in {"source", "source_listing_id", "listing_url", "crawl_timestamp"}
    ]
    selected = []
    for name in feature_names:
        if name in {
            "floor_band",
            "legal_status",
            "furniture",
            "condition",
            "door_direction",
            "balcony_direction",
            "view_category",
        }:
            selected.append(f"COALESCE(f.{name}, 'UNKNOWN') AS {name}")
        else:
            selected.append(f"f.{name}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE canonical_v03 AS SELECT v.*, "
            + ", ".join(selected)
            + " FROM read_parquet(?) v LEFT JOIN read_parquet(?) f "
            "ON v.source = f.source "
            "AND v.source_listing_id = f.source_listing_id",
            [str(canonical_v02_path), str(feature_path)],
        )
        connection.execute(
            "ALTER TABLE canonical_v03 ADD COLUMN detail_feature_available BOOLEAN"
        )
        connection.execute(
            "UPDATE canonical_v03 SET detail_feature_available = "
            "detail_feature_parser_version IS NOT NULL"
        )
        connection.execute(
            "COPY canonical_v03 TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
            [str(output_path.resolve())],
        )


def build_v03_rows(
    canonical_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join non-target detail features to v0.2 by source and listing ID."""

    by_key = {
        (str(row["source"]), str(row["source_listing_id"])): row for row in feature_rows
    }
    categorical_unknown = {
        "floor_band": "UNKNOWN",
        "legal_status": "UNKNOWN",
        "furniture": "UNKNOWN",
        "condition": "UNKNOWN",
        "door_direction": "UNKNOWN",
        "balcony_direction": "UNKNOWN",
        "view_category": "UNKNOWN",
    }
    output: list[dict[str, Any]] = []
    feature_columns = (
        tuple(
            key
            for key in feature_rows[0]
            if key
            not in {"source", "source_listing_id", "listing_url", "crawl_timestamp"}
        )
        if feature_rows
        else ()
    )
    for source_row in canonical_rows:
        row = dict(source_row)
        features = by_key.get((str(row["source"]), str(row["source_listing_id"])), {})
        for key in feature_columns:
            row[key] = features.get(key)
        for key, value in categorical_unknown.items():
            if row.get(key) is None:
                row[key] = value
        row["detail_feature_available"] = bool(features)
        output.append(row)
    return output


def _extract_floor(
    sources: list[tuple[str, str]],
) -> tuple[int | None, str, dict[str, str] | None, bool]:
    number_pattern = re.compile(
        r"(?:\btầng|\blầu)\s*(?:số\s*)?(\d{1,3})(?!\s*tầng)", re.I
    )
    band_patterns = (
        ("LOW", r"tầng\s+thấp"),
        ("MID", r"tầng\s+trung"),
        ("HIGH", r"tầng\s+cao"),
    )
    for source, text in sources:
        numbers = [int(value) for value in number_pattern.findall(text)]
        bands = [
            band for band, pattern in band_patterns if re.search(pattern, text, re.I)
        ]
        if numbers or bands:
            ambiguous = len(set(numbers)) > 1
            raw = "; ".join(str(value) for value in sorted(set(numbers))) or bands[0]
            return (
                None if ambiguous else numbers[0] if numbers else None,
                bands[0] if len(set(bands)) == 1 else "UNKNOWN",
                _evidence(
                    raw,
                    source,
                    0.98
                    if source == "STRUCTURED_ATTRIBUTE"
                    else 0.90
                    if source == "TITLE_EXPLICIT"
                    else 0.80,
                    "multiple_floor_values" if ambiguous else "explicit_floor",
                ),
                ambiguous,
            )
    return None, "UNKNOWN", None, False


def _extract_tower(
    sources: list[tuple[str, str]],
) -> tuple[str | None, dict[str, str] | None, bool]:
    pattern = re.compile(
        r"\b(?:tòa|toà|block|tháp|building)\s*(?:số\s*)?([A-ZĐ]?\d{1,3}(?:[.-]\d{1,3})?|[A-ZĐ]{1,3}\d{0,3}[A-ZĐ]?)\b",
        re.I,
    )
    for source, text in sources:
        values = [value.strip(" .,-") for value in pattern.findall(text)]
        unique = list(dict.fromkeys(value.upper() for value in values))
        if unique:
            ambiguous = len(unique) > 1
            return (
                None if ambiguous else unique[0],
                _evidence(
                    ", ".join(unique),
                    source,
                    0.98
                    if source == "STRUCTURED_ATTRIBUTE"
                    else 0.90
                    if source == "TITLE_EXPLICIT"
                    else 0.80,
                    "multiple_tower_values" if ambiguous else "explicit_tower",
                ),
                ambiguous,
            )
    return None, None, False


def _extract_legal(
    sources: list[tuple[str, str]],
) -> tuple[str, str | None, dict[str, str] | None, bool]:
    patterns = (
        ("DANG_CHO_SO", ("đang chờ cấp sổ", "chờ cấp sổ", "đang chờ sổ")),
        ("SO_HONG", ("sổ hồng",)),
        ("SO_DO", ("sổ đỏ",)),
        ("HOP_DONG_MUA_BAN", ("hđmb", "hợp đồng mua bán")),
    )
    for source, text in sources:
        matches = [
            (status, phrase)
            for status, phrases in patterns
            for phrase in phrases
            if _contains(text, phrase)
        ]
        statuses = list(dict.fromkeys(status for status, _ in matches))
        if matches:
            ambiguous = len(statuses) > 1
            raw = "; ".join(dict.fromkeys(phrase for _, phrase in matches))
            return (
                "UNKNOWN" if ambiguous else statuses[0],
                raw,
                _evidence(
                    raw,
                    source,
                    0.98
                    if source == "STRUCTURED_ATTRIBUTE"
                    else 0.90
                    if source == "TITLE_EXPLICIT"
                    else 0.80,
                    "multiple_legal_values" if ambiguous else "explicit_legal_status",
                ),
                ambiguous,
            )
    return "UNKNOWN", None, None, False


def _extract_category(
    sources: list[tuple[str, str]],
    name: str,
    categories: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[str, str | None, dict[str, str] | None, bool]:
    del name
    for source, text in sources:
        matches = [
            (category, phrase)
            for category, phrases in categories
            for phrase in phrases
            if _contains(text, phrase)
        ]
        values = list(dict.fromkeys(category for category, _ in matches))
        if matches:
            ambiguous = len(values) > 1
            raw = "; ".join(dict.fromkeys(phrase for _, phrase in matches))
            return (
                "UNKNOWN" if ambiguous else values[0],
                raw,
                _evidence(
                    raw,
                    source,
                    0.98
                    if source == "STRUCTURED_ATTRIBUTE"
                    else 0.90
                    if source == "TITLE_EXPLICIT"
                    else 0.80,
                    "multiple_category_values" if ambiguous else "explicit_category",
                ),
                ambiguous,
            )
    return "UNKNOWN", None, None, False


def _extract_direction(
    sources: list[tuple[str, str]], kind: str
) -> tuple[str, dict[str, str] | None, bool]:
    if kind == "door":
        key_pattern = re.compile(r"(?:cửa|door).*hướng|hướng.*cửa", re.I)
        text_pattern = re.compile(
            rf"(?:cửa(?:\s+vào|\s+chính)?|cửa chính)\s*"
            rf"(?:nhà\s*)?(?:hướng|quay)\s*[:\-]?\s*({_DIRECTION_RE})",
            re.I,
        )
    else:
        key_pattern = re.compile(
            r"(?:ban\s*công|bc|balcony).*hướng|hướng.*ban\s*công", re.I
        )
        text_pattern = re.compile(
            rf"(?:ban\s*công|bancong|bc)\s*(?:hướng\s*[:\-]?\s*)({_DIRECTION_RE})",
            re.I,
        )
    for source, text in sources:
        match = text_pattern.search(text) if source != "STRUCTURED_ATTRIBUTE" else None
        if source == "STRUCTURED_ATTRIBUTE" and key_pattern.search(text):
            match = re.search(rf"({_DIRECTION_RE})", text, re.I)
        if match:
            raw = match.group(1)
            return (
                _DIRECTION_MAP.get(_title_direction(raw), "UNKNOWN"),
                _evidence(
                    raw,
                    source,
                    0.98
                    if source == "STRUCTURED_ATTRIBUTE"
                    else 0.90
                    if source == "TITLE_EXPLICIT"
                    else 0.80,
                    "explicit_direction",
                ),
                False,
            )
    return "UNKNOWN", None, False


def _extract_view(
    sources: list[tuple[str, str]],
) -> tuple[str, str | None, dict[str, str] | None, bool]:
    patterns = (
        ("LAKE", r"view\s+(?:hồ|lake)"),
        ("RIVER", r"view\s+(?:sông|sông\s+hồng)"),
        ("PARK", r"view\s+(?:công viên|vườn hoa)"),
        ("INTERNAL", r"view\s+(?:nội khu|xuống\s+sân chơi)"),
        ("CITY", r"view\s+(?:thành phố|city)"),
        ("OPEN", r"view\s+(?:thoáng|mở|open)"),
    )
    for source, text in sources:
        matches = [
            category for category, pattern in patterns if re.search(pattern, text, re.I)
        ]
        if matches:
            ambiguous = len(set(matches)) > 1
            raw = "; ".join(matches)
            return (
                "UNKNOWN" if ambiguous else matches[0],
                raw,
                _evidence(
                    raw,
                    source,
                    0.98
                    if source == "STRUCTURED_ATTRIBUTE"
                    else 0.90
                    if source == "TITLE_EXPLICIT"
                    else 0.80,
                    "multiple_view_values" if ambiguous else "explicit_view",
                ),
                ambiguous,
            )
    return "UNKNOWN", None, None, False


def _extract_boolean(
    sources: list[tuple[str, str]], kind: str
) -> tuple[bool | None, dict[str, str] | None]:
    if kind == "corner":
        positive = re.compile(r"căn\s+góc", re.I)
        negative = re.compile(r"không\s+(?:phải\s+là\s+)?căn\s+góc", re.I)
    else:
        positive = re.compile(r"(?:2|hai|nhiều)\s+mặt\s+thoáng", re.I)
        negative = re.compile(r"không\s+(?:có\s+)?(?:2|hai|nhiều)\s+mặt\s+thoáng", re.I)
    for source, text in sources:
        if negative.search(text):
            return None, _evidence(
                "negative/ambiguous",
                source,
                0.90 if source != "DESCRIPTION_EXPLICIT" else 0.80,
                "negated_or_ambiguous",
            )
        if positive.search(text):
            return True, _evidence(
                positive.search(text).group(0),
                source,
                0.98
                if source == "STRUCTURED_ATTRIBUTE"
                else 0.90
                if source == "TITLE_EXPLICIT"
                else 0.80,
                "explicit_boolean",
            )
    return None, None


def _sources(
    attributes: tuple[tuple[str, str], ...],
    title: str,
    description: str,
) -> list[tuple[str, str]]:
    structured = "\n".join(f"{key}: {value}" for key, value in attributes)
    return [
        ("STRUCTURED_ATTRIBUTE", structured),
        ("TITLE_EXPLICIT", title),
        ("DESCRIPTION_EXPLICIT", description),
    ]


def _evidence(raw: str, source: str, confidence: float, reason: str) -> dict[str, str]:
    return {
        "raw": _sanitize(raw),
        "source": source,
        "confidence": f"{confidence:.2f}",
        "reason": reason,
    }


def _confidence(evidence: dict[str, str] | None) -> float | None:
    return float(evidence["confidence"]) if evidence else None


def _clean(value: str | None) -> str:
    return " ".join((value or "").split())


def _contains(text: str, phrase: str) -> bool:
    return phrase.casefold() in text.casefold()


def _title_direction(value: str) -> str:
    lowered = value.casefold()
    for phrase, _ in _DIRECTION_PATTERNS:
        if phrase.casefold() == lowered:
            return phrase
    return value


def _sanitize(value: str) -> str:
    value = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[REDACTED_EMAIL]", value)
    return re.sub(
        r"(?<!\d)(?:\+?84|0)[\s.()-]*\d(?:[\s.()-]*\d){7,}(?!\d)",
        "[REDACTED_PHONE]",
        value,
    )


def _source_field(name: str) -> str:
    return {
        "floor_number": "floor_source",
        "floor_band": "floor_source",
        "tower": "tower_source",
        "legal_status": "legal_source",
        "furniture": "furniture_source",
        "condition": "condition_source",
        "door_direction": "door_direction_source",
        "balcony_direction": "balcony_direction_source",
        "view": "view_source",
        "corner_unit": "corner_source",
        "multiple_exposure": "multiple_exposure_source",
    }[name]


def _confidence_field(name: str) -> str:
    return _source_field(name).replace("_source", "_confidence")


def _source_bucket(source: str) -> str:
    return {
        "STRUCTURED_ATTRIBUTE": "STRUCTURED",
        "TITLE_EXPLICIT": "TITLE",
        "DESCRIPTION_EXPLICIT": "DESCRIPTION",
    }.get(source, "OTHER")


def _recommendation(
    coverage: float, high_confidence: float, conflict_rate: float
) -> tuple[str, str]:
    if coverage >= 0.50 and high_confidence >= 0.40 and conflict_rate <= 0.10:
        return "STRONG", "broad observed support with conservative evidence"
    if coverage >= 0.20 and conflict_rate <= 0.20:
        return (
            "EXPERIMENTAL",
            "usable signal but missingness or support remains material",
        )
    return (
        "DROP_FOR_NOW",
        "coverage is too low or ambiguity is too high for MVP modeling",
    )


def _extracted_count(row: dict[str, Any]) -> int:
    return sum(
        row.get(field) not in (None, "UNKNOWN")
        for field in (
            "floor_number",
            "tower_canonical_candidate",
            "legal_status",
            "furniture",
            "condition",
            "door_direction",
            "balcony_direction",
            "view_category",
        )
    ) + sum(row.get(field) is True for field in ("corner_unit", "multiple_exposure"))


def feature_row_to_json(row: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe copy for reports and review artifacts."""

    return asdict(row) if hasattr(row, "__dataclass_fields__") else dict(row)


def _feature_value(record: dict[str, Any], name: str) -> Any:
    value = record.get(name)
    if name in {"feature_ambiguous_flags"} and isinstance(value, tuple):
        return json.dumps(list(value), ensure_ascii=False)
    return value
