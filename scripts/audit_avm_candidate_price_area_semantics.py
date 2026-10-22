"""Audit price and apartment-area semantics in the v1.14 candidate.

The audit is read-only with respect to candidate and frozen artifacts. It writes
an independent observation-level report and opens source HTML only for rows
raised by deterministic or statistical screening rules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATE = (
    ROOT
    / "data/processed/national_avm_v040_candidate/"
    / "batdongsan-national-avm-v1.14-7d7d647d6e59"
)
DEFAULT_OUTPUT = (
    ROOT / "data/quality/avm_price_area_semantics_audit_v114_candidate_20261001.json"
)

EXPECTED_ROWS = 11_495
EXTREME_HIGH_VND_PER_M2 = 500_000_000
EXTREME_LOW_VND_PER_M2 = 1_000_000
MIN_CITY_SAMPLE_FOR_ROBUST_SCREEN = 30
ROBUST_LOG_Z_REVIEW_THRESHOLD = 5.0
MIN_AREA_M2_REVIEW = 10.0
MAX_AREA_M2_REVIEW = 500.0

PER_AREA_RATE_RE = re.compile(
    r"\b\d[\d.,]*\s*(?:tỷ|tỉ|ty|triệu|trieu|tr|nghìn|ngàn)"
    r"\s*/\s*(?:\d+(?:[,.]\d+)?\s*)?m(?:2|²|Â²)?\b",
    re.IGNORECASE,
)
DISPLAYED_UNIT_RE = re.compile(
    r"~?\s*([\d.,]+)\s*(triệu|trieu|tr|nghìn|ngàn)"
    r"\s*/\s*m(?:2|²|Â²)?\b",
    re.IGNORECASE,
)
TOTAL_PRICE_RE = re.compile(
    r"(?<![\w.,])([\d.,]+)\s*(tỷ|tỉ|ty|triệu|trieu|tr|nghìn|ngàn)\b",
    re.IGNORECASE,
)
SITE_PRICE_WARNING_RE = re.compile(
    r"giá\s+(?:chênh\s+lệch\s+bất\s+thường|nằm\s+ngoài\s+khoảng)"
    r"[^.]{0,100}(?:giá|phổ\s+biến)?",
    re.IGNORECASE,
)
PRICE_WARNING_ABNORMAL_RE = re.compile(
    r"giá\s+chênh\s+lệch\s+bất\s+thường", re.IGNORECASE
)
PRICE_WARNING_OUTSIDE_RE = re.compile(
    r"giá\s+nằm\s+ngoài\s+khoảng\s+giá\s+phổ\s+biến", re.IGNORECASE
)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d|\*){7,12}(?!\d)")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
LAND_LISTING_TITLE_RE = re.compile(
    r"(?:\blô\s+đất\b|\bđất\s+nền\b|\bđất\s+vườn\b|"
    r"\bđất\s*\(\s*tmdv\s*\)|\bdiện\s+tích\s+lô\s+đất\b|"
    r"\bquỹ\s+đất\b.{0,100}\b\d[\d.,]*\s*m(?:2|²)\b|"
    r"\bnhà\s+xưởng\b|"
    r"\b\d[\d.,]*\s*m(?:2|²)\s+đất\b)",
    re.IGNORECASE,
)
APARTMENT_PRODUCT_TITLE_RE = re.compile(
    r"\b(?:căn\s+hộ|chung\s+cư|studio|penthouse|sky\s*villa|"
    r"officetel|\d\s*pn|\d+\s+căn)\b",
    re.IGNORECASE,
)
COMBINED_APARTMENT_TOTAL_AREA_RE = re.compile(
    r"(?:\b\d+\s+căn(?:\s+hộ)?\b.{0,120}\btổng\s+diện\s+tích\b|"
    r"\btổng\s+diện\s+tích\b.{0,120}\b\d+\s+căn(?:\s+hộ)?\b)",
    re.IGNORECASE,
)
TOTAL_AREA_VALUE_RE = re.compile(
    r"\btổng\s+diện\s+tích\s*[:\-]?\s*(?P<area>[\d.,]+)\s*m(?:2|²)\b",
    re.IGNORECASE,
)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _parse_number(text: str) -> float | None:
    value = text.strip()
    if "," in value:
        value = value.replace(".", "").replace(",", ".")
    try:
        return float(value)
    except ValueError:
        return None


def _parse_amount_number(text: str) -> float | None:
    value = text.strip()
    if re.fullmatch(r"\d{1,3}\.\d{3}", value):
        value = value.replace(".", "")
    return _parse_number(value)


def _combined_area_matches_observation(text: str, area: float | None) -> bool:
    if area is None or area <= 0:
        return False
    for context in COMBINED_APARTMENT_TOTAL_AREA_RE.finditer(text):
        nearby = text[context.start() : min(len(text), context.end() + 80)]
        value_match = TOTAL_AREA_VALUE_RE.search(nearby)
        if value_match is None:
            continue
        total_area = _parse_amount_number(value_match.group("area"))
        if total_area is not None and abs(total_area - area) <= max(0.75, area * 0.01):
            return True
    return False


def _unit_multiplier(unit: str) -> float:
    folded = unit.casefold()
    if folded in {"tỷ", "tỉ", "ty"}:
        return 1_000_000_000.0
    if folded in {"triệu", "trieu", "tr"}:
        return 1_000_000.0
    return 1_000.0


def _displayed_unit_price(text: str | None) -> float | None:
    if not text:
        return None
    match = DISPLAYED_UNIT_RE.search(text)
    if match is None:
        return None
    number = _parse_amount_number(match.group(1))
    return number * _unit_multiplier(match.group(2)) if number is not None else None


def _first_total_price(text: str | None) -> tuple[float | None, str | None]:
    if not text:
        return None, None
    match = TOTAL_PRICE_RE.search(text)
    if match is None:
        return None, None
    number = _parse_amount_number(match.group(1))
    if number is None:
        return None, match.group(0)
    return number * _unit_multiplier(match.group(2)), match.group(0)


def _redact(text: str, limit: int = 280) -> str:
    cleaned = PHONE_RE.sub("[CONTACT REDACTED]", text)
    cleaned = EMAIL_RE.sub("[CONTACT REDACTED]", cleaned)
    return " ".join(cleaned.split())[:limit]


def _description_context(description: str | None) -> str | None:
    if not description:
        return None
    amount = TOTAL_PRICE_RE.search(description)
    if amount:
        start, end = amount.span()
        return _redact(description[max(0, start - 120) : end + 130], 260)
    cue = re.search(
        r"(?:đặt\s+cọc|cọc|thanh\s+toán|trả\s+trước|giá\s+tham\s+khảo|"
        r"giá\s+từ|giá\s+bán|diện\s+tích)"
        r"[^.]{0,180}",
        description,
        re.IGNORECASE,
    )
    return _redact(cue.group(0), 260) if cue else _redact(description, 260)


def _quantile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _robust_city_statistics(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    by_city: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        price_per_sqm = row["current"]["price_per_sqm_vnd"]
        if price_per_sqm is not None and price_per_sqm > 0:
            by_city[row["city"]].append(math.log10(price_per_sqm))

    result: dict[str, dict[str, float]] = {}
    for city, values in by_city.items():
        median = statistics.median(values)
        mad = statistics.median(abs(value - median) for value in values)
        if mad > 0 and len(values) >= MIN_CITY_SAMPLE_FOR_ROBUST_SCREEN:
            result[city] = {"median_log10": median, "mad_log10": mad}
    return result


def _append_cause(row: dict[str, Any], cause: str) -> None:
    if cause not in row["review"]["suspected_causes"]:
        row["review"]["suspected_causes"].append(cause)


def _make_source_excerpt(
    html_text: str,
    *,
    unit_evidence: str | None,
    price_text: str | None,
) -> str | None:
    candidates: list[str] = []
    if unit_evidence:
        per_area = PER_AREA_RATE_RE.search(unit_evidence)
        if per_area:
            candidates.append(per_area.group(0))
        candidates.append(unit_evidence[:180])
    if price_text:
        candidates.append(price_text[:120])
    warning = SITE_PRICE_WARNING_RE.search(html_text)
    if warning:
        candidates.append(warning.group(0))

    folded_text = " ".join(html_text.split())
    for candidate in candidates:
        candidate = " ".join(candidate.split())
        for search_term in (candidate, candidate[:70]):
            if not search_term:
                continue
            match = re.search(re.escape(search_term), folded_text, re.IGNORECASE)
            if match:
                return _redact(
                    folded_text[max(0, match.start() - 100) : match.end() + 140]
                )

    unit_match = PER_AREA_RATE_RE.search(folded_text)
    if unit_match:
        return _redact(
            folded_text[max(0, unit_match.start() - 100) : unit_match.end() + 140]
        )
    total_match = TOTAL_PRICE_RE.search(folded_text)
    if total_match:
        return _redact(
            folded_text[max(0, total_match.start() - 100) : total_match.end() + 140]
        )
    return None


def _source_warning_kind(text: str) -> str | None:
    if PRICE_WARNING_ABNORMAL_RE.search(text):
        return "price_difference_unusual"
    if PRICE_WARNING_OUTSIDE_RE.search(text):
        return "price_outside_popular_range"
    return None


def _scan_all_source_price_warnings(
    raw_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, str]], int]:
    """Find visible platform price warnings across all listing snapshots."""

    flagged: dict[str, dict[str, str]] = {}
    missing = 0
    for listing_id, raw in raw_by_id.items():
        relative = raw.get("snapshot_path")
        if not relative:
            missing += 1
            continue
        path = ROOT / Path(str(relative).replace("\\", "/"))
        if not path.is_file():
            missing += 1
            continue
        payload = path.read_bytes()
        text = " ".join(BeautifulSoup(payload, "html.parser").stripped_strings)
        warning_kind = _source_warning_kind(text)
        if warning_kind is None:
            continue
        flagged[listing_id] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "text": text,
            "warning_kind": warning_kind,
        }
    return flagged, missing


def _apply_source_warning(
    row: dict[str, Any], warning_kind: str, html_text: str
) -> None:
    _append_cause(row, "source_page_warns_price_outside_typical_range")
    row["source"]["page_price_warning_kind"] = warning_kind
    match = SITE_PRICE_WARNING_RE.search(html_text)
    if match:
        row["source"]["page_price_warning_evidence"] = _redact(
            html_text[max(0, match.start() - 70) : match.end() + 100], 220
        )
    if row["review"]["suggested_action"] != "quarantine":
        row["review"]["suggested_action"] = "manual_review"
        row["review"]["confidence"] = "medium"
    note = (
        "The archived page displays a price-range "
        "warning; it does not establish a corrected price."
    )
    if note not in row["review"]["notes"]:
        row["review"]["notes"].append(note)


def _load_raw_index(candidate: Path) -> dict[str, dict[str, Any]]:
    payload = _read_json(candidate / "frozen_raw.json")
    records: dict[str, dict[str, Any]] = {}
    for raw in payload.get("records", []):
        provenance = raw.get("_listing_revision_provenance") or {}
        records[str(raw["listing_id"])] = {
            "listing_id": str(raw["listing_id"]),
            "snapshot_path": raw.get("_snapshot_path")
            or provenance.get("snapshot_path"),
            "snapshot_sha256": provenance.get("snapshot_sha256"),
            "url": raw.get("url"),
            "title": raw.get("title"),
            "description": raw.get("description"),
            "primary_total_price_vnd": raw.get("asking_price_vnd"),
            "primary_area_m2": raw.get("area_m2"),
            "price_text": raw.get("price_text"),
            "source_fields": raw.get("source_fields") or {},
            "parser_warnings": raw.get("parser_warnings") or [],
        }
    return records


def _load_observations(candidate: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for filename in ("clean.json", "proxy.json", "quarantine.json"):
        payload = _read_json(candidate / filename)
        for source in payload.get("records", []):
            price = _number(source.get("asking_price_vnd"))
            area = _number(source.get("area_m2"))
            tuple_evidence = (source.get("unit_tuple") or {}).get("evidence")
            records.append(
                {
                    "observation_id": str(source.get("observation_id") or ""),
                    "listing_id": str(source.get("source_listing_id") or ""),
                    "observation_type": source.get("observation_type"),
                    "city": str(source.get("city") or "UNKNOWN"),
                    "quality_class": str(
                        source.get("avm_eligibility") or filename[:-5]
                    ),
                    "quality_reason": source.get("quality_reason"),
                    "price_quality": source.get("price_quality"),
                    "price_outlier_reason": source.get("price_outlier_reason"),
                    "current": {
                        "total_price_vnd": price,
                        "area_m2": area,
                        "price_per_sqm_vnd": (
                            price / area
                            if price is not None and area and area > 0
                            else None
                        ),
                    },
                    "unit_tuple_evidence": (
                        str(tuple_evidence) if tuple_evidence is not None else None
                    ),
                    "unit_tuple_source_row": (source.get("unit_tuple") or {}).get(
                        "source_row"
                    ),
                }
            )
        del payload
    return records


def _screen_rows(
    rows: list[dict[str, Any]], raw_by_id: dict[str, dict[str, Any]]
) -> dict[str, dict[str, float]]:
    robust_stats = _robust_city_statistics(rows)
    for row in rows:
        raw = raw_by_id.get(row["listing_id"], {})
        current_price = row["current"]["total_price_vnd"]
        current_area = row["current"]["area_m2"]
        current_ppsqm = row["current"]["price_per_sqm_vnd"]
        displayed_ppsqm = _displayed_unit_price(raw.get("price_text"))
        row["source"] = {
            "snapshot_path": raw.get("snapshot_path"),
            "snapshot_sha256": raw.get("snapshot_sha256"),
            "html_sha256_verified": None,
            "html_trace_status": "not_opened_no_review_trigger",
            "primary_total_price_vnd": raw.get("primary_total_price_vnd"),
            "primary_area_m2": raw.get("primary_area_m2"),
            "price_text": raw.get("price_text"),
            "displayed_price_per_sqm_vnd": displayed_ppsqm,
            "price_type_found": None,
            "evidence_excerpt": None,
            "page_price_warning_evidence": None,
            "page_price_warning_kind": None,
            "listing_title": _redact(str(raw.get("title") or ""), 220)
            if raw.get("title")
            else None,
            "listing_description_context": _description_context(raw.get("description")),
            "source_parser_fields": raw.get("source_fields", {}),
        }
        row["review"] = {
            "suspected_causes": [],
            "confidence": "none",
            "suggested_action": "keep",
            "notes": [],
        }

        title = str(raw.get("title") or "")
        land_title_match = LAND_LISTING_TITLE_RE.search(title)
        combined_area_signal = row[
            "observation_type"
        ] == "extracted_unit" and _combined_area_matches_observation(
            "\n".join(
                [
                    str(row["unit_tuple_evidence"] or ""),
                    str(raw.get("description") or ""),
                ]
            ),
            row["current"]["area_m2"],
        )
        if land_title_match and not APARTMENT_PRODUCT_TITLE_RE.search(title):
            _append_cause(row, "explicit_land_listing_not_apartment_area")
            row["review"]["confidence"] = "high"
            row["review"]["suggested_action"] = "quarantine"
            row["review"]["notes"].append(
                "The listing title explicitly describes land or a "
                "factory property; its area is not an apartment area."
            )
        if combined_area_signal:
            _append_cause(row, "combined_apartment_area_not_single_unit_area")
            row["review"]["confidence"] = "high"
            row["review"]["suggested_action"] = "quarantine"
            row["review"]["notes"].append(
                "The tuple explicitly combines multiple apartments and "
                "labels their combined area; it is not one apartment observation."
            )

        per_area_evidence = bool(
            row["unit_tuple_evidence"]
            and PER_AREA_RATE_RE.search(row["unit_tuple_evidence"])
        )
        row["source"]["area_type_found"] = (
            "per_sqm_denominator_not_apartment_area"
            if per_area_evidence
            else "combined_area_of_multiple_apartments"
            if combined_area_signal
            else "land_or_factory_area_not_apartment_area"
            if land_title_match and not APARTMENT_PRODUCT_TITLE_RE.search(title)
            else "explicit_secondary_unit_area"
            if row["observation_type"] == "extracted_unit"
            else "primary_apartment_area"
        )
        if row["observation_type"] == "extracted_unit" and per_area_evidence:
            _append_cause(row, "per_sqm_rate_extracted_as_unit_total")
            row["review"]["notes"].append(
                "Tuple evidence labels the amount per m²; it is not an apartment total."
            )

        if row["observation_type"] == "confirmed_unit":
            raw_price = _number(raw.get("primary_total_price_vnd"))
            raw_area = _number(raw.get("primary_area_m2"))
            if (
                current_price is not None
                and raw_price is not None
                and abs(current_price - raw_price) / max(abs(raw_price), 1.0) > 0.01
            ):
                _append_cause(row, "confirmed_unit_total_differs_from_primary_source")
            if (
                current_area is not None
                and raw_area is not None
                and abs(current_area - raw_area) > max(0.75, raw_area * 0.01)
            ):
                _append_cause(row, "confirmed_unit_area_differs_from_primary_source")

            if (
                current_ppsqm is not None
                and displayed_ppsqm is not None
                and abs(current_ppsqm - displayed_ppsqm) / max(displayed_ppsqm, 1.0)
                > 0.05
            ):
                _append_cause(
                    row, "derived_unit_price_disagrees_with_displayed_unit_price"
                )

        if current_ppsqm is not None:
            if current_ppsqm < EXTREME_LOW_VND_PER_M2:
                _append_cause(row, "very_low_price_per_sqm_review_signal")
            if current_ppsqm >= EXTREME_HIGH_VND_PER_M2:
                _append_cause(row, "extreme_high_price_per_sqm_review_signal")

        if current_area is not None and current_area < MIN_AREA_M2_REVIEW:
            _append_cause(row, "apartment_area_below_10_sqm_review_signal")
        if current_area is not None and current_area > MAX_AREA_M2_REVIEW:
            _append_cause(row, "apartment_area_above_500_sqm_review_signal")

        city_stats = robust_stats.get(row["city"])
        if current_ppsqm is not None and current_ppsqm > 0 and city_stats:
            log_value = math.log10(current_ppsqm)
            robust_z = (
                0.6745
                * (log_value - city_stats["median_log10"])
                / city_stats["mad_log10"]
            )
            row["city_robust_log_price_per_sqm_z"] = round(robust_z, 4)
            if abs(robust_z) >= ROBUST_LOG_Z_REVIEW_THRESHOLD:
                _append_cause(row, "city_robust_price_per_sqm_outlier_review_signal")
        else:
            row["city_robust_log_price_per_sqm_z"] = None

        raw_warning = any(
            SITE_PRICE_WARNING_RE.search(str(value))
            for value in (
                raw.get("title"),
                raw.get("description"),
                raw.get("price_text"),
            )
            if value
        )
        if raw_warning:
            _append_cause(row, "source_page_warns_price_outside_typical_range")

        source_total, source_amount_text = _first_total_price(raw.get("price_text"))
        tuple_total, tuple_amount_text = _first_total_price(row["unit_tuple_evidence"])
        high_source_supported = bool(
            displayed_ppsqm is not None
            and current_ppsqm is not None
            and abs(current_ppsqm - displayed_ppsqm) / max(displayed_ppsqm, 1.0) <= 0.05
        ) or bool(
            row["observation_type"] == "extracted_unit"
            and tuple_total is not None
            and row["unit_tuple_evidence"]
            and not per_area_evidence
        )

        if per_area_evidence:
            row["review"]["confidence"] = "high"
            row["review"]["suggested_action"] = "quarantine"
        elif any(
            cause
            in {
                "explicit_land_listing_not_apartment_area",
                "combined_apartment_area_not_single_unit_area",
            }
            for cause in row["review"]["suspected_causes"]
        ):
            row["review"]["confidence"] = "high"
            row["review"]["suggested_action"] = "quarantine"
        elif any(
            cause.startswith("confirmed_unit_")
            or cause == "derived_unit_price_disagrees_with_displayed_unit_price"
            for cause in row["review"]["suspected_causes"]
        ):
            row["review"]["confidence"] = "high"
            row["review"]["suggested_action"] = "quarantine"
        elif (
            "extreme_high_price_per_sqm_review_signal"
            in row["review"]["suspected_causes"]
            and high_source_supported
        ):
            row["review"]["confidence"] = "high"
            row["review"]["suggested_action"] = "keep"
            row["review"]["notes"].append(
                "The source price and area support the high unit price; "
                "keep the recorded amount without clipping or exclusion."
            )
        elif row["review"]["suspected_causes"]:
            row["review"]["confidence"] = "medium" if raw_warning else "low"
            row["review"]["suggested_action"] = "manual_review"
            if raw_warning:
                row["review"]["notes"].append(
                    "The source page itself displays a price-range "
                    "warning; this does not establish a corrected price."
                )

        if per_area_evidence:
            price_type = "per_sqm_rate_in_unit_evidence"
            evidence = row["unit_tuple_evidence"]
        elif row["observation_type"] == "extracted_unit" and tuple_total is not None:
            price_type = "explicit_secondary_unit_total_in_listing_text"
            evidence = row["unit_tuple_evidence"]
        elif displayed_ppsqm is not None and source_total is not None:
            price_type = "primary_total_with_displayed_price_per_sqm"
            evidence = raw.get("price_text")
        elif source_total is not None:
            price_type = "primary_total_price"
            evidence = raw.get("price_text") or source_amount_text
        else:
            price_type = "missing_or_ambiguous_in_parsed_source_text"
            evidence = row["unit_tuple_evidence"] or raw.get("price_text")
        row["source"]["price_type_found"] = price_type
        row["source"]["evidence_excerpt"] = _redact(evidence, 220) if evidence else None
        row["source"]["source_text_total_price_vnd"] = source_total
        row["source"]["source_tuple_quoted_amount_vnd"] = tuple_total
        row["source"]["source_tuple_amount_text"] = tuple_amount_text

    return robust_stats


def _trace_flagged_rows(
    rows: list[dict[str, Any]],
    raw_by_id: dict[str, dict[str, Any]],
    warning_sources: dict[str, dict[str, str]],
) -> None:
    cache: dict[str, dict[str, str | None]] = {
        listing_id: {
            "sha256": source["sha256"],
            "text": source["text"],
            "warning_kind": source["warning_kind"],
            "status": "html_sha256_verified",
        }
        for listing_id, source in warning_sources.items()
    }
    for row in rows:
        if not row["review"]["suspected_causes"]:
            continue
        listing_id = row["listing_id"]
        if listing_id not in cache:
            raw = raw_by_id.get(listing_id, {})
            relative = raw.get("snapshot_path")
            if not relative:
                cache[listing_id] = {
                    "sha256": None,
                    "text": None,
                    "warning_kind": None,
                    "status": "snapshot_path_missing",
                }
            else:
                path = ROOT / Path(str(relative).replace("\\", "/"))
                if not path.is_file():
                    cache[listing_id] = {
                        "sha256": None,
                        "text": None,
                        "warning_kind": None,
                        "status": "snapshot_file_missing",
                    }
                else:
                    payload = path.read_bytes()
                    actual_hash = hashlib.sha256(payload).hexdigest()
                    text = " ".join(
                        BeautifulSoup(payload, "html.parser").stripped_strings
                    )
                    cache[listing_id] = {
                        "sha256": actual_hash,
                        "text": text,
                        "warning_kind": _source_warning_kind(text),
                        "status": "html_sha256_verified",
                    }
        actual_hash = cache[listing_id]["sha256"]
        html_text = cache[listing_id]["text"]
        warning_kind = cache[listing_id]["warning_kind"]
        trace_status = cache[listing_id]["status"] or "unknown"
        raw = raw_by_id.get(listing_id, {})
        excerpt = (
            _make_source_excerpt(
                html_text,
                unit_evidence=row["unit_tuple_evidence"],
                price_text=raw.get("price_text"),
            )
            if html_text
            else None
        )
        row["source"]["html_sha256_verified"] = actual_hash
        row["source"]["html_trace_status"] = trace_status
        if excerpt:
            row["source"]["evidence_excerpt"] = excerpt
        if warning_kind and html_text:
            _apply_source_warning(row, warning_kind, html_text)
        expected_hash = raw.get("snapshot_sha256")
        if actual_hash and expected_hash and actual_hash != expected_hash:
            _append_cause(row, "source_html_hash_differs_from_manifest")
            row["review"]["confidence"] = "high"
            row["review"]["suggested_action"] = "manual_review"
            row["review"]["notes"].append(
                "The file hash differs from the raw-record "
                "snapshot hash; source attribution needs review."
            )
        if trace_status != "html_sha256_verified":
            _append_cause(row, trace_status)
            row["review"]["suggested_action"] = "manual_review"
            row["review"]["notes"].append(
                "The suspicious row could not be verified against its source HTML file."
            )


def _group_counts(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(field) or "UNKNOWN")].append(row)
    output: dict[str, Any] = {}
    for key, group in sorted(groups.items()):
        cause_counts = Counter(
            cause for row in group for cause in row["review"]["suspected_causes"]
        )
        output[key] = {
            "rows": len(group),
            "rows_with_review_findings": sum(
                bool(row["review"]["suspected_causes"]) for row in group
            ),
            "rows_by_cause": dict(sorted(cause_counts.items())),
        }
    return output


def build_report(candidate: Path, output: Path) -> dict[str, Any]:
    candidate = candidate.resolve()
    manifest_path = candidate / "manifest.json"
    manifest = _read_json(manifest_path)
    raw_by_id = _load_raw_index(candidate)
    rows = _load_observations(candidate)
    warning_sources, missing_html_count = _scan_all_source_price_warnings(raw_by_id)
    robust_stats = _screen_rows(rows, raw_by_id)

    for row in rows:
        source = warning_sources.get(row["listing_id"])
        if source:
            _apply_source_warning(row, source["warning_kind"], source["text"])

    if len(rows) != EXPECTED_ROWS or len(rows) != manifest.get("rows"):
        raise ValueError(
            f"candidate row count mismatch: scanned={len(rows)}, "
            f"expected={EXPECTED_ROWS}, manifest={manifest.get('rows')}"
        )
    observation_ids = [row["observation_id"] for row in rows]
    duplicate_ids = [
        item for item, count in Counter(observation_ids).items() if count > 1
    ]
    if duplicate_ids:
        raise ValueError(f"duplicate observation_id values: {duplicate_ids[:5]}")
    if any(not row["observation_id"] for row in rows):
        raise ValueError("candidate row is missing observation_id")

    _trace_flagged_rows(rows, raw_by_id, warning_sources)

    by_cause = Counter(
        cause for row in rows for cause in row["review"]["suspected_causes"]
    )
    quality_counts = Counter(row["quality_class"] for row in rows)
    review_counts = Counter(row["review"]["suggested_action"] for row in rows)
    pp_by_city: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row["current"]["price_per_sqm_vnd"]
        if value is not None and value > 0:
            pp_by_city[row["city"]].append(value)
    distributions = {
        city: {
            "rows_with_price_per_sqm": len(values),
            "p01_vnd_per_sqm": _quantile(values, 0.01),
            "p05_vnd_per_sqm": _quantile(values, 0.05),
            "median_vnd_per_sqm": _quantile(values, 0.50),
            "p95_vnd_per_sqm": _quantile(values, 0.95),
            "p99_vnd_per_sqm": _quantile(values, 0.99),
        }
        for city, values in sorted(pp_by_city.items())
    }

    source_trace_counts = Counter(row["source"]["html_trace_status"] for row in rows)
    output_payload = {
        "schema_version": "avm-candidate-price-area-semantics-audit-v1",
        "generated_from": "existing_candidate_read_only",
        "candidate": {
            "path": str(candidate.relative_to(ROOT)),
            "manifest_path": str(manifest_path.relative_to(ROOT)),
            "manifest_sha256": _sha256(manifest_path),
            "schema_version": manifest.get("schema_version"),
            "rows": manifest.get("rows"),
            "unique_listings": manifest.get("unique_listings"),
            "frozen_version": manifest.get("frozen_version"),
        },
        "scope": {
            "observations_scanned": len(rows),
            "source_listings": len(raw_by_id),
            "unique_observation_ids": len(set(observation_ids)),
            "price_definition": "total_price_vnd = candidate asking_price_vnd",
            "unit_price_definition": "price_per_sqm_vnd = total_price_vnd / area_m2",
            "area_definition": "area_m2 = apartment or candidate-unit area",
        },
        "thresholds_used_only_for_review_queue": {
            "absolute_low_vnd_per_sqm": EXTREME_LOW_VND_PER_M2,
            "absolute_high_vnd_per_sqm": EXTREME_HIGH_VND_PER_M2,
            "city_robust_log_mad_z": ROBUST_LOG_Z_REVIEW_THRESHOLD,
            "minimum_city_rows_for_robust_screen": MIN_CITY_SAMPLE_FOR_ROBUST_SCREEN,
            "area_below_sqm": MIN_AREA_M2_REVIEW,
            "area_above_sqm": MAX_AREA_M2_REVIEW,
            "note": (
                "Screening thresholds create review findings "
                "only; they never change a price or area value."
            ),
        },
        "summary": {
            "quality_class_counts": dict(sorted(quality_counts.items())),
            "suggested_action_counts": dict(sorted(review_counts.items())),
            "rows_with_review_findings": sum(
                bool(row["review"]["suspected_causes"]) for row in rows
            ),
            "rows_by_suspected_cause": dict(sorted(by_cause.items())),
            "rows_by_quality_class": _group_counts(rows, "quality_class"),
            "rows_by_city": _group_counts(rows, "city"),
            "city_price_per_sqm_distribution_vnd": distributions,
            "city_robust_log_price_per_sqm_parameters": robust_stats,
            "source_html_trace_status_counts": dict(
                sorted(source_trace_counts.items())
            ),
            "source_page_price_warning_listings": len(warning_sources),
            "source_html_missing_listings": missing_html_count,
        },
        "records": sorted(rows, key=lambda item: item["observation_id"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(output_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = build_report(args.candidate_dir, args.output)
    summary = payload["summary"]
    print(
        json.dumps(
            {
                "report": str(args.output.resolve()),
                "observations_scanned": payload["scope"]["observations_scanned"],
                "rows_with_review_findings": summary["rows_with_review_findings"],
                "suggested_action_counts": summary["suggested_action_counts"],
                "rows_by_suspected_cause": summary["rows_by_suspected_cause"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
