"""Offline quality rules for the frozen Batdongsan current snapshot.

The functions in this module are deliberately non-destructive: they classify
persisted parsed rows and never replace values in a raw snapshot.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

COORDINATE_SOURCE_VALUES = {
    "structured_field",
    "embedded_state",
    "project_coordinate",
    "fallback/default",
    "parser-derived",
}

# These are plausibility envelopes, not administrative boundaries. They are
# intentionally wider than the urban core so that a valid suburban project is
# not rejected. The city label comes from the fixed acquisition partition.
CITY_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "Hanoi": (20.70, 21.50, 105.30, 106.20),
    "Ho Chi Minh City": (10.30, 11.20, 106.20, 107.20),
    "Da Nang": (15.80, 16.30, 107.80, 108.50),
    "Hai Phong": (20.50, 21.10, 106.40, 106.90),
    "Binh Duong": (10.50, 11.60, 106.30, 107.30),
    "Hung Yen": (20.35, 21.10, 105.75, 106.35),
    # 2025 province combines former Khanh Hoa and Ninh Thuan; conservative
    # mainland envelope from their official geographic extents. This is a
    # plausibility screen, not a replacement for an administrative polygon.
    # https://tongdieutrakinhte2026.nso.gov.vn/Blog/Detail/don-vi-hanh-chinh-viet-nam
    # https://www.ninhthuan.gov.vn/portal/VanBan/2023-11/d449fc6d1c05cc4d84.pdf
    # https://thuvienkhanhhoa.gov.vn/vi/tong-quan-ve-khanh-hoa/dieu-kien-tu-nhien
    "Khanh Hoa": (10.70, 12.90, 108.10, 109.50),
}

DEFAULT_COORDINATE_MIN_REPEATS = 100
DEFAULT_COORDINATE_MIN_PROJECTS = 50
DEFAULT_COORDINATE_MIN_WARDS = 25
EXTREME_PRICE_PER_M2_VND = 500_000_000

PARSER_FIELDS = (
    "parser_version",
    "listing_id",
    "url",
    "title",
    "asking_price_vnd",
    "price_text",
    "area_m2",
    "bedrooms",
    "bathrooms",
    "project",
    "district",
    "ward",
    "full_location",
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
    "multi_unit_listing",
    "multi_unit_evidence",
    "parser_warnings",
    "source_fields",
)

_TRACKING_QUERY_KEYS = {
    "c",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "referrer",
}
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d|\*){7,12}(?!\d)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_DISPLAYED_UNIT_RE = re.compile(r"~\s*([\d.,]+)\s*(triệu|nghìn)\s*/\s*m", re.IGNORECASE)
_RANGE_RE = re.compile(
    r"(?:\btừ\b|\bfrom\b|(?<!m)\d[\d,.]*\s*[-–—]\s*"
    r"\d[\d,.]*\s*(?:tỷ|ty|triệu|nghìn))",
    re.IGNORECASE,
)
_NON_UNIT_AREA_RE = re.compile(
    r"(?:sân\s*vườn|ban\s*công|sân\s*thượng|logia)\s*"
    r"[\d.,]+\s*m(?:2|²)",
    re.IGNORECASE,
)
_LAND_LISTING_TITLE_RE = re.compile(
    r"(?:\blô\s+đất\b|\bđất\s+nền\b|\bđất\s+vườn\b|"
    r"\bđất\s*\(\s*tmdv\s*\)|\bdiện\s+tích\s+lô\s+đất\b|"
    r"\bquỹ\s+đất\b.{0,100}\b\d[\d.,]*\s*m(?:2|²)\b|"
    r"\bnhà\s+xưởng\b|"
    r"\b\d[\d.,]*\s*m(?:2|²)\s+đất\b)",
    re.IGNORECASE,
)
_APARTMENT_PRODUCT_TITLE_RE = re.compile(
    r"\b(?:căn\s+hộ|chung\s+cư|studio|penthouse|sky\s*villa|"
    r"officetel|\d\s*pn|\d+\s+căn)\b",
    re.IGNORECASE,
)
_COMBINED_APARTMENT_TOTAL_AREA_RE = re.compile(
    r"(?:\b\d+\s+căn(?:\s+hộ)?\b.{0,120}\btổng\s+diện\s+tích\b|"
    r"\btổng\s+diện\s+tích\b.{0,120}\b\d+\s+căn(?:\s+hộ)?\b)",
    re.IGNORECASE,
)
_TOTAL_AREA_VALUE_RE = re.compile(
    r"\btổng\s+diện\s+tích\s*[:\-]?\s*(?P<area>[\d.,]+)\s*m(?:2|²)\b",
    re.IGNORECASE,
)
_RANGE_TUPLE_RE = re.compile(
    r"(?:cặp\s+căn|\([^)]+(?<!m)\d[\d,.]*\s*[-–—]\s*\d[\d,.]*\s*"
    r"(?:tỷ|ty|triệu|nghìn))",
    re.IGNORECASE,
)
_FROM_RE = re.compile(r"\b(?:từ|from)\b", re.IGNORECASE)


def coordinate_key(latitude: Any, longitude: Any) -> tuple[float, float] | None:
    """Return a stable coordinate key for repetition analysis."""

    try:
        if latitude is None or longitude is None:
            return None
        return round(float(latitude), 10), round(float(longitude), 10)
    except (TypeError, ValueError):
        return None


def coordinate_is_in_city(city: str | None, latitude: Any, longitude: Any) -> bool:
    """Validate a coordinate against the fixed city-aware envelope."""

    pair = coordinate_key(latitude, longitude)
    bounds = CITY_BOUNDS.get(city or "")
    if pair is None or bounds is None:
        return False
    min_lat, max_lat, min_lon, max_lon = bounds
    return min_lat <= pair[0] <= max_lat and min_lon <= pair[1] <= max_lon


def coordinate_quality(
    *,
    city: str | None,
    latitude: Any,
    longitude: Any,
    is_repeated_default: bool,
    default_coordinate: tuple[float, float],
) -> dict[str, Any]:
    """Return non-destructive coordinate quality fields for one listing."""

    pair = coordinate_key(latitude, longitude)
    if pair is None:
        return {
            "coordinate_quality": "missing",
            "coordinate_quarantine_reason": "coordinate_pair_missing_or_invalid",
            "coordinate_default_coordinate": False,
        }
    is_default = is_repeated_default and pair == default_coordinate
    if is_default and city != "Hanoi":
        return {
            "coordinate_quality": "city_mismatch",
            "coordinate_quarantine_reason": (
                "repeated_hanoi_default_coordinate_in_non_hanoi_city"
            ),
            "coordinate_default_coordinate": True,
        }
    if is_default:
        return {
            "coordinate_quality": "suspicious_default",
            "coordinate_quarantine_reason": (
                "coordinate_repeated_across_projects_and_wards"
            ),
            "coordinate_default_coordinate": True,
        }
    if city not in CITY_BOUNDS:
        return {
            "coordinate_quality": "city_reference_missing",
            "coordinate_quarantine_reason": "city_plausibility_reference_missing",
            "coordinate_default_coordinate": False,
        }
    if not coordinate_is_in_city(city, pair[0], pair[1]):
        return {
            "coordinate_quality": "city_mismatch",
            "coordinate_quarantine_reason": "outside_city_plausibility_envelope",
            "coordinate_default_coordinate": False,
        }
    return {
        "coordinate_quality": "valid",
        "coordinate_quarantine_reason": None,
        "coordinate_default_coordinate": False,
    }


def coordinate_source_from_html(
    html: str, stored_source: str | None = None
) -> dict[str, Any]:
    """Describe coordinate provenance without persisting sensitive HTML values."""

    if "data-avm-coordinate-evidence" in html:
        return {
            "coordinate_source": "embedded_state",
            "coordinate_source_path": (
                "script[data-avm-coordinate-evidence]::[0].latitude/[0].longitude"
            ),
            "coordinate_evidence_paths": [
                "script[data-avm-coordinate-evidence]",
                "iframe[data-src]::google_maps_q",
            ],
        }
    if stored_source in COORDINATE_SOURCE_VALUES:
        return {
            "coordinate_source": stored_source,
            "coordinate_source_path": "stored_source_fields.coordinates",
            "coordinate_evidence_paths": [],
        }
    return {
        "coordinate_source": "parser-derived",
        "coordinate_source_path": "parser_output.latitude/longitude",
        "coordinate_evidence_paths": [],
    }


def canonicalize_replay_url(url: str | None) -> str | None:
    """Remove known tracking query parameters for semantic replay comparison."""

    if not url:
        return url
    parsed = urlsplit(url)
    retained = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.casefold() not in _TRACKING_QUERY_KEYS
        and not key.casefold().startswith("utm_")
    ]
    retained.sort()
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(retained), "")
    )


def parse_displayed_price_per_m2(price_text: str | None) -> float | None:
    """Parse a displayed unit-price annotation, when one is present."""

    if not price_text:
        return None
    match = _DISPLAYED_UNIT_RE.search(price_text)
    if match is None:
        return None
    value = match.group(1)
    if "," in value:
        value = value.replace(".", "").replace(",", ".")
    try:
        number = float(value)
    except ValueError:
        return None
    return number * (1_000_000 if match.group(2).casefold() == "triệu" else 1_000)


def _combined_area_matches_observation(
    text: str, observation_area: float
) -> bool:
    """Require an explicit combined-area value matching the candidate area."""

    for context in _COMBINED_APARTMENT_TOTAL_AREA_RE.finditer(text):
        nearby = text[context.start() : min(len(text), context.end() + 80)]
        value_match = _TOTAL_AREA_VALUE_RE.search(nearby)
        if value_match is None:
            continue
        value_text = value_match.group("area")
        if "," in value_text and "." in value_text:
            value_text = value_text.replace(".", "").replace(",", ".")
        elif "," in value_text:
            value_text = value_text.replace(",", ".")
        elif re.fullmatch(r"\d{1,3}\.\d{3}", value_text):
            value_text = value_text.replace(".", "")
        try:
            total_area = float(value_text)
        except ValueError:
            continue
        if abs(total_area - observation_area) <= max(0.75, observation_area * 0.01):
            return True
    return False


def classify_price_semantics(
    *,
    observation_type: str | None,
    price_text: str | None,
    price_vnd: Any,
    unit_tuple: dict[str, Any] | None,
) -> str:
    """Classify price meaning without guessing a total from prose."""

    if observation_type == "extracted_unit":
        evidence = str((unit_tuple or {}).get("evidence") or "")
        if _RANGE_TUPLE_RE.search(evidence) or _FROM_RE.search(evidence):
            return "range_or_from"
        return "explicit_unit_tuple"
    if observation_type == "listing_form_proxy":
        return "listing_form_proxy"
    if observation_type == "uncertain_form_proxy":
        return "uncertain_form_proxy"
    if price_vnd is None:
        return "missing_or_non_numeric"
    if price_text and _RANGE_RE.search(price_text):
        return "range_or_from"
    if parse_displayed_price_per_m2(price_text) is not None:
        return "total_with_displayed_unit"
    return "exact_total"


def price_quality(
    *,
    observation: dict[str, Any],
    raw: dict[str, Any],
    price_semantics: str,
    derived_price_per_m2: float | None,
) -> dict[str, Any]:
    """Return price sanity fields and model eligibility for one observation."""

    price = observation.get("price_vnd")
    area = observation.get("area_m2")
    if not isinstance(price, (int, float)) or price <= 0:
        return {
            "price_quality": "unresolved",
            "price_outlier_reason": "missing_or_non_positive_total_price",
            "eligible_for_price_model": False,
        }
    if not isinstance(area, (int, float)) or area <= 0:
        return {
            "price_quality": "unresolved",
            "price_outlier_reason": "missing_or_non_positive_area",
            "eligible_for_price_model": False,
        }

    tuple_evidence = str((observation.get("unit_tuple") or {}).get("evidence") or "")
    title = str(raw.get("title") or "")
    if (
        _LAND_LISTING_TITLE_RE.search(title)
        and not _APARTMENT_PRODUCT_TITLE_RE.search(title)
    ):
        return {
            "price_quality": "misparsed",
            "price_outlier_reason": "land_listing_area_is_not_apartment_area",
            "eligible_for_price_model": False,
        }
    if (
        observation.get("observation_type") == "extracted_unit"
        and _combined_area_matches_observation(
            f"{tuple_evidence}\n{raw.get('description') or ''}", float(area)
        )
    ):
        return {
            "price_quality": "misparsed",
            "price_outlier_reason": "combined_apartment_area_is_not_single_unit_area",
            "eligible_for_price_model": False,
        }
    raw_area = raw.get("area_m2")
    if (
        observation.get("observation_type") == "extracted_unit"
        and isinstance(raw_area, (int, float))
        and float(area) != float(raw_area)
        and _NON_UNIT_AREA_RE.search(tuple_evidence)
    ):
        return {
            "price_quality": "misparsed",
            "price_outlier_reason": "area_binding_to_non_unit_area",
            "eligible_for_price_model": False,
        }
    if observation.get("observation_type") == "extracted_unit" and (
        _RANGE_TUPLE_RE.search(tuple_evidence) or _FROM_RE.search(tuple_evidence)
    ):
        return {
            "price_quality": "misparsed",
            "price_outlier_reason": "range_or_from_price_area_pairing",
            "eligible_for_price_model": False,
        }
    if observation.get("eligibility") != "clean":
        return {
            "price_quality": "unresolved",
            "price_outlier_reason": "non_clean_observation",
            "eligible_for_price_model": False,
        }
    if derived_price_per_m2 is not None and (
        derived_price_per_m2 >= EXTREME_PRICE_PER_M2_VND
    ):
        return {
            "price_quality": "suspicious",
            "price_outlier_reason": "extreme_derived_price_per_m2",
            "eligible_for_price_model": False,
        }
    eligible_semantics = {
        "exact_total",
        "total_with_displayed_unit",
        "explicit_unit_tuple",
    }
    if price_semantics not in eligible_semantics:
        return {
            "price_quality": "unresolved",
            "price_outlier_reason": "unclear_price_semantics",
            "eligible_for_price_model": False,
        }
    return {
        "price_quality": "valid",
        "price_outlier_reason": None,
        "eligible_for_price_model": True,
    }


def classify_avm_eligibility(
    *,
    base_eligibility: str | None,
    coordinate_quality_label: str | None,
    price_quality_label: str | None,
    price_outlier_reason: str | None,
    eligible_for_price_model: bool,
) -> dict[str, str | None]:
    """Apply the final fail-closed Clean/Proxy/Quarantine gate.

    ``base_eligibility`` describes listing/unit semantics only.  It is not
    sufficient for Clean: a Clean row must also have a valid coordinate and a
    usable target.  Missing or unclear targets remain retained as Proxy, while
    invalid coordinates and semantic/outlier failures are Quarantine.
    """

    base = str(base_eligibility or "quarantine").casefold()
    coordinate = str(coordinate_quality_label or "missing").casefold()
    price_quality_value = str(price_quality_label or "unresolved").casefold()

    if coordinate != "valid":
        return {
            "eligibility": "quarantine",
            "eligibility_reason": "coordinate_not_valid",
        }
    if base == "quarantine":
        return {
            "eligibility": "quarantine",
            "eligibility_reason": "listing_semantics_quarantined",
        }
    if price_quality_value in {"misparsed", "suspicious", "invalid"}:
        return {
            "eligibility": "quarantine",
            "eligibility_reason": price_outlier_reason or "price_quality_failure",
        }
    if base == "proxy":
        return {
            "eligibility": "proxy",
            "eligibility_reason": "listing_semantics_proxy",
        }
    if not eligible_for_price_model:
        return {
            "eligibility": "proxy",
            "eligibility_reason": price_outlier_reason or "target_not_model_ready",
        }
    return {"eligibility": "clean", "eligibility_reason": None}


def redact_text(value: str | None, limit: int = 800) -> str | None:
    """Keep audit fragments readable while excluding contact details."""

    if not value:
        return None
    cleaned = _PHONE_RE.sub("[CONTACT REDACTED]", value)
    cleaned = _EMAIL_RE.sub("[CONTACT REDACTED]", cleaned)
    return " ".join(cleaned.split())[:limit] or None


def description_fragment(description: str | None) -> str | None:
    """Return a short price/area evidence fragment for an outlier table."""

    if not description:
        return None
    text = " ".join(description.split())
    match = re.search(
        r".{0,100}(?:\d[\d,.]*\s*(?:m2|m²|tỷ|ty|triệu)|giá).{0,180}",
        text,
        re.IGNORECASE,
    )
    return redact_text(match.group(0) if match else text[:280], 500)
