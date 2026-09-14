"""Simple text comparison and rule-based listing semantic classification."""

from __future__ import annotations

import re
from collections.abc import Iterable

from avm.parsing.models import (
    AreaNormalization,
    AreaSemantics,
    ComparisonResult,
    ListingClassification,
    ListingSemanticClass,
    PriceNormalization,
    PriceSemantics,
)
from avm.parsing.normalization import fold_text, normalize_area, normalize_price

_NUMBER = r"\d+(?:[.,]\d+)?"
_PRICE_PATTERN = re.compile(
    rf"(?:từ\s+)?{_NUMBER}\s*(?:-|–|—|đến|tới)?\s*"
    rf"(?:{_NUMBER}\s*)?(?:tỷ|tỉ|triệu|tr)"
    rf"(?:\s+{_NUMBER}\s*(?:triệu|tr))?(?:\s*/\s*m\s*(?:2|²))?",
    re.IGNORECASE,
)
_AREA_PATTERN = re.compile(
    rf"{_NUMBER}\s*(?:-|–|—|đến|tới)?\s*(?:{_NUMBER}\s*)?m\s*(?:2|²)",
    re.IGNORECASE,
)
_BEDROOM_PATTERN = re.compile(
    r"\b(\d{1,2})\s*(?:phòng\s*ngủ|pn|bed(?:room)?s?)\b", re.IGNORECASE
)

_MULTI_KEYWORDS = (
    "quy can",
    "bang hang",
    "danh sach can",
    "ngoai ra con",
    "nhieu can",
    "cac can",
)
_PROJECT_KEYWORDS = (
    "chu dau tu",
    "mo ban",
    "booking",
    "gio hang du an",
    "bang gia chu dau tu",
)


def compare_price_with_text(
    structured: PriceNormalization, text: str
) -> ComparisonResult:
    """Compare normalized structured price with simple title/body mentions."""

    mentions = _unique_prices(
        normalize_price(raw) for raw in extract_price_mentions(text)
    )
    if not mentions:
        return ComparisonResult.NOT_MENTIONED
    if len(mentions) > 1:
        return ComparisonResult.MULTIPLE_VALUES
    return (
        ComparisonResult.MATCH
        if _prices_equal(structured, mentions[0])
        else ComparisonResult.CONFLICT
    )


def compare_area_with_text(
    structured: AreaNormalization, text: str
) -> ComparisonResult:
    """Compare normalized structured area with simple title/body mentions."""

    mentions = _unique_areas(normalize_area(raw) for raw in extract_area_mentions(text))
    if not mentions:
        return ComparisonResult.NOT_MENTIONED
    if len(mentions) > 1:
        return ComparisonResult.MULTIPLE_VALUES
    return (
        ComparisonResult.MATCH
        if _areas_equal(structured, mentions[0])
        else ComparisonResult.CONFLICT
    )


def compare_bedrooms_with_text(
    structured: int | None, text: str
) -> ComparisonResult:
    """Compare structured bedroom count with explicit free-text counts."""

    mentions = extract_bedroom_mentions(text)
    if not mentions:
        return ComparisonResult.NOT_MENTIONED
    if len(mentions) > 1:
        return ComparisonResult.MULTIPLE_VALUES
    return (
        ComparisonResult.MATCH
        if structured is not None and structured == mentions[0]
        else ComparisonResult.CONFLICT
    )


def extract_price_mentions(text: str) -> tuple[str, ...]:
    """Return unique price snippets without interpreting focal-unit ownership."""

    return tuple(
        dict.fromkeys(match.group(0) for match in _PRICE_PATTERN.finditer(text))
    )


def extract_area_mentions(text: str) -> tuple[str, ...]:
    """Return unique area snippets without assigning them to an offer."""

    return tuple(
        dict.fromkeys(match.group(0) for match in _AREA_PATTERN.finditer(text))
    )


def extract_bedroom_mentions(text: str) -> tuple[int, ...]:
    """Return distinct explicit bedroom counts from title/description text."""

    return tuple(
        sorted({int(match.group(1)) for match in _BEDROOM_PATTERN.finditer(text)})
    )


def classify_listing(
    *,
    price: PriceNormalization,
    area: AreaNormalization,
    bedrooms: int | None,
    text: str,
    price_text_audit: ComparisonResult,
    area_text_audit: ComparisonResult,
    bedroom_text_audit: ComparisonResult,
) -> ListingClassification:
    """Apply conservative, inspectable rules to listing semantics."""

    del bedrooms
    folded = fold_text(text)
    multi_keywords = tuple(word for word in _MULTI_KEYWORDS if word in folded)
    project_keywords = tuple(word for word in _PROJECT_KEYWORDS if word in folded)
    multiple_fields = tuple(
        name
        for name, result in (
            ("price", price_text_audit),
            ("area", area_text_audit),
            ("bedroom", bedroom_text_audit),
        )
        if result is ComparisonResult.MULTIPLE_VALUES
    )
    conflicts = tuple(
        name
        for name, result in (
            ("price", price_text_audit),
            ("area", area_text_audit),
            ("bedroom", bedroom_text_audit),
        )
        if result is ComparisonResult.CONFLICT
    )

    if len(multiple_fields) >= 2 or (multi_keywords and multiple_fields):
        reasons = tuple(f"multiple_{name}_mentions" for name in multiple_fields)
        reasons += tuple(f"keyword_{word.replace(' ', '_')}" for word in multi_keywords)
        return ListingClassification(ListingSemanticClass.MULTI_UNIT, 0.95, reasons)
    if project_keywords and (
        price.semantics in {PriceSemantics.FROM_PRICE, PriceSemantics.PRICE_RANGE}
        or multiple_fields
    ):
        reasons = tuple(
            f"project_keyword_{word.replace(' ', '_')}" for word in project_keywords
        )
        return ListingClassification(ListingSemanticClass.PROJECT_AD, 0.85, reasons)
    if (
        price.semantics in {PriceSemantics.EXACT_TOTAL, PriceSemantics.UNIT_PRICE}
        and area.semantics is AreaSemantics.EXACT
        and not multiple_fields
        and not conflicts
        and not multi_keywords
        and not project_keywords
    ):
        return ListingClassification(
            ListingSemanticClass.SINGLE_UNIT,
            0.85,
            ("one_exact_area", "one_compatible_price"),
        )

    reasons = tuple(f"weak_keyword_{word.replace(' ', '_')}" for word in multi_keywords)
    reasons += tuple(f"conflict_{name}" for name in conflicts)
    if not reasons:
        reasons = ("insufficient_strong_evidence",)
    return ListingClassification(ListingSemanticClass.UNCERTAIN, 0.4, reasons)


def parser_failure_reasons(
    *,
    title: str | None,
    description: str | None,
    price: PriceNormalization,
    area: AreaNormalization,
    bedrooms: int | None,
    bathrooms: int | None,
    project: str | None,
    classification: ListingClassification,
    price_text_audit: ComparisonResult,
    area_text_audit: ComparisonResult,
    bedroom_text_audit: ComparisonResult,
) -> tuple[str, ...]:
    """Return deterministic quality flags used by aggregate reports."""

    reasons: list[str] = []
    for missing, name in (
        (not title, "missing_title"),
        (not description, "missing_description"),
        (bedrooms is None, "missing_bedrooms"),
        (bathrooms is None, "missing_bathrooms"),
        (not project, "missing_project"),
    ):
        if missing:
            reasons.append(name)
    if price.semantics is not PriceSemantics.EXACT_TOTAL:
        reasons.append(f"price_{price.semantics.value.lower()}")
    elif price.value_vnd is not None and not (
        200_000_000 <= price.value_vnd <= 500_000_000_000
    ):
        reasons.append("implausible_exact_total_price")
    if area.semantics is not AreaSemantics.EXACT:
        reasons.append(f"area_{area.semantics.value.lower()}")
    elif area.value_m2 is not None and not 10 <= area.value_m2 <= 500:
        reasons.append("implausible_exact_area")
    if classification.predicted_class is not ListingSemanticClass.SINGLE_UNIT:
        reasons.append(
            f"listing_{classification.predicted_class.value.lower()}"
        )
    for name, result in (
        ("price", price_text_audit),
        ("area", area_text_audit),
        ("bedroom", bedroom_text_audit),
    ):
        if result in {ComparisonResult.CONFLICT, ComparisonResult.MULTIPLE_VALUES}:
            reasons.append(f"{name}_text_{result.value.lower()}")
    return tuple(reasons)


def _unique_prices(
    mentions: Iterable[PriceNormalization],
) -> tuple[PriceNormalization, ...]:
    unique: dict[tuple[object, ...], PriceNormalization] = {}
    for item in mentions:
        key = (
            item.semantics,
            item.value_vnd,
            item.range_min_vnd,
            item.range_max_vnd,
        )
        unique.setdefault(key, item)
    return tuple(unique.values())


def _unique_areas(
    mentions: Iterable[AreaNormalization],
) -> tuple[AreaNormalization, ...]:
    unique: dict[tuple[object, ...], AreaNormalization] = {}
    for item in mentions:
        key = (item.semantics, item.value_m2, item.range_min_m2, item.range_max_m2)
        unique.setdefault(key, item)
    return tuple(unique.values())


def _prices_equal(left: PriceNormalization, right: PriceNormalization) -> bool:
    return (
        left.semantics is right.semantics
        and left.value_vnd == right.value_vnd
        and left.range_min_vnd == right.range_min_vnd
        and left.range_max_vnd == right.range_max_vnd
    )


def _areas_equal(left: AreaNormalization, right: AreaNormalization) -> bool:
    return (
        left.semantics is right.semantics
        and left.value_m2 == right.value_m2
        and left.range_min_m2 == right.range_min_m2
        and left.range_max_m2 == right.range_max_m2
    )
