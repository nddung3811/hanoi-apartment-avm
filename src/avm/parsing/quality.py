"""Scoped text comparison and rule-based listing semantic classification."""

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
from avm.parsing.normalization import (
    extract_explicit_area_pair,
    fold_text,
    normalize_area,
    normalize_price,
)

_NUMBER = r"\d+(?:[.,]\d+)?"
AREA_ABSOLUTE_TOLERANCE_M2 = 0.75
AREA_RELATIVE_TOLERANCE = 0.01
_PRICE_PATTERN = re.compile(
    rf"(?:từ[ \t]+)?{_NUMBER}[ \t]*(?:-|–|—|đến|tới)?[ \t]*"
    rf"(?:{_NUMBER}[ \t]*)?(?:tỷ|tỉ|triệu|tr)\b"
    rf"(?:[ \t]+{_NUMBER}[ \t]*(?:triệu|tr)\b)?"
    r"(?:[ \t]*/[ \t]*m[ \t]*(?:2|²))?",
    re.IGNORECASE,
)
_OBFUSCATED_PRICE_PATTERN = re.compile(
    r"\b\d{1,3}\s*[.,]?\s*x+\s*(?:tỷ|tỉ)\b", re.IGNORECASE
)
_APPROX_PRICE_PATTERN = re.compile(
    rf"\b(?:nhỉnh|hơn|trên|khoảng|tầm)\s+{_NUMBER}\s*(?:tỷ|tỉ)\b",
    re.IGNORECASE,
)
_AREA_PAIR_PATTERN = re.compile(
    rf"{_NUMBER}\s*/\s*{_NUMBER}\s*m\s*(?:2|²)\s*"
    r"\(\s*(?:tim\s*tường|thông\s*thủy|thông\s*thuỷ)\s*/\s*"
    r"(?:tim\s*tường|thông\s*thủy|thông\s*thuỷ)\s*\)",
    re.IGNORECASE,
)
_AREA_PATTERN = re.compile(
    rf"{_NUMBER}\s*(?:-|–|—|đến|tới)?\s*"
    rf"(?:{_NUMBER}\s*)?m\s*(?:2|²)",
    re.IGNORECASE,
)
_BEDROOM_PATTERN = re.compile(
    r"(?:\b(\d{1,2})[ \t]*(?:phòng[ \t]*ngủ|pn|bed(?:room)?s?)\b|"
    r"\b(?:phòng[ \t]*ngủ|pn|bed(?:room)?s?)[ \t]*:?[ \t]*(\d{1,2})\b)",
    re.IGNORECASE,
)
_BATHROOM_PATTERN = re.compile(
    r"(?:\b(\d{1,2})[ \t]*(?:phòng[ \t]*tắm|nhà[ \t]*tắm|wc|toilet)\b|"
    r"\b(?:phòng[ \t]*tắm|nhà[ \t]*tắm|wc|toilet)"
    r"[ \t]*:?[ \t]*(\d{1,2})\b)",
    re.IGNORECASE,
)
_POTENTIAL_BEDROOM_PATTERN = re.compile(
    r"\b(?:có thể cải tạo thành|có thể làm thành|có thể chuyển thành)\s*"
    r"(\d{1,2})\s*(?:phòng ngủ|pn|bed(?:room)?s?)\b|"
    r"\b(?:gần)\s*(\d{1,2})\s*(?:phòng ngủ|pn|bed(?:room)?s?)\b",
    re.IGNORECASE,
)
_NON_TARGET_PRICE_CONTEXT = (
    "vay",
    "khoan vay",
    "tra truoc",
    "thanh toan",
    "von tu co",
    "gia vay",
    "gia theo tien do",
    "thanh toan som",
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
    """Compare structured price only with target-like scoped text mentions."""

    candidates = _target_price_mentions(text)
    if not candidates:
        return ComparisonResult.NOT_MENTIONED
    if all(_price_compatible(structured, raw) for raw in candidates):
        return ComparisonResult.MATCH
    concrete = _unique_prices(
        normalize_price(raw)
        for raw in candidates
        if not _is_approximate_price(raw)
    )
    if len(concrete) > 1 or len(candidates) > 1:
        return ComparisonResult.MULTIPLE_VALUES
    return ComparisonResult.CONFLICT


def compare_area_with_text(
    structured: AreaNormalization, text: str
) -> ComparisonResult:
    """Treat a labeled gross/net pair as one apartment-area context."""

    mentions = tuple(
        _normalize_area_mention(raw) for raw in extract_area_mentions(text)
    )
    if not mentions:
        return ComparisonResult.NOT_MENTIONED
    contexts = _merge_area_contexts(mentions)
    if len(contexts) > 1:
        return ComparisonResult.MULTIPLE_VALUES
    return (
        ComparisonResult.MATCH
        if structured.value_m2 is not None
        and contexts
        and any(_areas_close(structured.value_m2, value) for value in contexts[0])
        else ComparisonResult.CONFLICT
    )


def compare_bedrooms_with_text(
    structured: int | None, text: str
) -> ComparisonResult:
    """Compare structured bedroom count with scoped explicit counts."""

    return _compare_count(structured, extract_bedroom_mentions(text))


def compare_bathrooms_with_text(
    structured: int | None, text: str
) -> ComparisonResult:
    """Compare structured bathroom count with scoped explicit counts."""

    return _compare_count(structured, extract_bathroom_mentions(text))


def detect_out_of_scope_candidate(
    *, area: AreaNormalization, text: str
) -> tuple[bool, tuple[str, ...]]:
    """Flag generic signs that a row is not a normal focal apartment resale."""

    reasons: list[str] = []
    folded = fold_text(text)
    if area.value_m2 is not None and area.value_m2 > 500:
        reasons.append("very_large_structured_area")
    if area.value_m2 is not None and area.value_m2 > 300 and any(
        marker in folded for marker in ("thuong mai", "van phong", "cafe", "spa")
    ):
        reasons.append("commercial_use_signal")
    return bool(reasons), tuple(reasons)


def extract_price_mentions(text: str) -> tuple[str, ...]:
    """Return all simple price snippets, including financial-context values."""

    return _ordered_non_overlapping_matches(
        text,
        (_OBFUSCATED_PRICE_PATTERN, _APPROX_PRICE_PATTERN, _PRICE_PATTERN),
    )


def extract_area_mentions(text: str) -> tuple[str, ...]:
    """Return labeled area pairs atomically, then other distinct areas."""

    return _ordered_non_overlapping_matches(
        text, (_AREA_PAIR_PATTERN, _AREA_PATTERN)
    )


def extract_bedroom_mentions(text: str) -> tuple[int, ...]:
    """Return distinct explicit bedroom counts from primary listing text."""

    return _count_mentions(_mask_potential_bedroom_mentions(text), _BEDROOM_PATTERN)


def extract_potential_bedrooms(text: str) -> tuple[int, ...]:
    """Return bedroom counts described as convertible or alternative layouts."""

    values = {
        int(next(group for group in match.groups() if group is not None))
        for match in _POTENTIAL_BEDROOM_PATTERN.finditer(text)
    }
    return tuple(sorted(values))


def extract_bathroom_mentions(text: str) -> tuple[int, ...]:
    """Return distinct explicit bathroom counts from primary listing text."""

    return _count_mentions(text, _BATHROOM_PATTERN)


def classify_listing(
    *,
    price: PriceNormalization,
    area: AreaNormalization,
    text: str,
    price_text_audit: ComparisonResult,
    area_text_audit: ComparisonResult,
    bedroom_text_audit: ComparisonResult,
    bathroom_text_audit: ComparisonResult,
    out_of_scope_candidate: bool = False,
    out_of_scope_reasons: tuple[str, ...] = (),
) -> ListingClassification:
    """Apply conservative rules using primary-listing text and no other region."""

    folded = fold_text(text)
    multi_keywords = tuple(word for word in _MULTI_KEYWORDS if word in folded)
    project_keywords = tuple(word for word in _PROJECT_KEYWORDS if word in folded)
    multiple_fields = tuple(
        name
        for name, result in (
            ("price", price_text_audit),
            ("area", area_text_audit),
            ("bedroom", bedroom_text_audit),
            ("bathroom", bathroom_text_audit),
        )
        if result is ComparisonResult.MULTIPLE_VALUES
    )
    conflicts = tuple(
        name
        for name, result in (
            ("price", price_text_audit),
            ("area", area_text_audit),
            ("bedroom", bedroom_text_audit),
            ("bathroom", bathroom_text_audit),
        )
        if result is ComparisonResult.CONFLICT
    )

    if out_of_scope_candidate:
        reasons = ("out_of_scope_candidate",) + out_of_scope_reasons
        return ListingClassification(ListingSemanticClass.UNCERTAIN, 0.2, reasons)

    strong_multi_unit = (
        "price" in multiple_fields and "area" in multiple_fields
    ) or (
        bool(multi_keywords)
        and len(multiple_fields) >= 2
        and "price" in multiple_fields
    )
    project_inventory = (
        "bang hang" in multi_keywords
        or "danh sach can" in multi_keywords
        or (
            "quy can" in multi_keywords
            and any(
                marker in folded
                for marker in (
                    "da dang loai hinh",
                    "loai hinh can ho",
                    "studio",
                    "penthouse",
                    "tu 1pn",
                )
            )
        )
    )
    project_shape = (
        project_keywords
        and (
            multiple_fields
            or price.semantics
            in {PriceSemantics.FROM_PRICE, PriceSemantics.PRICE_RANGE}
        )
    ) or (project_inventory and multiple_fields and "price" not in multiple_fields)

    if project_shape and not strong_multi_unit:
        reasons = tuple(
            f"project_keyword_{word.replace(' ', '_')}" for word in project_keywords
        )
        reasons += tuple(
            f"project_inventory_{word.replace(' ', '_')}"
            for word in multi_keywords
            if word in {"quy can", "bang hang", "danh sach can"}
        )
        reasons += tuple(f"multiple_{name}_mentions" for name in multiple_fields)
        return ListingClassification(ListingSemanticClass.PROJECT_AD, 0.85, reasons)

    if strong_multi_unit:
        reasons = tuple(f"multiple_{name}_mentions" for name in multiple_fields)
        reasons += tuple(f"keyword_{word.replace(' ', '_')}" for word in multi_keywords)
        return ListingClassification(ListingSemanticClass.MULTI_UNIT, 0.95, reasons)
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
    coordinate_source: str | None,
    coordinate_valid: bool,
    coordinate_hanoi_plausible: bool | None,
    classification: ListingClassification,
    price_text_audit: ComparisonResult,
    area_text_audit: ComparisonResult,
    bedroom_text_audit: ComparisonResult,
    bathroom_text_audit: ComparisonResult,
    out_of_scope_candidate: bool = False,
) -> tuple[str, ...]:
    """Return deterministic parser and semantic quality flags."""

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
    if coordinate_source is not None and not coordinate_valid:
        reasons.append("invalid_map_coordinates")
    if coordinate_hanoi_plausible is False:
        reasons.append("coordinate_outside_hanoi_plausibility")
    if out_of_scope_candidate:
        reasons.append("out_of_scope_candidate")
    if classification.predicted_class is not ListingSemanticClass.SINGLE_UNIT:
        reasons.append(f"listing_{classification.predicted_class.value.lower()}")
    for name, result in (
        ("price", price_text_audit),
        ("area", area_text_audit),
        ("bedroom", bedroom_text_audit),
        ("bathroom", bathroom_text_audit),
    ):
        if result in {ComparisonResult.CONFLICT, ComparisonResult.MULTIPLE_VALUES}:
            reasons.append(f"{name}_text_{result.value.lower()}")
    return tuple(reasons)


def _target_price_mentions(text: str) -> tuple[str, ...]:
    matches = _ordered_match_records(
        text, (_OBFUSCATED_PRICE_PATTERN, _APPROX_PRICE_PATTERN, _PRICE_PATTERN)
    )
    target: list[str] = []
    for start, end, raw in matches:
        before = fold_text(text[max(0, start - 40) : start])
        after = fold_text(text[end : min(len(text), end + 30)])
        if any(marker in before for marker in _NON_TARGET_PRICE_CONTEXT):
            continue
        before_with_mention = f"{before} {fold_text(raw)}"
        if "giam tu" in before_with_mention and "xuong" in after:
            continue
        target.append(raw)
    return tuple(dict.fromkeys(target))


def _price_compatible(structured: PriceNormalization, raw: str) -> bool:
    if structured.value_vnd is None:
        return _prices_equal(structured, normalize_price(raw))
    folded = fold_text(raw)
    obfuscated = re.search(
        r"\b(\d{1,3})\s*[.,]?\s*x+\s*(?:ty|ti)\b", folded
    )
    if obfuscated:
        prefix = int(obfuscated.group(1))
        lower = prefix * 1_000_000_000
        return lower - 10_000_000 <= structured.value_vnd < lower + 1_000_000_000
    approximate = re.search(
        rf"\b(?:nhinh|hon|tren|khoang|tam)\s+({_NUMBER})\s*(?:ty|ti)\b",
        folded,
    )
    if approximate:
        lower = float(approximate.group(1).replace(",", ".")) * 1_000_000_000
        return lower <= structured.value_vnd < lower + 1_000_000_000
    return _prices_equal(structured, normalize_price(raw))


def _is_approximate_price(raw: str) -> bool:
    folded = fold_text(raw)
    return bool(re.search(r"\bx+\s*(?:ty|ti)\b", folded)) or any(
        folded.startswith(prefix)
        for prefix in ("nhinh ", "hon ", "tren ", "khoang ", "tam ")
    )


def price_compatibility_reasons(
    structured: PriceNormalization, text: str
) -> tuple[str, ...]:
    """Record why scoped text was accepted as compatible with structured price."""

    reasons: list[str] = []
    for raw in _target_price_mentions(text):
        if not _price_compatible(structured, raw):
            continue
        folded = fold_text(raw)
        if re.search(r"\bx+\s*(?:ty|ti)\b", folded):
            reasons.append("obfuscated_price_compatible")
        elif re.search(
            rf"\b(?:nhinh|hon|tren|khoang|tam)\s+{_NUMBER}\s*(?:ty|ti)\b",
            folded,
        ):
            reasons.append("approximate_price_compatible")
        else:
            reasons.append("exact_price_compatible")
    return tuple(dict.fromkeys(reasons))


def _normalize_area_mention(raw: str) -> AreaNormalization:
    return extract_explicit_area_pair(raw) or normalize_area(raw)


def _merge_area_contexts(
    mentions: tuple[AreaNormalization, ...],
) -> list[set[float]]:
    contexts: list[set[float]] = []
    for mention in mentions:
        values = {
            value
            for value in (mention.value_m2, mention.gross_m2, mention.net_m2)
            if value is not None
        }
        overlapping = [
            context
            for context in contexts
            if context & values
            or any(
                _areas_close(left, right)
                for left in context
                for right in values
            )
        ]
        if not overlapping:
            contexts.append(values)
            continue
        merged = values.copy()
        for context in overlapping:
            merged.update(context)
            contexts.remove(context)
        contexts.append(merged)
    return contexts


def _compare_count(
    structured: int | None, mentions: tuple[int, ...]
) -> ComparisonResult:
    if not mentions:
        return ComparisonResult.NOT_MENTIONED
    if len(mentions) > 1:
        return ComparisonResult.MULTIPLE_VALUES
    return (
        ComparisonResult.MATCH
        if structured is not None and structured == mentions[0]
        else ComparisonResult.CONFLICT
    )


def _count_mentions(text: str, pattern: re.Pattern[str]) -> tuple[int, ...]:
    values = {
        int(next(group for group in match.groups() if group is not None))
        for match in pattern.finditer(text)
    }
    return tuple(sorted(values))


def _mask_potential_bedroom_mentions(text: str) -> str:
    return _POTENTIAL_BEDROOM_PATTERN.sub(
        lambda match: " " * (match.end() - match.start()), text
    )


def _areas_close(left: float, right: float) -> bool:
    difference = abs(left - right)
    scale = max(abs(left), abs(right), 1.0)
    return (
        difference <= AREA_ABSOLUTE_TOLERANCE_M2
        and difference / scale <= AREA_RELATIVE_TOLERANCE
    )


def _ordered_non_overlapping_matches(
    text: str, patterns: tuple[re.Pattern[str], ...]
) -> tuple[str, ...]:
    return tuple(raw for _start, _end, raw in _ordered_match_records(text, patterns))


def _ordered_match_records(
    text: str, patterns: tuple[re.Pattern[str], ...]
) -> tuple[tuple[int, int, str], ...]:
    records: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            span = match.span()
            if any(span[0] < end and start < span[1] for start, end in occupied):
                continue
            occupied.append(span)
            records.append((span[0], span[1], match.group(0)))
    records.sort(key=lambda item: item[0])
    unique: dict[str, tuple[int, int, str]] = {}
    for record in records:
        unique.setdefault(record[2], record)
    return tuple(unique.values())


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


def _prices_equal(left: PriceNormalization, right: PriceNormalization) -> bool:
    return (
        left.semantics is right.semantics
        and left.value_vnd == right.value_vnd
        and left.range_min_vnd == right.range_min_vnd
        and left.range_max_vnd == right.range_max_vnd
    )
