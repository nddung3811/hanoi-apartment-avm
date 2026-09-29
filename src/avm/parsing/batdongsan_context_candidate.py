"""Experimental, conservative context triage for Batdongsan listing semantics.

This module returns *candidates*, not production labels. It deliberately does
not split listings or generate apartment-level unit tuples.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

CANDIDATE_VERSION = "batdongsan-context-candidate-v0.4.0"
AREA_ABSOLUTE_TOLERANCE_M2 = 0.75
AREA_RELATIVE_TOLERANCE = 0.0075
PRICE_RELATIVE_TOLERANCE = 0.005

_NUMBER = r"\d+(?:[.,]\d+)?"
_AREA_RE = re.compile(rf"(?<!\w)({_NUMBER})\s*m\s*(?:2|²)\b")
_AREA_BASIS_PAIR_RE = re.compile(
    rf"({_NUMBER})\s*/\s*({_NUMBER})\s*m\s*(?:2|²)\b"
)
_ADJACENT_AREA_BASIS_PAIR_RE = re.compile(
    rf"(?P<first>{_NUMBER})\s*m\s*(?:2|²)\s*\(\s*"
    rf"(?:dien tich\s*)?(?:thong thuy|tim tuong)\s*"
    rf"(?P<second>{_NUMBER})\s*m\s*(?:2|²)\s*\)"
)
_LABELED_AREA_RE = re.compile(
    rf"(?:(?P<label_before>tim tuong|thong thuy)\s*(?:la|:)?\s*"
    rf"(?P<num_before>{_NUMBER})\s*m\s*(?:2|²)|"
    rf"(?P<num_after>{_NUMBER})\s*m\s*(?:2|²)\s*"
    rf"(?:\(\s*)?(?P<label_after>tim tuong|thong thuy))"
)
_BEDROOM_RE = re.compile(r"(?<!\w)(studio|\d+\s*pn(?:\s*\+\s*\d+)?)\b")
_PRICE_RE = re.compile(rf"(?<!\w)({_NUMBER})\s*(?:ty|ti)\b")
_LAYOUT = r"(?:studio|\d+\s*pn(?:\s*\+\s*\d+)?)"
_TUPLE_AREA_LAYOUT_PRICE_RE = re.compile(
    rf"(?P<area>{_NUMBER})\s*m\s*(?:2|\u00b2)\s*[,;|/-]?\s*"
    rf"(?P<layout>{_LAYOUT})\s*[,;|/-]?\s*"
    rf"(?:gia(?:\s+ban)?\s*[:=-]?\s*)?"
    rf"(?P<price>{_NUMBER})\s*(?:ty|ti)\b"
)
_TUPLE_LAYOUT_AREA_PRICE_RE = re.compile(
    rf"(?P<layout>{_LAYOUT})\s*[,;|/-]?\s*"
    rf"(?P<area>{_NUMBER})\s*m\s*(?:2|\u00b2)\s*[,;|/-]?\s*"
    rf"(?:gia(?:\s+ban)?\s*[:=-]?\s*)?"
    rf"(?P<price>{_NUMBER})\s*(?:ty|ti)\b"
)
_UNIT_CODE_RE = re.compile(
    r"\b(?:[a-z]{1,4}\d{1,3}[a-z]?(?:[-/.]\d{1,4}){1,2}|"
    r"ch\s*[-/.]?\s*\d{3,5})\b"
)
_LABELED_UNIT_CODE_RE = re.compile(
    r"\b(?:ma can(?: ho)?|can so)\s*[:#-]?\s*"
    r"(?P<code>[a-z0-9][a-z0-9./-]{1,14})\b"
)

_INVENTORY_TERMS = (
    "quy can",
    "gio hang",
    "cac can",
    "nhieu can",
    "bang hang",
    "danh sach can",
    "inventory",
)
_PROJECT_LAUNCH_TERMS = ("mo ban", "ra mat")
_PROJECT_WIDE_TERMS = (
    "toan du an",
    "quy mo du an",
    "tong so can",
    "mat bang tong the",
    "mat bang cac loai can",
    "gioi thieu du an",
    "dien tich da dang",
    "da dang loai hinh",
    "project-wide",
)
_FOCAL_TERMS = (
    "ma can",
    "can so",
    "can so.",
    "ban can nay",
    "can ho nay",
    "can duy nhat",
    "chinh chu ban can",
    "can ho chinh chu",
    "can tang",
)
_SINGULAR_SALE_TITLE_RE = re.compile(
    r"\b(?:ban gap|ban|can ban|chinh chu ban)\s+(?:gap\s+)?can\b"
)
_POTENTIAL_LAYOUT_RE = re.compile(
    r"(?:co the\s+(?:cai tao|lam|chuyen)|"
    r"(?:cai tao|lam|chuyen)\s+(?:lai\s+)?)\s*thanh\s*"
    r"(?P<layout>\d+\s*pn(?:\s*\+\s*\d+)?)"
)
_FLEX_LAYOUT_RE = re.compile(r"\b1\s*pn\s*\+\s*1\b")
_PRICE_CUE_BEFORE_RE = re.compile(
    r"(?:thanh toan(?: truoc)?|dat coc|tra truoc|von tu co|khoan vay|"
    r"vay ngan hang|giam(?: gia)?|cat lo|tu|tham khao|gia thi truong|"
    r"so sanh|tuong tu|gia cho thue|cho thue)\b[^.;!?]{0,24}$"
)
_PRICE_CUE_AFTER_RE = re.compile(
    r"^\s*(?:\(\s*)?(?:tts|thanh toan|tien do|vay ngan hang|"
    r"tra truoc|dat coc|moi thang|/thang|/dem|/nam)\b"
)
_PAYMENT_PRICE_CUE_RE = re.compile(
    r"(?:phuong an thanh toan|thanh toan|gia vay|vay ngan hang|"
    r"von ban dau|von tu co|dat coc|tra truoc|chiet khau|giam gia|cat lo|"
    r"\btts\b)"
)
_RENTAL_PRICE_CUE_RE = re.compile(
    r"(?:cho thue|gia thue|doanh thu|thu nhap|loi nhuan|"
    r"khai thac cho thue|dong tien cho thue)"
)
_PRICE_RANGE_RE = re.compile(
    rf"\b(?:tu\s+)?(?P<first>{_NUMBER})\s*(?:ty|ti)?\s*"
    rf"(?:-|den|toi)\s*(?P<second>{_NUMBER})\s*(?:ty|ti)\b"
)
_MILLION_SUFFIX_RE = re.compile(r"^\s+\d+(?:[.,]\d+)?\s*trieu\b")
_AREA_RANGE_RE = re.compile(
    rf"(?P<first>{_NUMBER})\s*(?:[-\u2013]|den|toi)\s*"
    rf"(?P<second>{_NUMBER})\s*m\s*(?:2|²)"
)


def _fold(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _positive_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        number = float(str(value).replace(",", ".").strip())
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _record_evidence_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return " ".join(
            f"{key} {item}"
            for key, item in sorted(
                value.items(), key=lambda pair: str(pair[0])
            )
        )
    if isinstance(value, list | tuple | set | frozenset):
        parts = [_record_evidence_text(item) for item in value]
        return " ".join(sorted(parts))
    return "" if value is None else str(value)


def _distinct_matches(pattern: re.Pattern[str], text: str) -> set[str]:
    values: set[str] = set()
    for match in pattern.finditer(text):
        values.add(match.group(1).replace(",", "."))
    return values


def _price_context_reason(
    start: int, end: int, text: str
) -> str | None:
    """Classify nearby non-target amounts without treating them as unit prices."""
    boundary = max(
        text.rfind(mark, 0, start) for mark in (";", ".", "!", "?", "\n")
    )
    clause_start = boundary + 1
    prefix = text[max(clause_start, start - 72) : start]
    suffix = text[end : min(len(text), end + 28)]
    context = prefix + " " + suffix

    if _PAYMENT_PRICE_CUE_RE.search(context):
        return "payment_schedule_or_finance_price_excluded"
    if _RENTAL_PRICE_CUE_RE.search(context):
        return "rental_or_yield_amount_excluded"
    if _PRICE_CUE_BEFORE_RE.search(prefix) or _PRICE_CUE_AFTER_RE.search(suffix):
        return "non_target_price_mentions_excluded"
    return None


def _price_is_contextual(match: re.Match[str], text: str) -> bool:
    return _price_context_reason(match.start(), match.end(), text) is not None


def _explicit_unit_tuple_signatures(text: str) -> set[tuple[str, str, str]]:
    """Find only locally linked area/layout/total-price tuples.

    This is evidence for candidate classification, not tuple extraction. A
    payment-stage amount is not allowed to create another tuple.
    """
    signatures: set[tuple[str, str, str]] = set()
    patterns = (_TUPLE_AREA_LAYOUT_PRICE_RE, _TUPLE_LAYOUT_AREA_PRICE_RE)
    for pattern in patterns:
        for match in pattern.finditer(text):
            price_start = match.start("price")
            price_end = match.end("price")
            if _price_context_reason(price_start, price_end, text):
                continue
            area = float(match.group("area").replace(",", "."))
            price = float(match.group("price").replace(",", "."))
            layout = re.sub(r"\s+", "", match.group("layout"))
            signatures.add((f"{area:g}", layout, f"{price:g}"))
    return signatures


def _unit_identifiers(text: str) -> set[str]:
    identifiers = {
        re.sub(r"\s+", "", match.group()).strip("-./")
        for match in _UNIT_CODE_RE.finditer(text)
    }
    identifiers.update(
        re.sub(r"\s+", "", match.group("code")).strip("-./")
        for match in _LABELED_UNIT_CODE_RE.finditer(text)
    )
    return identifiers


def _is_compound_billion_million(
    match: re.Match[str], text: str
) -> bool:
    """A following million component belongs to this billion amount."""
    return bool(_MILLION_SUFFIX_RE.match(text[match.end() :]))


def _area_context(text: str) -> tuple[set[str], set[str]]:
    """Return independent area mentions and the reasons for local suppression."""
    mentions = list(_AREA_RE.finditer(text))
    excluded_spans: list[tuple[int, int]] = []
    suppressed: set[str] = set()

    for match in _ADJACENT_AREA_BASIS_PAIR_RE.finditer(text):
        excluded_spans.append(match.span())
        suppressed.add("area_basis_pair_gross_net")

    labeled_mentions = [
        (match, match.group("label_before") or match.group("label_after"))
        for match in _LABELED_AREA_RE.finditer(text)
    ]
    paired_labeled_spans: set[tuple[int, int]] = set()
    for index, (first, first_label) in enumerate(labeled_mentions):
        for second, second_label in labeled_mentions[index + 1 :]:
            if second.start() - first.end() > 80:
                break
            if first_label != second_label:
                paired_labeled_spans.add(first.span())
                paired_labeled_spans.add(second.span())
    if paired_labeled_spans:
        excluded_spans.extend(sorted(paired_labeled_spans))
        suppressed.add("area_basis_pair_gross_net")

    for match in _AREA_BASIS_PAIR_RE.finditer(text):
        local_context = text[
            max(0, match.start() - 48) : min(len(text), match.end() + 48)
        ]
        if "tim tuong" in local_context and "thong thuy" in local_context:
            excluded_spans.append(match.span())
            suppressed.add("area_basis_pair_gross_net")

    for match in _AREA_RANGE_RE.finditer(text):
        excluded_spans.append(match.span())
        suppressed.add("area_range_endpoints_not_independent_units")

    independent = {
        match.group(1).replace(",", ".")
        for match in mentions
        if not any(
            start <= match.start() and match.end() <= end
            for start, end in excluded_spans
        )
    }
    return independent, suppressed


def _cluster_numeric_values(
    values: set[float], *, absolute_tolerance: float, relative_tolerance: float
) -> tuple[set[float], bool]:
    """Merge values only when every pair in a cluster meets both tolerances.

    For area mentions both the absolute and relative limits must hold.
    Price mentions use only a relative limit.
    """
    valid_values = {
        value for value in values if math.isfinite(value) and value > 0
    }
    clusters: list[list[float]] = []
    for value in sorted(valid_values):
        for cluster in clusters:
            if all(
                abs(value - other) <= absolute_tolerance
                and abs(value - other) / min(value, other) <= relative_tolerance
                for other in cluster
            ):
                cluster.append(value)
                break
        else:
            clusters.append([value])
    representatives = {cluster[0] for cluster in clusters}
    return representatives, len(representatives) < len(valid_values)


def classify_context_candidate(record: Mapping[str, Any]) -> dict[str, Any]:
    """Classify one record conservatively without synthesizing unit tuples.

    Expected inputs are title, description, structured asking_price_vnd,
    area_m2, bedrooms, multi_unit_listing, and multi_unit_evidence. Missing or
    malformed values are treated as unavailable.
    """

    if not isinstance(record, Mapping):
        record = {}
    title = record.get("title") if isinstance(record.get("title"), str) else ""
    description = (
        record.get("description") if isinstance(record.get("description"), str) else ""
    )
    evidence_text = _record_evidence_text(record.get("multi_unit_evidence"))
    text = _fold(" ".join((title, description, evidence_text)))

    reason_codes: set[str] = set()
    suppressed: set[str] = set()

    area_values, area_suppressed = _area_context(text)
    suppressed.update(area_suppressed)
    structured_area = _positive_number(record.get("area_m2"))
    if structured_area is not None:
        area_values.add(f"{structured_area:g}")
    area_values, rounded_areas_merged = _cluster_numeric_values(
        {float(value) for value in area_values},
        absolute_tolerance=AREA_ABSOLUTE_TOLERANCE_M2,
        relative_tolerance=AREA_RELATIVE_TOLERANCE,
    )
    if rounded_areas_merged:
        suppressed.add("rounded_area_mentions_merged")

    potential_layouts = list(_POTENTIAL_LAYOUT_RE.finditer(text))
    bedroom_mentions = list(_BEDROOM_RE.finditer(text))
    bedroom_values = {
        match.group(1).replace(" ", "")
        for match in bedroom_mentions
        if not any(
            potential.start("layout") <= match.start()
            and match.end() <= potential.end("layout")
            for potential in potential_layouts
        )
    }
    price_matches = list(_PRICE_RE.finditer(text))
    price_range_spans = [match.span() for match in _PRICE_RANGE_RE.finditer(text)]
    contextual_price_reasons = {
        match.start(): _price_context_reason(match.start(), match.end(), text)
        for match in price_matches
    }
    range_prices = [
        match
        for match in price_matches
        if any(
            start <= match.start() and match.end() <= end
            for start, end in price_range_spans
        )
    ]
    contextual_prices = [
        match
        for match in price_matches
        if contextual_price_reasons[match.start()]
        and match not in range_prices
    ]
    compound_prices = [
        match
        for match in price_matches
        if _is_compound_billion_million(match, text)
        and match not in range_prices
    ]
    excluded_prices = contextual_prices + compound_prices + range_prices
    price_values = {
        float(match.group(1).replace(",", "."))
        for match in price_matches
        if match not in excluded_prices
    }
    structured_price = _positive_number(record.get("asking_price_vnd"))
    if structured_price is not None:
        price_values.add(structured_price / 1_000_000_000)
    price_values, rounded_prices_merged = _cluster_numeric_values(
        price_values,
        absolute_tolerance=float("inf"),
        relative_tolerance=PRICE_RELATIVE_TOLERANCE,
    )
    if rounded_prices_merged:
        suppressed.add("rounded_price_mentions_merged")
    if excluded_prices:
        suppressed.add("non_target_price_mentions_excluded")
    if any(
        contextual_price_reasons[match.start()]
        == "payment_schedule_or_finance_price_excluded"
        for match in contextual_prices
    ):
        suppressed.add("payment_schedule_or_finance_prices_excluded")
    if any(
        contextual_price_reasons[match.start()] == "rental_or_yield_amount_excluded"
        for match in contextual_prices
    ):
        suppressed.add("rental_or_yield_amounts_excluded")
    if range_prices:
        suppressed.add("price_range_endpoints_not_independent_units")
    if compound_prices:
        suppressed.add("compound_billion_million_amount")

    if _FLEX_LAYOUT_RE.search(text):
        bedroom_values.discard("1 pn+1")
        bedroom_values.discard("1pn+1")
        suppressed.add("flexible_1pn_plus_1_layout")
    if potential_layouts:
        suppressed.add("potential_layout_not_current_configuration")

    inventory_terms = [term for term in _INVENTORY_TERMS if term in text]
    has_project_reference = "du an" in text
    has_launch_wording = any(term in text for term in _PROJECT_LAUNCH_TERMS)
    broad_layout_inventory = bool(inventory_terms) and (
        len(bedroom_values) > 1
        or len(area_values) > 1
        or bool(_AREA_RANGE_RE.search(text))
    )
    project_copy = any(term in text for term in _PROJECT_WIDE_TERMS) or (
        has_launch_wording
        and (has_project_reference or broad_layout_inventory)
    )
    title_sale_cue = bool(_SINGULAR_SALE_TITLE_RE.search(_fold(title)))
    focal_cue = any(term in text for term in _FOCAL_TERMS) or (
        title_sale_cue and not project_copy and not inventory_terms
    )
    linked_unit_tuples = _explicit_unit_tuple_signatures(text)
    unit_identifiers = _unit_identifiers(text)
    tuple_layout_areas = {(area, layout) for area, layout, _ in linked_unit_tuples}
    multiple_linked_unit_tuples = (
        len(linked_unit_tuples) >= 2 and len(tuple_layout_areas) >= 2
    )
    explicit_unit_reference = bool(unit_identifiers) or any(
        term in text for term in ("ma can", "can so", "can duy nhat")
    )

    if inventory_terms:
        reason_codes.add("generic_inventory_language")
    if focal_cue:
        reason_codes.add("explicit_focal_unit_cue")
    if project_copy and not explicit_unit_reference:
        reason_codes.add("project_wide_or_launch_copy")
    if len(area_values) > 1:
        reason_codes.add("multiple_unconfounded_areas")
    if len(bedroom_values) > 1:
        reason_codes.add("multiple_current_bedroom_configurations")
    if len(price_values) > 1:
        reason_codes.add("multiple_unconfounded_prices")
    if multiple_linked_unit_tuples:
        reason_codes.add("multiple_explicitly_linked_unit_tuples")
    if unit_identifiers:
        reason_codes.add("explicit_unit_identifier_present")

    independent_dimensions = sum(
        (
            len(area_values) > 1,
            len(bedroom_values) > 1,
            len(price_values) > 1,
        )
    )
    has_target_pair = structured_price is not None and structured_area is not None

    if multiple_linked_unit_tuples and inventory_terms:
        semantics = "multi_unit_candidate"
    elif (
        has_target_pair
        and len(unit_identifiers) == 1
        and len(area_values) == 1
        and len(price_values) == 1
        and not multiple_linked_unit_tuples
    ):
        semantics = "single_unit_candidate"
        reason_codes.add("explicit_unit_identifier_supports_focal_unit")
        if project_copy or inventory_terms:
            suppressed.add("project_or_inventory_copy_not_unit_plurality")
    elif project_copy and not explicit_unit_reference:
        semantics = "project_ad_candidate"
    elif (
        has_target_pair
        and not inventory_terms
        and not project_copy
        and independent_dimensions == 0
        and (focal_cue or bool(suppressed))
    ):
        semantics = "single_unit_candidate"
        reason_codes.add(
            "structured_target_with_focal_cue"
            if focal_cue
            else "structured_target_plurality_context_explained"
        )
    else:
        semantics = "still_uncertain"
        if not has_target_pair:
            reason_codes.add("missing_or_invalid_structured_price_or_area")
        if inventory_terms and not multiple_linked_unit_tuples:
            reason_codes.add("inventory_wording_without_linked_unit_evidence")
        if not focal_cue and has_target_pair and not suppressed:
            reason_codes.add("no_sufficient_focal_unit_cue")

    return {
        "candidate_version": CANDIDATE_VERSION,
        "candidate_semantics": semantics,
        "reason_codes": sorted(reason_codes),
        "suppressed_parser_evidence": sorted(suppressed),
        "evidence_counts": {
            "independent_area_values": len(area_values),
            "independent_price_values": len(price_values),
            "current_bedroom_configurations": len(bedroom_values),
            "explicit_unit_identifiers": len(unit_identifiers),
            "linked_unit_tuples": len(linked_unit_tuples),
        },
        "unit_tuples": [],
    }
