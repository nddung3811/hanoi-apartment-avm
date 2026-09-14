"""Conservative normalization of Vietnamese listing values."""

from __future__ import annotations

import re
import unicodedata

from avm.parsing.models import (
    AreaBasis,
    AreaNormalization,
    AreaSemantics,
    PriceNormalization,
    PriceSemantics,
)

_NUMBER = r"\d+(?:[.,]\d+)?"
_PRICE_UNIT = r"(?:tỷ|tỉ|triệu|tr|đ|đồng|vnd)"
_SPACE = re.compile(r"\s+")


def normalize_price(raw: str | None) -> PriceNormalization:
    """Normalize one displayed price without forcing it into one meaning."""

    text = _clean(raw)
    if not text:
        return PriceNormalization(None, PriceSemantics.MISSING)
    if _contains_any(text, ("thỏa thuận", "thoả thuận", "thương lượng", "liên hệ")):
        return PriceNormalization(None, PriceSemantics.NEGOTIABLE)

    range_match = re.search(
        rf"({_NUMBER})\s*(?:-|–|—|đến|tới)\s*({_NUMBER})\s*({_PRICE_UNIT})",
        text,
    )
    if range_match:
        low = _scaled_price(range_match.group(1), range_match.group(3))
        high = _scaled_price(range_match.group(2), range_match.group(3))
        if low is not None and high is not None:
            low, high = sorted((low, high))
            return PriceNormalization(
                None,
                PriceSemantics.PRICE_RANGE,
                range_min_vnd=low,
                range_max_vnd=high,
            )

    is_from = bool(re.search(r"\b(?:từ|chỉ từ|giá từ)\b", text))
    is_unit = bool(
        re.search(r"(?:/|mỗi)\s*m(?:2|²)|m(?:2|²)\s*/", text)
    )
    value = _first_price_value(text)
    if value is None:
        return PriceNormalization(None, PriceSemantics.AMBIGUOUS)
    if is_from:
        return PriceNormalization(value, PriceSemantics.FROM_PRICE)
    if is_unit:
        return PriceNormalization(value, PriceSemantics.UNIT_PRICE)
    return PriceNormalization(value, PriceSemantics.EXACT_TOTAL)


def normalize_area(raw: str | None) -> AreaNormalization:
    """Normalize square-metre text and preserve ranges and unknown basis."""

    text = _clean(raw)
    if not text:
        return AreaNormalization(None, AreaSemantics.MISSING)
    range_match = re.search(
        rf"({_NUMBER})\s*(?:-|–|—|đến|tới)\s*({_NUMBER})\s*m\s*(?:2|²)\b",
        text,
    )
    if range_match:
        low, high = sorted(
            (
                _decimal_number(range_match.group(1)),
                _decimal_number(range_match.group(2)),
            )
        )
        return AreaNormalization(
            None,
            AreaSemantics.RANGE,
            range_min_m2=low,
            range_max_m2=high,
        )
    exact_match = re.search(rf"({_NUMBER})\s*m\s*(?:2|²)\b", text)
    if exact_match:
        return AreaNormalization(
            _decimal_number(exact_match.group(1)),
            AreaSemantics.EXACT,
            basis=_area_basis(text),
        )
    return AreaNormalization(None, AreaSemantics.AMBIGUOUS)


def normalize_count(raw: str | None) -> int | None:
    """Return a small non-negative integer count when explicitly present."""

    text = _clean(raw)
    if not text:
        return None
    match = re.search(r"\b(\d{1,2})\b", text)
    if not match:
        return None
    value = int(match.group(1))
    return value if value <= 20 else None


def fold_text(value: str | None) -> str:
    """Lowercase and remove accents for conservative keyword matching."""

    normalized = unicodedata.normalize("NFKD", _clean(value))
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _first_price_value(text: str) -> int | None:
    billion = re.search(rf"({_NUMBER})\s*(?:tỷ|tỉ)", text)
    million = re.search(rf"({_NUMBER})\s*(?:triệu|tr)\b", text)
    if billion:
        value = _decimal_number(billion.group(1)) * 1_000_000_000
        tail = text[billion.end() :]
        remainder = re.match(rf"\s*({_NUMBER})\s*(?:triệu|tr)\b", tail)
        if remainder:
            value += _decimal_number(remainder.group(1)) * 1_000_000
        return round(value)
    if million:
        return round(_decimal_number(million.group(1)) * 1_000_000)
    dong = re.search(rf"({_NUMBER})\s*(?:đ|đồng|vnd)\b", text)
    return round(_decimal_number(dong.group(1))) if dong else None


def _scaled_price(number: str, unit: str) -> int | None:
    value = _decimal_number(number)
    if unit in {"tỷ", "tỉ"}:
        return round(value * 1_000_000_000)
    if unit in {"triệu", "tr"}:
        return round(value * 1_000_000)
    return round(value)


def _decimal_number(raw: str) -> float:
    value = raw.strip()
    if "," in value and "." in value:
        decimal_separator = "," if value.rfind(",") > value.rfind(".") else "."
        thousands_separator = "." if decimal_separator == "," else ","
        value = value.replace(thousands_separator, "").replace(decimal_separator, ".")
    elif "," in value or "." in value:
        separator = "," if "," in value else "."
        left, right = value.split(separator, maxsplit=1)
        value = left + right if len(right) == 3 else left + "." + right
    return float(value)


def _area_basis(text: str) -> AreaBasis:
    if _contains_any(text, ("thông thủy", "thông thuỷ", "carpet")):
        return AreaBasis.CARPET
    if _contains_any(text, ("tim tường", "tim tuong", "gross")):
        return AreaBasis.GROSS
    if re.search(r"\bnet\b", text):
        return AreaBasis.NET
    return AreaBasis.UNKNOWN


def _clean(value: str | None) -> str:
    return _SPACE.sub(" ", (value or "").replace("\xa0", " ").strip().lower())


def _contains_any(text: str, values: tuple[str, ...]) -> bool:
    return any(value in text for value in values)
