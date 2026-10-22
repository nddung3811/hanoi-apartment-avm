"""Offline, conservative unit normalization for the persisted Batdongsan pilot."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data/raw/batdongsan_pilot_100.json"
SNAPSHOT_DIR = ROOT / "data/raw/detail_html"
OUTPUT_PATH = ROOT / "data/processed/batdongsan_unit_normalization_86.json"
REPORT_PATH = ROOT / "data/quality/batdongsan_unit_normalization_86_report.json"
NORMALIZER_VERSION = "batdongsan-unit-normalization-quality-v0.1.17"

NUMBER = r"\d+(?:[,.]\d+)?"
AREA_RE = re.compile(
    rf"(?P<value>{NUMBER})\s*(?:m(?:2|²|Â²|Ã‚Â²)|m(?=\s*(?:[:;,]|giá\b|gia\b)))",
    re.I,
)
# Persisted text is UTF-8, though some older source strings are mojibake.
PRICE_RE = re.compile(
    r"(?<![\w.,])(?P<value>\d+(?:[,.]\d+)?)\s*"
    r"(?P<unit>tỷ|tỉ|ty|tá»·|tÃ¡Â»Â·|triệu|trieu|tr)"
    r"\s*(?P<tail>\d{1,3})?(?![\w.,])",
    re.I,
)
CONFIG_RE = re.compile(r"(?P<config>(?:studio|\d\s*(?:pn|n)|duplex|penthouse))", re.I)
NON_UNIT_AREA_CONTEXT_RE = re.compile(
    r"(?:sân\s*vườn|ban\s*công|sân\s*thượng|logia|khu\s*đất|quỹ\s*đất)"
    r"[^\n,;|]{0,18}$",
    re.I,
)
PRICE_RANGE_RE = re.compile(
    r"\(\s*\d[\d,.]*\s*[-–—]\s*\d[\d,.]*\s*(?:tỷ|ty|triệu)\s*\)",
    re.I,
)
AREA_MENTION_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*m(?:2|²)", re.I)
ROOM_MENTION_RE = re.compile(r"\b([1-9])\s*(?:pn|phong ngu)\b", re.I)
ALTERNATE_AREA_RE = re.compile(
    r"\b(?:tim tuong|thong thuy|dt ?sd|dtsd|dien tich su dung|dt su dung)\b"
)
GROSS_AREA_LABEL_RE = re.compile(
    r"\b(?:tim tuong|gross|dien tich xay dung)\b"
)
NET_AREA_LABEL_RE = re.compile(
    r"\b(?:thong thuy|net|dtsd|dt sd|dien tich su dung)\b"
)
INVENTORY_RE = re.compile(
    r"\b(?:quy can|gio hang|bang hang|ro hang|danh sach can|nhieu can|"
    r"nhieu chu nha|nhan ky gui|quy\s+\d+\s+can|nhieu vi tri|"
    r"khoang tang de lua chon|vi tri va khoang tang|dong can|quy noi bo)\b|"
    r"\btang\s*\d{1,2}\s*[-–]\s*\d{1,2}\b"
)
PAYMENT_VARIANT_RE = re.compile(
    r"\b(?:gia vay|gia tts|thanh toan som|thanh toan tien do|gia goc|"
    r"chiet khau thanh toan)\b"
)
GENERIC_MARKETING_TITLE_RE = re.compile(
    r"\b(?:mo ban|gia tu|chi tu|bang gia|gio hang|quy can)\b"
)
OUT_OF_SCOPE_TITLE_RE = re.compile(r"\b(?:nha tap the|can ho dich vu)\b")
SINGLE_SELLER_RE = re.compile(
    r"\b(?:chinh chu|chu nha|can ban|ban can|ban nhanh|ban gap|ban lai|"
    r"sang nhuong|chuyen nhuong|nhuong lai)\b"
)
UNIT_CODE_LABEL_RE = re.compile(
    r"\b(?:ma can(?: ho)?|can so)\s*[:：-]?\s*"
    r"(?P<code>[a-z0-9]+(?:\s*[.-]\s*[a-z0-9]+)*)"
    r"(?:\s+(?P<suffix>[a-z0-9]+))?\b"
)
UNIT_CODE_SHAPE_RE = re.compile(
    r"\b(?:[a-z]{1,3}\d[a-z0-9]{0,2}|[a-z]{1,2})"
    r"(?:[.-][a-z0-9]{1,6}){1,4}\b"
)
UNIT_NUMBER_WITH_FLOOR_RE = re.compile(
    r"\btang(?:\s+(?:trung|cao|thap))?\s*\d{1,2}"
    r"\s*[,;:-]?\s*can(?:\s+ho)?\s*(?:so\s*)?"
    r"(?P<code>\d{1,3}[a-z]?)\b"
)
UNIT_FLOOR_RE = re.compile(r"\btang(?:\s+(?:trung|cao|thap))?\s*\d{1,2}\b")
STRONG_INVENTORY_RE = re.compile(
    r"\b(?:quy can|bang hang|danh sach can|nhieu can|nhieu quy can|"
    r"gio hang|nam nhieu quy can|ngoai ra con)\b"
)
MULTIPLE_TARGET_UNITS_RE = re.compile(
    r"\b(?:[2-9]\d*|hai|ba|bon|nam|sau|bay|tam|chin|muoi)\s+"
    r"can(?:\s+ho)?\b"
)
EXACT_TOTAL_PRICE_TEXT_RE = re.compile(r"^\s*\d[\d.,]*\s*(?:ty|tỷ)\b", re.I)
PRICE_LABEL_RE = re.compile(
    r"\b(?:gia(?:\s+ban)?|tong\s+gia|full\s+gia|gia\s+full\s+can)\s*[:：]?\s*$",
    re.I,
)
STARTING_PRICE_RE = re.compile(
    r"\b(?:gia\s*)?(?:chi\s*)?tu(?:\s+hon|\s+khoang)?\s*$", re.I
)
PROJECTED_PRICE_RE = re.compile(r"\b(?:du\s*kien|uoc\s*tinh|rumor|tin\s*don)\b", re.I)
APPROXIMATE_PRICE_RE = re.compile(
    r"\b(?:gia\s+tham\s+khao|tham\s+khao|gia\s+khoang|"
    r"tong\s+von\s+dau\s+tu[^,;]{0,24}khoang|tuong\s+duong)\b",
    re.I,
)
PAYMENT_PRICE_RE = re.compile(
    r"\b(?:dat\s*coc|coc|booking|giu\s*cho|giu\s*suat|tra\s*truoc|"
    r"thanh\s*toan\s*truoc|dong\s*truoc|ung\s*truoc|chi\s*can|"
    r"von\s*ban\s*dau|gia\s*vay|gia\s*tts|gia\s*goc|chiet\s*khau\s*thanh\s*toan|"
    r"tien\s*dot|dot\s*\d+)\b",
    re.I,
)
RENT_PRICE_RE = re.compile(
    r"\b(?:gia\s*thue|cho\s*thue|thue\s*lai|thue)\b|/\s*thang\b|"
    r"\bthang\s*\d{1,2}\b",
    re.I,
)
PER_AREA_PRICE_RE = re.compile(
    r"/\s*(?:\d+(?:[,.]\d+)?\s*)?m(?:2|²|Â²)?\b|"
    r"\b(?:trieu|tr)\s*/\s*m",
    re.I,
)
FUZZY_PRICE_RE = re.compile(
    r"(?:\d+[.,]?x|\d+\s*x)\s*(?:tỷ|tỉ|ty|triệu|trieu|tr)\b", re.I
)
AREA_RANGE_ROW_RE = re.compile(
    r"\b(?:dien\s+tich[^,;]{0,30})?tu\s+\d+(?:[,.]\d+)?\s*"
    r"(?:-|–|—|den|toi)\s*\d+(?:[,.]\d+)?\s*m(?:2|²)?\b",
    re.I,
)
PRICE_RANGE_ROW_RE = re.compile(
    r"\b\d+(?:[,.]\d+)?\s*(?:(?:tỷ|tỉ|ty|triệu|tr)\s*)?"
    r"(?:-|–|—|đến|tới)\s*\d+(?:[,.]\d+)?\s*(?:tỷ|tỉ|ty|triệu|tr)\b",
    re.I,
)
ROW_START_RE = re.compile(r"^\s*(?:\d{1,2}[.)]|[-+*•])\s*")
ORDINAL_START_RE = re.compile(r"^\s*\d{1,2}[.)]\s*")
NEXT_UNIT_CUE_RE = re.compile(
    r"\b(?:căn(?:\s+hộ)?|\d\s*(?:pn|n)\b|studio|duplex|penthouse|mã\s*căn)\b",
    re.I,
)
SECTION_STOP_RE = re.compile(
    r"\b(?:tổng\s*quan\s*dự\s*án|vị\s*trí|tiện\s*ích|pháp\s*lý|"
    r"hỗ\s*trợ\s*tài\s*chính|kết\s*nối)\b",
    re.I,
)
PROJECT_CATALOG_LABEL_RE = re.compile(
    r"\b(?:san pham can ho|loai hinh|loai can|dien tich can ho|quy mo|"
    r"mat bang|tong quan du an)\b"
)
UNIT_PLACEHOLDER_RE = re.compile(
    r"\bma can\s*\W?\s*[a-z0-9.-]+\s+tang\s*x\b|"
    r"\bma can\s*\W?\s*[a-z0-9.-]+\s*\.?\s*x{1,2}\d{1,3}\b|"
    r"\bma can\b[^,;\n]{0,40}\b(?:x{1,2}\d{1,3}|0x)\b|"
    r"\b[a-z0-9]+(?:[.-][a-z0-9]+){0,3}[.-](?:xx\d{1,3}|0x)"
    r"(?:[.-][a-z0-9]+)*\b|"
    r"\btang\s*x\s+ma can\b"
)
UNIT_CODE_STOPWORDS = {
    "can",
    "cdt",
    "dien",
    "gia",
    "ho",
    "loai",
    "thap",
    "tang",
    "toa",
    "view",
    "huong",
}


def _fold(value: str) -> str:
    normalized = unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
    return "".join(char for char in normalized if unicodedata.category(char) != "Mn")


def _labeled_area_pair(text: str) -> tuple[float, float] | None:
    """Return one explicitly labeled gross/net pair, if each label binds once."""

    areas = list(AREA_MENTION_RE.finditer(text))
    labels = [
        ("gross", match.start(), match.end())
        for match in GROSS_AREA_LABEL_RE.finditer(text)
    ] + [
        ("net", match.start(), match.end())
        for match in NET_AREA_LABEL_RE.finditer(text)
    ]
    assigned: dict[str, list[float]] = {"gross": [], "net": []}
    for kind, start, end in labels:
        nearest = min(
            areas,
            key=lambda area: min(abs(start - area.end()), abs(area.start() - end)),
            default=None,
        )
        if nearest is None:
            continue
        distance = min(abs(start - nearest.end()), abs(nearest.start() - end))
        if distance <= 36:
            assigned[kind].append(_number(nearest.group(1)))
    distinct: dict[str, list[float]] = {}
    for kind, values in assigned.items():
        distinct[kind] = []
        for value in values:
            if not any(
                abs(value - known) / max(known, 1e-9) <= 0.02
                for known in distinct[kind]
            ):
                distinct[kind].append(value)
    if len(distinct["gross"]) != 1 or len(distinct["net"]) != 1:
        return None
    gross, net = distinct["gross"][0], distinct["net"][0]
    return (gross, net) if abs(gross - net) / max(gross, net) <= 0.25 else None


def _normalized_labeled_unit_code(match: re.Match[str]) -> str:
    code = re.sub(r"\s*([.-])\s*", r"\1", match.group("code")).rstrip(".-")
    suffix = match.group("suffix")
    if suffix and any(character.isdigit() for character in suffix):
        code += suffix
    while code:
        final_segment = re.split(r"[.-]", code)[-1]
        if final_segment not in UNIT_CODE_STOPWORDS or not re.search(r"[.-]", code):
            break
        code = re.sub(r"[.-][^.-]+$", "", code)
    return code


def _unit_code_values(text: str) -> set[str]:
    codes = set()
    for match in UNIT_CODE_LABEL_RE.finditer(text):
        code = _normalized_labeled_unit_code(match)
        if any(character.isdigit() for character in code):
            codes.add(code)
    codes.update(
        match.group(0).rstrip(".")
        for match in UNIT_CODE_SHAPE_RE.finditer(text)
        if any(character.isdigit() for character in match.group(0))
    )
    return codes


def _unit_code_count(text: str) -> int:
    codes = _unit_code_values(text)
    if codes:
        return len(codes)
    floor_units = {
        f"floor-unit:{match.group('code')}"
        for match in UNIT_NUMBER_WITH_FLOOR_RE.finditer(text)
    }
    return len(floor_units)


def _has_explicit_unit_identifier(title: str, text: str) -> bool:
    """Require one unique code/door number explicitly tied to the listing."""

    if (
        UNIT_PLACEHOLDER_RE.search(text)
        or MULTIPLE_TARGET_UNITS_RE.search(text)
        or _unit_code_count(text) != 1
    ):
        return False
    codes = _unit_code_values(text)
    if not codes:
        return bool(
            UNIT_NUMBER_WITH_FLOOR_RE.search(title)
            or UNIT_NUMBER_WITH_FLOOR_RE.search(text)
        )
    code = next(iter(codes))
    separators = sum(code.count(separator) for separator in (".", "-"))
    digits = sum(character.isdigit() for character in code)
    matching_labels = [
        match
        for match in UNIT_CODE_LABEL_RE.finditer(text)
        if _normalized_labeled_unit_code(match) == code
    ]
    if matching_labels and (
        (separators >= 1 and len(code) >= 5 and digits >= 2)
        or (len(code) >= 6 and digits >= 3)
    ):
        return True
    for label in matching_labels:
        if any(
            min(
                abs(label.start() - floor.end()),
                abs(floor.start() - label.end()),
            )
            <= 70
            for floor in UNIT_FLOOR_RE.finditer(text)
        ):
            return True
    return separators >= 2 and len(code) >= 7 and digits >= 3


def _has_project_catalog_context(description: str) -> bool:
    """Detect project-wide type menus that can mimic a single unit tuple."""

    configs = [
        (match.start(), match.end(), _fold(match.group("config")).replace(" ", ""))
        for match in CONFIG_RE.finditer(description)
    ]
    for label in PROJECT_CATALOG_LABEL_RE.finditer(description):
        nearby = {
            config
            for start, end, config in configs
            if min(abs(label.start() - end), abs(start - label.end())) <= 180
        }
        if len(nearby) >= 3:
            return True
    return False


def _single_target_title(
    listing: dict[str, Any], title: str, text: str
) -> bool:
    """Return whether the title's area and bedroom tuple matches parsed fields."""

    area = listing.get("area_m2")
    bedrooms = listing.get("bedrooms")
    title_areas = [_number(match.group(1)) for match in AREA_MENTION_RE.finditer(title)]
    title_rooms = {int(match.group(1)) for match in ROOM_MENTION_RE.finditer(title)}
    title_matches_area = (
        isinstance(area, int | float)
        and area > 0
        and any(abs(value - area) / area <= 0.02 for value in title_areas)
    )
    title_matches_rooms = (
        isinstance(bedrooms, int)
        and len(title_rooms) == 1
        and bedrooms in title_rooms
    )
    safe_title = (
        not GENERIC_MARKETING_TITLE_RE.search(title)
        and not OUT_OF_SCOPE_TITLE_RE.search(title)
    )
    return safe_title and title_matches_area and title_matches_rooms


def _has_single_listed_configuration(text: str, bedrooms: Any) -> bool:
    """Require one bedroom/unit type across the title and description."""

    configurations = {
        _fold(match.group("config")).replace(" ", "")
        for match in CONFIG_RE.finditer(text)
    }
    if len(configurations) != 1:
        return False
    configuration = next(iter(configurations))
    match = re.match(r"(?P<bedrooms>\d+)", configuration)
    return not (
        match
        and isinstance(bedrooms, int)
        and bedrooms > 0
        and int(match.group("bedrooms")) != bedrooms
    )


def _review_semantics(listing: dict[str, Any]) -> tuple[bool | None, str | None]:
    """Apply narrow corrections to the persisted parser's tri-state verdict."""

    original = listing.get("multi_unit_listing")
    evidence = list(listing.get("multi_unit_evidence") or [])
    title = _fold(str(listing.get("title") or ""))
    text = _fold(
        f"{listing.get('title') or ''} {listing.get('description') or ''}"
    )
    description = _fold(str(listing.get("description") or ""))
    title_matches_target = _single_target_title(listing, title, text)
    explicit_unit_identifier = _has_explicit_unit_identifier(title, text)
    area = listing.get("area_m2")
    price = listing.get("asking_price_vnd")
    price_text = _fold(str(listing.get("price_text") or ""))
    title_areas = [
        _number(match.group(1)) for match in AREA_MENTION_RE.finditer(title)
    ]
    area_mentions = sorted(
        _number(match.group(1)) for match in AREA_MENTION_RE.finditer(text)
    )
    all_areas: list[float] = []
    for value in area_mentions:
        if not all_areas or abs(value - all_areas[-1]) / all_areas[-1] > 0.02:
            all_areas.append(value)
    title_matches_area = (
        isinstance(area, int | float)
        and area > 0
        and any(abs(value - area) / area <= 0.02 for value in title_areas)
    )
    if (
        original is None
        and evidence == ["multiple_distinct_areas"]
        and title_matches_area
        and isinstance(price, int | float)
        and price > 0
        and len(all_areas) == 2
        and all(abs(value - area) / area <= 0.25 for value in all_areas)
        and ALTERNATE_AREA_RE.search(text)
        and not INVENTORY_RE.search(text)
        and not STRONG_INVENTORY_RE.search(text)
        and not MULTIPLE_TARGET_UNITS_RE.search(text)
        and not GENERIC_MARKETING_TITLE_RE.search(title)
        and not OUT_OF_SCOPE_TITLE_RE.search(title)
    ):
        return False, "single_unit_alternate_area_measure"
    if (
        original is None
        and evidence == ["multiple_distinct_areas"]
        and _labeled_area_pair(text) is not None
        and isinstance(area, int | float)
        and any(
            abs(value - area) / max(value, area) <= 0.02
            for value in _labeled_area_pair(text) or ()
        )
        and (
            title_matches_target
            or (
                explicit_unit_identifier
                and isinstance(listing.get("bedrooms"), int)
                and listing["bedrooms"] > 0
            )
        )
        and not INVENTORY_RE.search(text)
        and not STRONG_INVENTORY_RE.search(text)
        and not MULTIPLE_TARGET_UNITS_RE.search(text)
        and not UNIT_PLACEHOLDER_RE.search(text)
    ):
        return False, "single_unit_labeled_area_pair"
    if (
        original is None
        and evidence == ["multiple_distinct_areas"]
        and _labeled_area_pair(text) is not None
        and isinstance(area, int | float)
        and area > 0
        and any(
            abs(value - area) / max(value, area) <= 0.02
            for value in _labeled_area_pair(text) or ()
        )
        and _has_single_listed_configuration(text, listing.get("bedrooms"))
        and SINGLE_SELLER_RE.search(text)
        and not INVENTORY_RE.search(text)
        and not STRONG_INVENTORY_RE.search(text)
        and not MULTIPLE_TARGET_UNITS_RE.search(text)
        and not UNIT_PLACEHOLDER_RE.search(text)
        and not GENERIC_MARKETING_TITLE_RE.search(title)
        and not OUT_OF_SCOPE_TITLE_RE.search(title)
        and not _has_project_catalog_context(description)
    ):
        return False, "single_unit_seller_labeled_area_pair"
    if (
        original is None
        and evidence == ["multiple_distinct_areas"]
        and explicit_unit_identifier
        and isinstance(area, int | float)
        and area > 0
        and isinstance(listing.get("bedrooms"), int)
        and listing["bedrooms"] > 0
        and len(all_areas) == 2
        and all(abs(value - area) / max(value, area) <= 0.25 for value in all_areas)
        and not INVENTORY_RE.search(text)
        and not STRONG_INVENTORY_RE.search(text)
        and not MULTIPLE_TARGET_UNITS_RE.search(text)
        and not UNIT_PLACEHOLDER_RE.search(text)
        and not OUT_OF_SCOPE_TITLE_RE.search(title)
    ):
        return False, "single_unit_identified_area_pair"
    if (
        original is None
        and not (evidence and "multiple_bedroom_configurations" in evidence)
        and explicit_unit_identifier
        and isinstance(area, int | float)
        and area > 0
        and isinstance(price, int | float)
        and price > 0
        and EXACT_TOTAL_PRICE_TEXT_RE.search(price_text)
        and not INVENTORY_RE.search(text)
        and not STRONG_INVENTORY_RE.search(text)
        and not MULTIPLE_TARGET_UNITS_RE.search(text)
        and not UNIT_PLACEHOLDER_RE.search(text)
        and not OUT_OF_SCOPE_TITLE_RE.search(title)
    ):
        return False, "single_unit_explicit_unit_code"
    if (
        original is None
        and evidence == ["multiple_distinct_prices"]
        and title_matches_target
        and isinstance(price, int | float)
        and price > 0
        and EXACT_TOTAL_PRICE_TEXT_RE.search(price_text)
        and SINGLE_SELLER_RE.search(text)
        and not INVENTORY_RE.search(text)
        and not STRONG_INVENTORY_RE.search(text)
        and not MULTIPLE_TARGET_UNITS_RE.search(text)
        and not OUT_OF_SCOPE_TITLE_RE.search(title)
        and not _has_project_catalog_context(description)
    ):
        return False, (
            "single_unit_seller_title_tuple"
            if SINGLE_SELLER_RE.search(title)
            else "single_unit_seller_description_tuple"
        )
    if (
        original is True
        and "multiple_distinct_prices" in evidence
        and "multiple_distinct_areas" not in evidence
        and "multiple_bedroom_configurations" not in evidence
        and PAYMENT_VARIANT_RE.search(text)
    ):
        return None, "payment_options_not_distinct_units"
    return original, None


def _number(value: str) -> float:
    return float(value.replace(",", "."))


def _primary_text(
    listing: dict[str, Any], snapshot_dir: Path = SNAPSHOT_DIR
) -> tuple[str, str]:
    snapshot = snapshot_dir / f"{listing['listing_id']}.html"
    if not snapshot.exists():
        matches = sorted(snapshot_dir.glob(f"{listing['listing_id']}-*.html"))
        snapshot = matches[0] if matches else snapshot
    if not snapshot.exists():
        return "", "missing_snapshot"
    soup = BeautifulSoup(
        snapshot.read_text(encoding="utf-8", errors="replace"), "html.parser"
    )
    node = soup.select_one(".js__pr-description")
    if node is None:
        return "", "missing_primary_description"
    parts: list[str] = []
    block_tags = {"article", "div", "li", "ol", "p", "section", "tr", "ul"}

    def visit(element: Any) -> None:
        if isinstance(element, str):
            parts.append(element)
            return
        name = getattr(element, "name", None)
        if name == "br":
            parts.append("\n")
            return
        is_block = name in block_tags
        if is_block:
            parts.append("\n")
        for child in getattr(element, "children", ()):
            visit(child)
        if is_block:
            parts.append("\n")

    visit(node)
    lines = [" ".join(line.split()) for line in "".join(parts).splitlines()]
    return "\n".join(line for line in lines if line), "primary_dom"


def _split_unit_rows(text: str) -> list[str]:
    """Split body text on preserved blocks and clear inline item boundaries."""

    rows: list[str] = []
    for line in text.splitlines() or [text]:
        line = " ".join(line.split()).strip()
        if not line:
            continue
        for semicolon_row in re.split(r"\s*[;|]\s*", line):
            semicolon_row = semicolon_row.strip()
            if not semicolon_row:
                continue
            # A comma before a new apartment/code starts a new candidate row;
            # decimal commas inside amounts such as 8,7 tỷ remain intact.
            pieces = re.split(
                r",\s*(?=(?:\d{1,2}[.)]\s+|căn(?:\s+hộ)?\b|"
                r"\d\s*(?:pn|n)\b|[a-z]{1,3}_?\d{1,3}\b))",
                semicolon_row,
                flags=re.I,
            )
            rows.extend(piece.strip() for piece in pieces if piece.strip())
    return rows


def _price_vnd(match: re.Match[str]) -> int | None:
    """Convert supported Vietnamese total-price notation to integer VND."""

    value_text = match.group("value")
    unit = _fold(match.group("unit"))
    tail = match.group("tail")
    try:
        value = Decimal(value_text.replace(",", "."))
        if unit in {"ty", "ti"}:
            multiplier = Decimal(1_000_000_000)
            if tail and not re.search(r"[,.]", value_text):
                if len(tail) == 1:
                    value += Decimal(tail) / Decimal(10)
                elif len(tail) == 3:
                    value += Decimal(tail) / Decimal(1000)
                else:
                    return None
        else:
            multiplier = Decimal(1_000_000)
            # Batdongsan commonly writes 2.950 triệu for 2,950 million.
            if re.fullmatch(r"\d{1,3}\.\d{3}", value_text):
                value = Decimal(value_text.replace(".", ""))
            if tail:
                return None
        return int((value * multiplier).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError):
        return None


def _unsafe_total_price(row: str, match: re.Match[str]) -> bool:
    before = _fold(row[max(0, match.start() - 48) : match.start()])
    after = _fold(row[match.end() : min(len(row), match.end() + 36)])
    nearby = f"{before} {after}"
    folded_row = _fold(row)
    if (
        STARTING_PRICE_RE.search(before)
        or re.search(r"\b(?:gia\s*)?(?:chi\s*)?tu\b", folded_row)
        or PROJECTED_PRICE_RE.search(nearby)
    ):
        return True
    if APPROXIMATE_PRICE_RE.search(folded_row):
        return True
    if PAYMENT_PRICE_RE.search(before):
        return True
    if RENT_PRICE_RE.search(nearby):
        return True
    if PER_AREA_PRICE_RE.search(after):
        return True
    if PRICE_RANGE_ROW_RE.search(row):
        return True
    if FUZZY_PRICE_RE.search(row):
        return True
    return False


def _unit_area_matches(row: str) -> list[re.Match[str]]:
    if AREA_RANGE_ROW_RE.search(_fold(row)):
        return []
    matches = list(AREA_RE.finditer(row))
    if any(
        NON_UNIT_AREA_CONTEXT_RE.search(row[max(0, match.start() - 28) : match.start()])
        for match in matches
    ):
        return []
    return matches


def _row_tuple(row: str, row_number: int) -> dict[str, Any] | None:
    areas = _unit_area_matches(row)
    if not areas:
        return None
    distinct_areas: list[re.Match[str]] = []
    for area in areas:
        value = _number(area.group("value"))
        if not any(
            abs(value - _number(existing.group("value"))) <= 0.01
            for existing in distinct_areas
        ):
            distinct_areas.append(area)
    if len(distinct_areas) != 1:
        return None

    prices = list(PRICE_RE.finditer(row))
    safe_prices = [
        match
        for match in prices
        if _price_vnd(match) is not None and not _unsafe_total_price(row, match)
    ]
    if len(safe_prices) != 1:
        return None
    # Unsupported or unclassified amounts in the same row make the pairing
    # ambiguous; explicitly excluded payment/rent amounts do not.
    if any(
        _price_vnd(match) is None and not _unsafe_total_price(row, match)
        for match in prices
    ):
        return None
    area, price = distinct_areas[0], safe_prices[0]
    if abs(area.start() - price.start()) > 180:
        return None
    configurations = {
        _fold(match.group("config")).replace(" ", "")
        for match in CONFIG_RE.finditer(row)
    }
    if len(configurations) > 1:
        return None
    before_area = row[: area.start()]
    config_match = list(CONFIG_RE.finditer(before_area))
    price_vnd = _price_vnd(price)
    if price_vnd is None:
        return None
    area_m2 = _number(area.group("value"))
    if price_vnd / area_m2 < 5_000_000:
        return None
    return {
        "price_vnd": price_vnd,
        "area_m2": area_m2,
        "configuration": config_match[-1].group("config") if config_match else None,
        "evidence": " ".join(row.split()),
        "source_row": row_number,
        "extraction_method": "same_row_explicit_total",
        "eligibility": "clean",
    }


def _explicit_units(text: str) -> list[dict[str, Any]]:
    """Extract body tuples within a row or a short, explicitly labeled block."""

    rows = _split_unit_rows(text)
    units: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    for row_number, row in enumerate(rows, start=1):
        if ORDINAL_START_RE.match(row):
            pending = None
        if SECTION_STOP_RE.search(row):
            pending = None
            continue

        direct = _row_tuple(row, row_number)
        areas = _unit_area_matches(row)
        prices = list(PRICE_RE.finditer(row))
        if direct:
            units.append(direct)
            pending = None
            continue
        if areas:
            distinct_values = {
                round(_number(match.group("value")), 2) for match in areas
            }
            pending = (
                {
                    "area_m2": _number(areas[0].group("value")),
                    "configuration": next(
                        (
                            match.group("config")
                            for match in reversed(
                                list(CONFIG_RE.finditer(row[: areas[0].start()]))
                            )
                        ),
                        None,
                    ),
                    "row_number": row_number,
                    "evidence": [row],
                }
                if len(distinct_values) == 1 and not prices
                else None
            )
            continue
        if prices and pending:
            safe_prices = [
                match
                for match in prices
                if _price_vnd(match) is not None and not _unsafe_total_price(row, match)
            ]
            has_unsupported = any(
                _price_vnd(match) is None and not _unsafe_total_price(row, match)
                for match in prices
            )
            price_prefix = (
                _fold(row[: safe_prices[0].start()])
                if len(safe_prices) == 1
                else ""
            )
            explicitly_labeled = bool(PRICE_LABEL_RE.search(price_prefix))
            if (
                row_number - pending["row_number"] <= 3
                and len(safe_prices) == 1
                and not has_unsupported
                and explicitly_labeled
            ):
                price_vnd = _price_vnd(safe_prices[0])
                if (
                    price_vnd is not None
                    and price_vnd / pending["area_m2"] >= 5_000_000
                ):
                    units.append(
                        {
                            "price_vnd": price_vnd,
                            "area_m2": pending["area_m2"],
                            "configuration": pending["configuration"],
                            "evidence": " ".join(
                                " ".join(pending["evidence"] + [row]).split()
                            ),
                            "source_row": row_number,
                            "extraction_method": "adjacent_labeled_total",
                            "eligibility": "clean",
                        }
                    )
            pending = None
            continue
        if pending and (
            row_number - pending["row_number"] > 3
            or (ROW_START_RE.match(row) and NEXT_UNIT_CUE_RE.search(row))
        ):
            pending = None
        elif pending:
            pending["evidence"].append(row)
    return units


def extract_explicit_units(
    listing: dict[str, Any], snapshot_dir: Path = SNAPSHOT_DIR
) -> tuple[list[dict[str, Any]], str]:
    """Extract auditable tuples after an external semantic classification."""

    primary_text, primary_status = _primary_text(listing, snapshot_dir)
    return _explicit_units(primary_text), primary_status


def _original_classification(value: bool | None) -> str:
    if value is True:
        return "multi_unit"
    if value is False:
        return "single_unit"
    return "uncertain"


def normalize_record(
    listing: dict[str, Any], snapshot_dir: Path = SNAPSHOT_DIR
) -> dict[str, Any]:
    original_value = listing.get("multi_unit_listing")
    reviewed_value, semantic_rule = _review_semantics(listing)
    primary_text, primary_status = (
        _primary_text(listing, snapshot_dir)
        if reviewed_value is True
        else ("", "not_required")
    )
    units = _explicit_units(primary_text) if reviewed_value is True else []
    if reviewed_value is False:
        classification = "single_unit_clean"
        reason = None
        confidence = "high"
    elif units:
        classification = "multi_unit_extractable"
        reason = None
        confidence = "high"
    elif reviewed_value is True:
        classification = "multi_unit_unextractable"
        reason = (
            "multiple units detected but no explicit price/configuration/area tuple"
        )
        confidence = "high"
    else:
        classification = "uncertain"
        reason = "primary fields contain ambiguous multi-unit signals"
        confidence = "medium"
    warnings = list(dict.fromkeys(listing.get("parser_warnings") or []))
    if primary_status not in {"primary_dom", "not_required"}:
        warnings.append(primary_status)
    return {
        "listing_id": listing["listing_id"],
        "original_classification": _original_classification(original_value),
        "reviewed_classification": _original_classification(reviewed_value),
        "semantic_rule": semantic_rule,
        "original": {
            "multi_unit_listing": original_value,
            "multi_unit_evidence": list(listing.get("multi_unit_evidence") or []),
            "title": listing.get("title"),
            "asking_price_vnd": listing.get("asking_price_vnd"),
            "area_m2": listing.get("area_m2"),
            "bedrooms": listing.get("bedrooms"),
            "bathrooms": listing.get("bathrooms"),
            "parser_warnings": list(listing.get("parser_warnings") or []),
        },
        "normalized_classification": classification,
        "extracted_units": units,
        "evidence": list(listing.get("multi_unit_evidence") or [])
        + (["explicit_same_clause_tuple"] if units else []),
        "exclusion_reason": reason,
        "confidence": confidence,
        "warnings": warnings,
    }


def build() -> tuple[dict[str, Any], dict[str, Any]]:
    source = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    records = source["records"]
    if len(records) != 86:
        raise ValueError(f"expected exactly 86 raw records, got {len(records)}")
    normalized = [normalize_record(record) for record in records]
    counts = Counter(record["normalized_classification"] for record in normalized)
    safe_classes = {"single_unit_clean", "multi_unit_extractable"}
    safe_records = [
        record
        for record in normalized
        if record["normalized_classification"] in safe_classes
    ]
    usable_price = [
        record
        for record in safe_records
        if record["original"]["asking_price_vnd"] is not None
    ]
    missing_fields = Counter()
    for record in safe_records:
        for field in ("asking_price_vnd", "area_m2", "bedrooms", "bathrooms"):
            if record["original"].get(field) is None:
                missing_fields[field] += 1
    split_count = sum(bool(record["extracted_units"]) for record in normalized)
    report = {
        "schema_version": "batdongsan-unit-normalization-report-v1",
        "source": {
            "raw_path": str(RAW_PATH.relative_to(ROOT)),
            "snapshot_dir": str(SNAPSHOT_DIR.relative_to(ROOT)),
            "record_count": len(normalized),
        },
        "counts": dict(counts),
        "trustworthy_apartment_observations": len(safe_records),
        "usable_price": {
            "safe_records": len(usable_price),
            "all_records": sum(
                r["original"]["asking_price_vnd"] is not None for r in normalized
            ),
        },
        "missing_fields_safe_records": dict(missing_fields),
        "split": {
            "split_records": split_count,
            "not_split_records": len(normalized) - split_count,
            "unit_tuple_count": sum(len(r["extracted_units"]) for r in normalized),
        },
        "common_patterns": dict(Counter(e for r in normalized for e in r["evidence"])),
        "avm": {
            "safe_records": len(usable_price),
            "excluded_records": len(normalized) - len(usable_price),
            "risks": [
                "multi-unit price/area lists are not paired unless explicit "
                "in one primary clause",
                "uncertain records are excluded from AVM training",
                "safe records with missing bedrooms/bathrooms retain missingness; "
                "no inference is applied",
            ],
        },
    }
    output = {
        "schema_version": "batdongsan-unit-normalization-v1",
        "source_record_count": len(normalized),
        "records": normalized,
    }
    return output, report


def main() -> None:
    output, report = build()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
