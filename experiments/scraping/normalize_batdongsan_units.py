"""Offline, conservative unit normalization for the persisted Batdongsan pilot."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data/raw/batdongsan_pilot_100.json"
SNAPSHOT_DIR = ROOT / "data/raw/detail_html"
OUTPUT_PATH = ROOT / "data/processed/batdongsan_unit_normalization_86.json"
REPORT_PATH = ROOT / "data/quality/batdongsan_unit_normalization_86_report.json"
NORMALIZER_VERSION = "batdongsan-unit-normalization-quality-v0.1.2"

NUMBER = r"\d+(?:[,.]\d+)?"
AREA_RE = re.compile(rf"(?P<value>{NUMBER})\s*m(?:2|Â²)", re.I)
# Persisted text is UTF-8 but some source strings are mojibake ("tá»·").
PRICE_RE = re.compile(rf"(?P<value>{NUMBER})\s*t(?:[^\d\s]|[^\d\s]{{1,5}})", re.I)
CONFIG_RE = re.compile(r"(?P<config>(?:studio|\d\s*(?:pn|n)|duplex|penthouse))", re.I)
NON_UNIT_AREA_CONTEXT_RE = re.compile(
    r"(?:sân\s*vườn|ban\s*công|sân\s*thượng|logia)\s*$", re.I
)
PRICE_RANGE_RE = re.compile(
    r"\(\s*\d[\d,.]*\s*[-–—]\s*\d[\d,.]*\s*(?:tỷ|ty|triệu)\s*\)",
    re.I,
)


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
    node = soup.select_one("#product-detail-web") or soup.select_one(".re__pr-info")
    if node is None:
        return "", "missing_primary_container"
    return " ".join(node.get_text(" ", strip=True).split()), "primary_dom"


def _explicit_units(text: str) -> list[dict[str, Any]]:
    """Extract only same-clause area/price pairs; never zip independent lists."""
    units: list[dict[str, Any]] = []
    areas = list(AREA_RE.finditer(text))
    prices = list(PRICE_RE.finditer(text))
    for area in areas:
        nearby = sorted(
            (price for price in prices if abs(price.start() - area.start()) <= 32),
            key=lambda price: abs(price.start() - area.start()),
        )
        if not nearby or (
            len(nearby) > 1
            and abs(nearby[0].start() - area.start())
            == abs(nearby[1].start() - area.start())
        ):
            continue
        price = nearby[0]
        area_context = text[max(0, area.start() - 24) : area.start()]
        relation_context = text[
            max(0, min(area.start(), price.start()) - 12) : max(area.end(), price.end())
            + 12
        ]
        if NON_UNIT_AREA_CONTEXT_RE.search(area_context):
            continue
        if "cặp căn" in relation_context.casefold() or PRICE_RANGE_RE.search(
            relation_context
        ):
            continue
        clause = text[min(area.start(), price.start()) : max(area.end(), price.end())]
        relation_context = relation_context.casefold()
        if (
            ";" in clause
            or "/" in clause
            or "~" in relation_context
            or "từ" in relation_context
            or "tu" in relation_context
        ):
            continue
        before = text[max(0, area.start() - 24) : area.start()]
        config_match = list(CONFIG_RE.finditer(before))
        config = config_match[-1].group("config") if config_match else None
        units.append(
            {
                "price_vnd": round(_number(price.group("value")) * 1_000_000_000),
                "area_m2": _number(area.group("value")),
                "configuration": config,
                "evidence": " ".join(relation_context.split()),
            }
        )
    unique: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for unit in units:
        key = (unit["price_vnd"], unit["area_m2"], unit["configuration"])
        if key not in seen:
            seen.add(key)
            unique.append(unit)
    return unique


def _original_classification(value: bool | None) -> str:
    if value is True:
        return "multi_unit"
    if value is False:
        return "single_unit"
    return "uncertain"


def normalize_record(
    listing: dict[str, Any], snapshot_dir: Path = SNAPSHOT_DIR
) -> dict[str, Any]:
    primary_text, primary_status = _primary_text(listing, snapshot_dir)
    original_value = listing.get("multi_unit_listing")
    units = _explicit_units(primary_text) if original_value is True else []
    if original_value is False:
        classification = "single_unit_clean"
        reason = None
        confidence = "high"
    elif units:
        classification = "multi_unit_extractable"
        reason = None
        confidence = "high"
    elif original_value is True:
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
    if primary_status != "primary_dom":
        warnings.append(primary_status)
    return {
        "listing_id": listing["listing_id"],
        "original_classification": _original_classification(original_value),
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
