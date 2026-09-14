"""Build the first conservative canonical asking-price dataset."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from avm.parsing.mogi import PARSER_VERSION as DETAIL_PARSER_VERSION
from avm.parsing.mogi_cards import CARD_PARSER_VERSION

DATASET_VERSION = "0.1"


@dataclass(frozen=True, slots=True)
class CanonicalRow:
    """One current source-listing observation and its audit decision."""

    source: str
    source_listing_id: str
    listing_url: str
    crawl_timestamp: datetime
    published_at: str | None
    title_raw: str | None
    asking_price_vnd: int | None
    asking_price_log: float | None
    area_m2: float | None
    bedrooms: int | None
    bathrooms: int | None
    location_raw: str | None
    district: str | None
    asking_price_per_m2: float | None
    card_parser_version: str | None
    detail_parser_version: str | None
    has_detail_validation: bool
    listing_type: str | None
    out_of_scope_candidate: bool
    quality_status: str
    exclusion_reasons: tuple[str, ...]
    primary_exclusion_reason: str | None
    quality_flags: tuple[str, ...]
    detail_quality_flags: tuple[str, ...]

    @property
    def included(self) -> bool:
        return self.quality_status != "EXCLUDED"


@dataclass(frozen=True, slots=True)
class CanonicalBuildResult:
    """Paths and summary produced by one canonical build."""

    dataset_path: Path
    audit_path: Path
    metadata_path: Path
    report_path: Path
    raw_rows: int
    canonical_rows: int


def latest_input(directory: Path | str, pattern: str) -> Path:
    """Return the newest timestamped artifact without reading its contents."""

    candidates = sorted(Path(directory).glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"No artifact matches {Path(directory) / pattern}")
    return candidates[-1]


def normalize_district(location_raw: str | None) -> str | None:
    """Normalize the Hanoi district names observed in Mogi location strings."""

    if not location_raw:
        return None
    value = unicodedata.normalize("NFKD", location_raw.lower())
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.replace("đ", "d").replace("-", " ").replace("_", " ")
    value = re.sub(r"\b(?:ha noi|hanoi|viet nam)\b", " ", value)
    value = re.sub(r"[,./]+", " ", value)
    value = re.sub(r"\b(?:quan|huyen|tp|thanh pho)\b", " ", value)
    value = " ".join(value.split())
    aliases = {
        "ba dinh": "Ba Đình",
        "bac tu liem": "Bắc Từ Liêm",
        "cau giay": "Cầu Giấy",
        "dong anh": "Đông Anh",
        "dong da": "Đống Đa",
        "gia lam": "Gia Lâm",
        "ha dong": "Hà Đông",
        "hai ba trung": "Hai Bà Trưng",
        "hoai duc": "Hoài Đức",
        "hoang mai": "Hoàng Mai",
        "long bien": "Long Biên",
        "nam tu liem": "Nam Từ Liêm",
        "thach that": "Thạch Thất",
        "thanh tri": "Thanh Trì",
        "thanh xuan": "Thanh Xuân",
        "tay ho": "Tây Hồ",
    }
    return aliases.get(value, value.title() or None)


def load_card_rows(
    card_path: Path | str, quality_path: Path | str
) -> list[dict[str, Any]]:
    """Load the paired card and quality artifacts by source listing ID."""

    columns = (
        "source, source_listing_id, listing_url, title_raw, asking_price_vnd, "
        "area_m2, bedrooms, bathrooms, location_raw, published_at_raw, "
        "parser_version, asking_price_per_m2, "
        "missing_price, implausible_price, missing_area, implausible_area, "
        "missing_bedrooms, suspicious_bedrooms, suspicious_bathrooms, "
        "suspicious_price_per_m2, duplicated_source_listing, malformed_listing"
    )
    with duckdb.connect() as connection:
        rows = connection.execute(
            f"""
            SELECT {columns}, CAST(crawl_timestamp AS VARCHAR)
            FROM read_parquet(?)
            ORDER BY source_listing_id
            """,
            [str(quality_path)],
        ).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        values = dict(
            zip(
                (
                    "source",
                    "source_listing_id",
                    "listing_url",
                    "title_raw",
                    "asking_price_vnd",
                    "area_m2",
                    "bedrooms",
                    "bathrooms",
                    "location_raw",
                    "published_at_raw",
                    "parser_version",
                    "asking_price_per_m2",
                    "missing_price",
                    "implausible_price",
                    "missing_area",
                    "implausible_area",
                    "missing_bedrooms",
                    "suspicious_bedrooms",
                    "suspicious_bathrooms",
                    "suspicious_price_per_m2",
                    "duplicated_source_listing",
                    "malformed_listing",
                    "crawl_timestamp_raw",
                ),
                row,
                strict=True,
            )
        )
        result.append(values)
    return result


def load_detail_rows(detail_path: Path | str) -> dict[str, dict[str, Any]]:
    """Load one versioned semantic detail artifact for matched IDs only."""

    with duckdb.connect() as connection:
        rows = connection.execute(
            """
            SELECT source_listing_id, parser_version, predicted_listing_type,
                   out_of_scope_candidate, price_semantics, area_semantics,
                   price_text_audit, area_text_audit, bedroom_text_audit,
                   bathroom_text_audit, classification_reasons_json,
                   failure_reasons_json, preliminarily_usable
            FROM read_parquet(?)
            """,
            [str(detail_path)],
        ).fetchall()
    names = (
        "source_listing_id",
        "parser_version",
        "predicted_listing_type",
        "out_of_scope_candidate",
        "price_semantics",
        "area_semantics",
        "price_text_audit",
        "area_text_audit",
        "bedroom_text_audit",
        "bathroom_text_audit",
        "classification_reasons_json",
        "failure_reasons_json",
        "preliminarily_usable",
    )
    return {str(row[0]): dict(zip(names, row, strict=True)) for row in rows}


def build_canonical_rows(
    card_rows: list[dict[str, Any]],
    detail_rows: dict[str, dict[str, Any]] | None = None,
) -> tuple[CanonicalRow, ...]:
    """Apply conservative inclusion rules without inferring missing detail labels."""

    details = detail_rows or {}
    rows: list[CanonicalRow] = []
    for card in card_rows:
        listing_id = str(card["source_listing_id"])
        detail = details.get(listing_id)
        card_flags = tuple(
            name
            for name in (
                "missing_price",
                "implausible_price",
                "missing_area",
                "implausible_area",
                "missing_bedrooms",
                "suspicious_bedrooms",
                "suspicious_bathrooms",
                "suspicious_price_per_m2",
                "duplicated_source_listing",
                "malformed_listing",
            )
            if bool(card[name])
        )
        detail_flags = _detail_flags(detail)
        reasons: list[str] = []
        out_of_scope = bool(detail and detail.get("out_of_scope_candidate"))
        listing_type = (
            str(detail["predicted_listing_type"])
            if detail and detail.get("predicted_listing_type") is not None
            else None
        )
        if out_of_scope:
            reasons.append("OUT_OF_SCOPE")
        if listing_type == "PROJECT_AD":
            reasons.append("PROJECT_AD")
        if listing_type == "MULTI_UNIT":
            reasons.append("MULTI_UNIT")
        if any(
            bool(card[name])
            for name in (
                "missing_price",
                "implausible_price",
                "missing_area",
                "implausible_area",
                "malformed_listing",
            )
        ):
            reasons.append("PARSER_ERROR")
        if bool(card["duplicated_source_listing"]):
            reasons.append("OTHER")
        if bool(card["suspicious_bedrooms"]) or bool(card["suspicious_bathrooms"]):
            count_values = (card["bedrooms"], card["bathrooms"])
            if any(value is not None and int(value) > 6 for value in count_values):
                reasons.append("OUT_OF_SCOPE")
            else:
                reasons.append("MISSING_REQUIRED_FIELD")
        if detail:
            if detail.get("price_semantics") != "EXACT_TOTAL":
                reasons.append("SEMANTIC_UNCERTAIN")
            if detail.get("area_semantics") != "EXACT":
                reasons.append("SEMANTIC_UNCERTAIN")
            if any(
                detail.get(name) in {"CONFLICT", "MULTIPLE_VALUES"}
                for name in ("price_text_audit", "area_text_audit")
            ):
                reasons.append("SEMANTIC_UNCERTAIN")
        reasons = list(dict.fromkeys(reasons))
        exclusion_reasons = tuple(reasons)
        included = not any(
            reason
            in {
                "OUT_OF_SCOPE",
                "PROJECT_AD",
                "MULTI_UNIT",
                "PARSER_ERROR",
                "MISSING_REQUIRED_FIELD",
                "SEMANTIC_UNCERTAIN",
            }
            for reason in exclusion_reasons
        )
        # An uncertain detail class is retained when target and scope evidence
        # remain usable; only an uncertain target/scope reason excludes it.
        if detail and listing_type == "UNCERTAIN":
            target_uncertain = "SEMANTIC_UNCERTAIN" in exclusion_reasons
            if not target_uncertain and not out_of_scope:
                included = True
                exclusion_reasons = ()
                status = "UNCERTAIN_BUT_CORE_USABLE"
            else:
                status = "EXCLUDED"
        elif included:
            status = "INCLUDED_VALIDATED_DETAIL" if detail else "INCLUDED_CARD_ONLY"
        else:
            status = "EXCLUDED"
        if (
            included
            and not detail
            and any(
                bool(card[name])
                for name in ("suspicious_bedrooms", "suspicious_bathrooms")
            )
        ):
            status = "UNCERTAIN_SCOPE"
        price = _int_or_none(card["asking_price_vnd"])
        area = _float_or_none(card["area_m2"])
        price_per_m2 = (
            price / area
            if price is not None and area is not None and area > 0
            else None
        )
        rows.append(
            CanonicalRow(
                source=str(card["source"]),
                source_listing_id=listing_id,
                listing_url=str(card["listing_url"]),
                crawl_timestamp=_parse_timestamp(card["crawl_timestamp_raw"]),
                published_at=_string_or_none(card["published_at_raw"]),
                title_raw=_string_or_none(card["title_raw"]),
                asking_price_vnd=price,
                asking_price_log=math.log(price)
                if included and price and price > 0
                else None,
                area_m2=area,
                bedrooms=_int_or_none(card["bedrooms"]),
                bathrooms=_int_or_none(card["bathrooms"]),
                location_raw=_string_or_none(card["location_raw"]),
                district=normalize_district(card["location_raw"]),
                asking_price_per_m2=price_per_m2,
                card_parser_version=_string_or_none(card["parser_version"]),
                detail_parser_version=(
                    _string_or_none(detail["parser_version"]) if detail else None
                ),
                has_detail_validation=detail is not None,
                listing_type=listing_type,
                out_of_scope_candidate=out_of_scope,
                quality_status=status,
                exclusion_reasons=exclusion_reasons,
                primary_exclusion_reason=(
                    _primary_reason(exclusion_reasons) if not included else None
                ),
                quality_flags=card_flags,
                detail_quality_flags=detail_flags,
            )
        )
    return tuple(rows)


def build_quality_report(
    rows: tuple[CanonicalRow, ...],
    *,
    source_cards: Path,
    source_quality: Path,
    source_detail: Path | None,
    generated_at: datetime,
) -> dict[str, Any]:
    """Create the canonical attrition, EDA, and audit report."""

    included = [row for row in rows if row.included]
    raw = len(rows)
    by_reason = Counter(reason for row in rows for reason in row.exclusion_reasons)
    primary = Counter(
        row.primary_exclusion_reason
        for row in rows
        if row.primary_exclusion_reason is not None
    )
    valid_price = [row for row in rows if _valid_price(row.asking_price_vnd)]
    valid_area = [row for row in rows if _valid_area(row.area_m2)]
    core = [row for row in rows if _core_complete(row)]
    funnel = {
        "raw_card_rows": raw,
        "unique_source_ids": len({row.source_listing_id for row in rows}),
        "valid_normalized_price": len(valid_price),
        "valid_normalized_area": len(valid_area),
        "core_feature_complete": len(core),
        "after_exclude_clear_out_of_scope": sum(
            _survives_until(row, {"OUT_OF_SCOPE"}) for row in core
        ),
        "after_exclude_clear_project_ad": sum(
            _survives_until(row, {"OUT_OF_SCOPE", "PROJECT_AD"}) for row in core
        ),
        "after_exclude_clear_multi_unit": sum(
            _survives_until(row, {"OUT_OF_SCOPE", "PROJECT_AD", "MULTI_UNIT"})
            for row in core
        ),
        "after_exclude_target_invalid": sum(
            _survives_until(
                row,
                {
                    "OUT_OF_SCOPE",
                    "PROJECT_AD",
                    "MULTI_UNIT",
                    "PARSER_ERROR",
                    "MISSING_REQUIRED_FIELD",
                    "SEMANTIC_UNCERTAIN",
                },
            )
            for row in core
        ),
        "canonical_v0_1_rows": len(included),
    }
    distributions = {
        "asking_price_vnd": _distribution(row.asking_price_vnd for row in included),
        "area_m2": _distribution(row.area_m2 for row in included),
        "asking_price_per_m2": _distribution(
            row.asking_price_per_m2 for row in included
        ),
    }
    return {
        "dataset_version": DATASET_VERSION,
        "generated_at_utc": generated_at.isoformat(),
        "source_artifacts": {
            "cards": str(source_cards),
            "quality": str(source_quality),
            "detail_semantic": str(source_detail) if source_detail else None,
        },
        "row_counts": {
            "audit_rows": raw,
            "canonical_rows": len(included),
            "included_card_only": sum(
                row.quality_status == "INCLUDED_CARD_ONLY" for row in included
            ),
            "included_validated_detail": sum(
                row.quality_status == "INCLUDED_VALIDATED_DETAIL" for row in included
            ),
            "uncertain_but_core_usable": sum(
                row.quality_status == "UNCERTAIN_BUT_CORE_USABLE" for row in included
            ),
            "excluded": raw - len(included),
        },
        "attrition_funnel": funnel,
        "exclusion_reasons": {
            reason: {
                "count": count,
                "rate_of_raw": count / raw if raw else 0.0,
                "primary_count": primary[reason],
            }
            for reason, count in sorted(by_reason.items())
        },
        "quality_status_counts": dict(
            sorted(Counter(row.quality_status for row in rows).items())
        ),
        "eda": {
            "district_distribution": _frequency(row.district for row in included),
            "bedrooms_distribution": _frequency(row.bedrooms for row in included),
            "bathrooms_distribution": _frequency(row.bathrooms for row in included),
            "published_at_distribution": _frequency(
                row.published_at for row in included
            ),
            "distributions": distributions,
            "missingness": _missingness(included),
            "outlier_counts": {
                "quality_flagged_rows": sum(bool(row.quality_flags) for row in rows),
                "detail_flagged_rows": sum(
                    bool(row.detail_quality_flags) for row in rows
                ),
                "asking_price_per_m2_missing": sum(
                    row.asking_price_per_m2 is None for row in included
                ),
            },
        },
        "target_definition": (
            "Hanoi apartment asking price, not transaction price or fair market value"
        ),
        "limitations": [
            "Card-only rows do not receive inferred detail semantic labels.",
            (
                "The 30 detail validations inform conservative rules but do not "
                "label the other rows."
            ),
            "Mogi source-listing IDs are not physical-property entity resolution.",
            "The split used later is an MVP diagnostic split, not temporal validation.",
        ],
        "parser_versions": {
            "card": CARD_PARSER_VERSION,
            "detail": DETAIL_PARSER_VERSION,
        },
    }


def write_canonical_parquet(
    rows: tuple[CanonicalRow, ...], path: Path, *, included_only: bool
) -> None:
    """Write canonical rows or the full audit view to Parquet."""

    selected = [row for row in rows if row.included] if included_only else list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        ("source", "VARCHAR"),
        ("source_listing_id", "VARCHAR"),
        ("listing_url", "VARCHAR"),
        ("crawl_timestamp", "TIMESTAMPTZ"),
        ("published_at", "VARCHAR"),
        ("title_raw", "VARCHAR"),
        ("asking_price_vnd", "BIGINT"),
        ("asking_price_log", "DOUBLE"),
        ("area_m2", "DOUBLE"),
        ("bedrooms", "INTEGER"),
        ("bathrooms", "INTEGER"),
        ("location_raw", "VARCHAR"),
        ("district", "VARCHAR"),
        ("asking_price_per_m2", "DOUBLE"),
        ("card_parser_version", "VARCHAR"),
        ("detail_parser_version", "VARCHAR"),
        ("has_detail_validation", "BOOLEAN"),
        ("listing_type", "VARCHAR"),
        ("out_of_scope_candidate", "BOOLEAN"),
        ("quality_status", "VARCHAR"),
        ("exclusion_reasons", "VARCHAR"),
        ("primary_exclusion_reason", "VARCHAR"),
        ("quality_flags", "VARCHAR"),
        ("detail_quality_flags", "VARCHAR"),
    )
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE canonical ("
            + ", ".join(f"{name} {kind}" for name, kind in columns)
            + ")"
        )
        if selected:
            placeholders = ", ".join("?" for _ in columns)
            connection.executemany(
                f"INSERT INTO canonical VALUES ({placeholders})",
                [_parquet_row(row) for row in selected],
            )
        connection.execute(
            "COPY canonical TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
            [str(path.resolve())],
        )


def _parquet_row(row: CanonicalRow) -> tuple[Any, ...]:
    return (
        row.source,
        row.source_listing_id,
        row.listing_url,
        row.crawl_timestamp,
        row.published_at,
        row.title_raw,
        row.asking_price_vnd,
        row.asking_price_log,
        row.area_m2,
        row.bedrooms,
        row.bathrooms,
        row.location_raw,
        row.district,
        row.asking_price_per_m2,
        row.card_parser_version,
        row.detail_parser_version,
        row.has_detail_validation,
        row.listing_type,
        row.out_of_scope_candidate,
        row.quality_status,
        json.dumps(row.exclusion_reasons, ensure_ascii=False),
        row.primary_exclusion_reason,
        json.dumps(row.quality_flags, ensure_ascii=False),
        json.dumps(row.detail_quality_flags, ensure_ascii=False),
    )


def _detail_flags(detail: dict[str, Any] | None) -> tuple[str, ...]:
    if not detail:
        return ()
    values: list[str] = []
    for key in ("failure_reasons_json",):
        raw = detail.get(key)
        if raw:
            try:
                values.extend(str(value) for value in json.loads(raw))
            except (TypeError, ValueError):
                values.append("detail_flag_parse_error")
    return tuple(dict.fromkeys(values))


def _primary_reason(reasons: tuple[str, ...]) -> str | None:
    priority = (
        "OUT_OF_SCOPE",
        "PROJECT_AD",
        "MULTI_UNIT",
        "PARSER_ERROR",
        "MISSING_REQUIRED_FIELD",
        "SEMANTIC_UNCERTAIN",
        "OTHER",
    )
    return next((reason for reason in priority if reason in reasons), None)


def _survives_until(row: CanonicalRow, exclusions: set[str]) -> int:
    return int(not any(reason in exclusions for reason in row.exclusion_reasons))


def _core_complete(row: CanonicalRow) -> bool:
    return (
        _valid_price(row.asking_price_vnd)
        and _valid_area(row.area_m2)
        and row.bedrooms is not None
        and 1 <= row.bedrooms <= 6
        and row.bathrooms is not None
        and 1 <= row.bathrooms <= 6
        and "malformed_listing" not in row.quality_flags
    )


def _valid_price(value: int | None) -> bool:
    return value is not None and 200_000_000 <= value <= 500_000_000_000


def _valid_area(value: float | None) -> bool:
    return value is not None and 10 <= value <= 500


def _distribution(values: Any) -> dict[str, float | int | None]:
    ordered = sorted(float(value) for value in values if value is not None)
    if not ordered:
        return {
            name: None
            for name in ("min", "p10", "p25", "median", "mean", "p75", "p90", "max")
        }
    return {
        "min": _number(ordered[0]),
        "p10": _number(_percentile(ordered, 0.10)),
        "p25": _number(_percentile(ordered, 0.25)),
        "median": _number(_percentile(ordered, 0.50)),
        "mean": _number(sum(ordered) / len(ordered)),
        "p75": _number(_percentile(ordered, 0.75)),
        "p90": _number(_percentile(ordered, 0.90)),
        "max": _number(ordered[-1]),
    }


def _percentile(values: list[float], fraction: float) -> float:
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def _number(value: float) -> float | int:
    return int(value) if value.is_integer() else round(value, 3)


def _frequency(values: Any) -> dict[str, int]:
    return dict(
        sorted(
            Counter(
                str(value) if value is not None else "<missing>" for value in values
            ).items()
        )
    )


def _missingness(rows: list[CanonicalRow]) -> dict[str, int]:
    names = ("asking_price_vnd", "area_m2", "bedrooms", "bathrooms", "district")
    return {name: sum(getattr(row, name) is None for row in rows) for name in names}


def _string_or_none(value: Any) -> str | None:
    return str(value) if value is not None else None


def _parse_timestamp(value: Any) -> datetime:
    if value is None:
        raise ValueError("crawl timestamp is required")
    parsed = datetime.fromisoformat(str(value).replace(" ", "T"))
    return parsed.astimezone(UTC)


def _int_or_none(value: Any) -> int | None:
    return int(value) if value is not None else None


def _float_or_none(value: Any) -> float | None:
    return float(value) if value is not None else None
