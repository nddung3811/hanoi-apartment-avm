"""Typed semantic records produced from immutable raw snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class PriceSemantics(StrEnum):
    """Meaning retained alongside a normalized price value."""

    EXACT_TOTAL = "EXACT_TOTAL"
    UNIT_PRICE = "UNIT_PRICE"
    FROM_PRICE = "FROM_PRICE"
    PRICE_RANGE = "PRICE_RANGE"
    NEGOTIABLE = "NEGOTIABLE"
    MISSING = "MISSING"
    AMBIGUOUS = "AMBIGUOUS"


class AreaSemantics(StrEnum):
    """Meaning retained alongside a normalized area value."""

    EXACT = "EXACT"
    RANGE = "RANGE"
    MISSING = "MISSING"
    AMBIGUOUS = "AMBIGUOUS"


class AreaBasis(StrEnum):
    """Measurement basis when explicitly known."""

    GROSS = "GROSS"
    NET = "NET"
    CARPET = "CARPET"
    UNKNOWN = "UNKNOWN"


class ListingSemanticClass(StrEnum):
    """Rule-based hypothesis about the listing's unit of observation."""

    SINGLE_UNIT = "SINGLE_UNIT"
    MULTI_UNIT = "MULTI_UNIT"
    PROJECT_AD = "PROJECT_AD"
    UNCERTAIN = "UNCERTAIN"


class ComparisonResult(StrEnum):
    """Relationship between a structured field and free-text mentions."""

    MATCH = "MATCH"
    MULTIPLE_VALUES = "MULTIPLE_VALUES"
    CONFLICT = "CONFLICT"
    NOT_MENTIONED = "NOT_MENTIONED"


@dataclass(frozen=True, slots=True)
class PriceNormalization:
    """Normalized price while preserving non-scalar semantics."""

    value_vnd: int | None
    semantics: PriceSemantics
    range_min_vnd: int | None = None
    range_max_vnd: int | None = None


@dataclass(frozen=True, slots=True)
class AreaNormalization:
    """Normalized area while preserving range and measurement basis."""

    value_m2: float | None
    semantics: AreaSemantics
    basis: AreaBasis = AreaBasis.UNKNOWN
    range_min_m2: float | None = None
    range_max_m2: float | None = None
    gross_m2: float | None = None
    net_m2: float | None = None


@dataclass(frozen=True, slots=True)
class ListingClassification:
    """Rule output with inspectable evidence rather than an opaque label."""

    predicted_class: ListingSemanticClass
    confidence: float
    reason_flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ParsedListing:
    """One versioned semantic parse of one immutable source snapshot."""

    snapshot_id: str
    payload_sha256: str
    parser_version: str
    source: str
    source_listing_id: str | None
    url: str
    crawl_timestamp: datetime
    published_at_raw: str | None
    title_raw: str | None
    description_raw: str | None
    main_listing_text_raw: str | None
    price_raw: str | None
    area_raw: str | None
    bedrooms_raw: str | None
    bathrooms_raw: str | None
    project_raw: str | None
    project_name_raw: str | None
    project_url: str | None
    project_id_raw: str | None
    project_source: str | None
    developer_raw: str | None
    project_location_raw: str | None
    project_year_raw: str | None
    project_attributes: tuple[tuple[str, str], ...]
    location_raw: str | None
    latitude: float | None
    longitude: float | None
    coordinate_source: str | None
    coordinate_valid: bool
    coordinate_hanoi_plausible: bool | None
    raw_attributes: tuple[tuple[str, str], ...]
    price: PriceNormalization
    area: AreaNormalization
    bedrooms: int | None
    potential_bedrooms: int | None
    bathrooms: int | None
    listing_classification: ListingClassification
    out_of_scope_candidate: bool
    out_of_scope_reasons: tuple[str, ...]
    price_text_audit: ComparisonResult
    area_text_audit: ComparisonResult
    bedroom_text_audit: ComparisonResult
    bathroom_text_audit: ComparisonResult
    price_mentions_raw: tuple[str, ...]
    area_mentions_raw: tuple[str, ...]
    bedroom_mentions: tuple[int, ...]
    bathroom_mentions: tuple[int, ...]
    price_compatibility_reasons: tuple[str, ...]
    failure_reasons: tuple[str, ...]
