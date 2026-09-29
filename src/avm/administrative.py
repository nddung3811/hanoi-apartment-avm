"""Versioned administrative-name mappings with explicit review status.

This module stores claims; it never infers a mapping from a project or ward
name.  Ambiguous mappings are returned as review-required records instead of
silently selecting one canonical name.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

ADMINISTRATIVE_MAPPING_SCHEMA_VERSION = "vn-administrative-mapping-v1"
REVIEW_STATUSES = frozenset(
    {
        "PENDING",
        "REVIEW",
        "ACCEPTED",
        "REJECTED",
        "MAPPING_REVIEW_REQUIRED",
        "CONFLICT_UNRESOLVED",
    }
)


class AdministrativeMappingError(ValueError):
    """Raised when an administrative mapping record violates its contract."""


@dataclass(frozen=True, slots=True)
class AdministrativeMapping:
    """One versioned claim about one raw administrative name."""

    raw_name: str
    normalized_name: str | None
    administrative_version: str
    effective_from: str | None
    effective_to: str | None
    mapping_method: str
    confidence: float | None
    source: str
    review_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_mapping_record(record: dict[str, Any]) -> AdministrativeMapping:
    """Validate an explicit mapping claim without changing its meaning."""

    required = {
        "raw_name",
        "normalized_name",
        "administrative_version",
        "effective_from",
        "effective_to",
        "mapping_method",
        "confidence",
        "source",
        "review_status",
    }
    missing = sorted(required - record.keys())
    if missing:
        raise AdministrativeMappingError(
            f"Missing administrative mapping fields: {', '.join(missing)}"
        )
    for field in ("raw_name", "administrative_version", "mapping_method", "source"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise AdministrativeMappingError(f"{field} must be a non-empty string")
    if not isinstance(record["review_status"], str) or (
        record["review_status"] not in REVIEW_STATUSES
    ):
        raise AdministrativeMappingError(
            f"review_status must be one of {sorted(REVIEW_STATUSES)}"
        )
    confidence = record["confidence"]
    if confidence is not None and (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        raise AdministrativeMappingError(
            "confidence must be null or a number in [0, 1]"
        )
    for field in ("normalized_name", "effective_from", "effective_to"):
        if record[field] is not None and not isinstance(record[field], str):
            raise AdministrativeMappingError(f"{field} must be null or a string")
    return AdministrativeMapping(
        raw_name=record["raw_name"].strip(),
        normalized_name=(
            record["normalized_name"].strip()
            if record["normalized_name"] is not None
            else None
        ),
        administrative_version=record["administrative_version"].strip(),
        effective_from=record["effective_from"],
        effective_to=record["effective_to"],
        mapping_method=record["mapping_method"].strip(),
        confidence=float(confidence) if confidence is not None else None,
        source=record["source"].strip(),
        review_status=record["review_status"],
    )


def build_mapping_registry(
    records: list[dict[str, Any]],
) -> list[AdministrativeMapping]:
    """Validate records and mark same-version conflicting claims for review.

    A raw name may have multiple historical mappings, but two different
    normalized names under the same administrative version are ambiguous.
    Such records retain their raw/source evidence and are returned as REVIEW
    with no selected normalized name.
    """

    validated = [validate_mapping_record(record) for record in records]
    grouped: dict[tuple[str, str], set[str]] = {}
    for record in validated:
        if record.normalized_name is not None:
            grouped.setdefault(
                (record.raw_name, record.administrative_version), set()
            ).add(record.normalized_name)
    ambiguous = {key for key, names in grouped.items() if len(names) > 1}
    result: list[AdministrativeMapping] = []
    for record in validated:
        key = (record.raw_name, record.administrative_version)
        if key in ambiguous:
            result.append(
                AdministrativeMapping(
                    **{
                        **record.to_dict(),
                        "normalized_name": None,
                        "confidence": None,
                        "review_status": "REVIEW",
                    }
                )
            )
        else:
            result.append(record)
    return result
