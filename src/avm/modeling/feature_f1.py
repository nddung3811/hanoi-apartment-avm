"""Build leak-safe F1 listing/project feature views for a frozen AVM cohort.

The module only emits explicitly normalized categorical/claim features plus a
train-only project support count. Source text, asking prices, URLs, project
scale/year fields, and spatial features are intentionally never projected.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from typing import Any

FEATURE_F1A = (
    "listing_floor_claim",
    "listing_furnishing_claim",
    "listing_legal_claim",
    "listing_entrance_orientation",
    "listing_balcony_orientation",
    "area_basis",
)
FEATURE_F1B_EXTRA = (
    "project_id",
    "project_building_tower_key",
    "train_project_cluster_support_log1p",
)
FEATURE_F1B = FEATURE_F1A + FEATURE_F1B_EXTRA
PARTITION_ORDER = ("train", "validation", "test")

_PRICE_OR_URL_RE = re.compile(
    r"(?:https?://|www\.|batdongsan\.com\.vn|"
    r"\d[\d.,]*\s*(?:ty|ti|trieu|tr|vnd|dong|usd)|"
    r"\b(?:ty|ti|trieu|tr|vnd|dong|usd)\s*\d)",
    re.IGNORECASE,
)
_FLOOR_NUMBER_RE = re.compile(r"^(?:tang|lau|floor|level)\s*(\d{1,3})$")
_PLAIN_FLOOR_RE = re.compile(r"^(\d{1,3})$")
_BASEMENT_RE = re.compile(r"^(?:ham|basement|b)\s*[- ]?([1-9])$")
_TOWER_LABEL_RE = re.compile(
    r"\b(?P<label>toa|thap|tower|block|building)\s*"
    r"(?:so\s*)?[:#-]?\s*"
    r"(?P<code>[a-z]{0,4}\d{0,4}(?:[-/.]\d{1,4})?|[a-z]{1,4})\b",
    re.IGNORECASE,
)
_TOWER_CODE_ONLY_RE = re.compile(r"^(?:[a-z]{1,4}\d{0,4}|\d{1,3})(?:[-/.]\d{1,4})?$")
_AREA_NUMBER = r"\d{1,5}(?:[.,]\d{1,3})?"
_AREA_UNIT = r"m\s*(?:2|²)"
_AREA_BASIS_PAIR_RE = re.compile(
    rf"(?P<a>{_AREA_NUMBER})\s*/\s*(?P<b>{_AREA_NUMBER})\s*{_AREA_UNIT}"
    r"\s*\(\s*(?P<la>tim\s*tuong|thong\s*thuy|gross|net)\s*/\s*"
    r"(?P<lb>tim\s*tuong|thong\s*thuy|gross|net)\s*\)"
)
_AREA_LABEL_AFTER_RE = re.compile(
    rf"(?P<area>{_AREA_NUMBER})\s*{_AREA_UNIT}\s*"
    r"(?:\(\s*)?(?P<label>tim\s*tuong|thong\s*thuy|gross|net|carpet)"
    r"(?:\s*\))?"
)
_AREA_LABEL_BEFORE_RE = re.compile(
    rf"(?P<label>tim\s*tuong|thong\s*thuy|gross|net|carpet)\s*"
    rf"(?:la\s*)?(?P<area>{_AREA_NUMBER})\s*{_AREA_UNIT}"
)

_ORIENTATION = {
    "n": "N",
    "north": "N",
    "bac": "N",
    "ne": "NE",
    "northeast": "NE",
    "dong bac": "NE",
    "e": "E",
    "east": "E",
    "dong": "E",
    "se": "SE",
    "southeast": "SE",
    "dong nam": "SE",
    "s": "S",
    "south": "S",
    "nam": "S",
    "sw": "SW",
    "southwest": "SW",
    "tay nam": "SW",
    "w": "W",
    "west": "W",
    "tay": "W",
    "nw": "NW",
    "northwest": "NW",
    "tay bac": "NW",
}


def _fold(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", plain.replace("đ", "d").strip())


def _unsafe_source_text(value: Any) -> bool:
    return isinstance(value, str) and bool(_PRICE_OR_URL_RE.search(_fold(value)))


def normalize_floor_claim(value: Any) -> tuple[int | str | None, str, str]:
    """Normalize a listing's floor claim; qualitative bands stay categorical."""
    if value is None or not str(value).strip():
        return None, "missing_source_value", "none"
    if not isinstance(value, str | int | float) or isinstance(value, bool):
        return None, "unsupported_source_value", "none"
    raw = str(value).strip()
    if _unsafe_source_text(raw):
        return None, "source_value_contains_price_or_url", "none"
    text = _fold(raw).strip(" .,:;()")
    match = _PLAIN_FLOOR_RE.fullmatch(text) or _FLOOR_NUMBER_RE.fullmatch(text)
    if match:
        number = int(match.group(1))
        if 0 <= number <= 150:
            return number, "source_listing_floor_number", "medium"
        return None, "floor_number_out_of_range", "none"
    if text in {"tret", "tang tret", "ground floor", "ground"}:
        return "ground", "source_listing_ground_floor_claim", "medium"
    if text in {"tang lung", "lung", "mezzanine"}:
        return "mezzanine", "source_listing_mezzanine_claim", "medium"
    basement = _BASEMENT_RE.fullmatch(text)
    if basement:
        return (
            f"basement_{int(basement.group(1))}",
            "source_listing_basement_claim",
            "medium",
        )
    if text in {"cao", "tang cao", "high", "high floor"}:
        return "high_unspecified", "source_listing_qualitative_floor_band", "low"
    if text in {"trung", "trung binh", "mid", "middle"}:
        return "middle_unspecified", "source_listing_qualitative_floor_band", "low"
    if text in {"thap", "tang thap", "low", "low floor"}:
        return "low_unspecified", "source_listing_qualitative_floor_band", "low"
    return None, "unresolved_unsupported_floor_claim", "none"


def normalize_furnishing_claim(value: Any) -> tuple[str | None, str, str]:
    """Map a structured listing furniture field to a small unverified category."""
    if value is None or not str(value).strip():
        return None, "missing_source_value", "none"
    if not isinstance(value, str) or _unsafe_source_text(value):
        return None, "source_value_contains_price_or_url", "none"
    text = _fold(value).strip(" .,:;()")
    categories: set[str] = set()
    if any(
        term in text
        for term in (
            "khong noi that",
            "chua co noi that",
            "ban giao tho",
            "unfurnished",
        )
    ):
        categories.add("unfurnished")
    if any(
        term in text
        for term in ("day du", "full noi that", "full do", "fully furnished")
    ):
        categories.add("fully_furnished")
    if any(term in text for term in ("noi that co ban", "co ban", "basic furniture")):
        categories.add("basic_furnishing")
    if any(
        term in text for term in ("mot phan", "partial furniture", "noi that mot phan")
    ):
        categories.add("partially_furnished")
    if "noi that cao cap" in text and not categories:
        categories.add("furnished_unspecified")
    if text in {"full", "furnished", "co noi that", "noi that"}:
        categories.add("furnished_unspecified")
    if len(categories) == 1:
        return next(iter(categories)), "source_listing_furnishing_claim", "medium"
    if len(categories) > 1:
        return None, "conflicting_furnishing_claims", "none"
    return None, "unresolved_unsupported_furnishing_claim", "none"


def normalize_legal_claim(value: Any) -> tuple[list[str] | None, str, str]:
    """Normalize advertised legal wording without asserting verified legality."""
    if value is None or not str(value).strip():
        return None, "missing_source_value", "none"
    if not isinstance(value, str) or _unsafe_source_text(value):
        return None, "source_value_contains_price_or_url", "none"
    text = _fold(value).strip(" .,:;()")
    claims: set[str] = set()
    pending = any(
        term in text
        for term in ("dang cho so", "cho cap so", "cho ra so", "dang lam so")
    )
    no_certificate = any(
        term in text
        for term in ("khong co so", "chua co so", "khong co giay chung nhan")
    )
    if pending:
        claims.add("pending_certificate_claim")
    if no_certificate and not pending:
        claims.add("no_certificate_claim")
    if any(term in text for term in ("so chung", "dong so huu")):
        claims.add("shared_certificate_claim")
    if (
        any(term in text for term in ("so do", "so hong", "giay chung nhan"))
        and not pending
        and not no_certificate
    ):
        claims.add("certificate_claim")
    if any(term in text for term in ("hop dong mua ban", "hdmb")):
        claims.add("sale_contract_claim")
    if any(term in text for term in ("hop dong chuyen nhuong", "chuyen nhuong")):
        claims.add("transfer_contract_claim")
    if (
        any(
            term in text
            for term in ("phap ly day du", "giay to day du", "legal status")
        )
        and not claims
    ):
        claims.add("general_legal_claim")
    if not claims:
        return None, "unresolved_unsupported_legal_claim", "none"
    return sorted(claims), "ad_claim_only_unverified", "medium"


def normalize_orientation(value: Any) -> tuple[str | None, str, str]:
    """Normalize one unambiguous compass direction from a listing field."""
    if value is None or not str(value).strip():
        return None, "missing_source_value", "none"
    if not isinstance(value, str) or _unsafe_source_text(value):
        return None, "source_value_contains_price_or_url", "none"
    text = _fold(value).strip(" .,:;()")
    direction = _ORIENTATION.get(text)
    if direction:
        return direction, "source_listing_compass_claim", "high"
    return None, "unresolved_unsupported_orientation_claim", "none"


def normalize_building_tower_claim(value: Any) -> tuple[str | None, str, str]:
    """Extract one explicit building/tower code, never a project name."""
    if value is None or not str(value).strip():
        return None, "missing_source_value", "none"
    if not isinstance(value, str) or _unsafe_source_text(value):
        return None, "source_value_contains_price_or_url", "none"
    text = _fold(value)
    matches = list(_TOWER_LABEL_RE.finditer(text))
    if matches:
        codes = {(match.group("label"), match.group("code")) for match in matches}
        distinct = {f"{label}:{code.upper()}" for label, code in codes}
        if len(distinct) == 1:
            return (
                next(iter(distinct)),
                "explicit_listing_building_tower_code",
                "medium",
            )
        return None, "multiple_building_tower_codes", "none"
    if _TOWER_CODE_ONLY_RE.fullmatch(text.strip(" .,:;()")):
        return (
            f"code:{text.strip().upper()}",
            "structured_building_tower_code",
            "medium",
        )
    return None, "unresolved_unsupported_building_tower_claim", "none"


class _VisibleText(HTMLParser):
    """Collect visible HTML text while ignoring script/style payloads."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() in {"script", "style", "noscript"}:
            self._hidden += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "noscript"} and self._hidden:
            self._hidden -= 1

    def handle_data(self, data: str) -> None:
        if not self._hidden and data.strip():
            self.parts.append(data)


def _decimal_area(raw: str) -> Decimal | None:
    value = raw.strip()
    if "," in value and "." in value:
        decimal = "," if value.rfind(",") > value.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        value = value.replace(thousands, "").replace(decimal, ".")
    elif "," in value or "." in value:
        separator = "," if "," in value else "."
        left, right = value.split(separator, maxsplit=1)
        value = left + right if len(right) == 3 else left + "." + right
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


def _basis_label(raw: str) -> str:
    label = re.sub(r"\s+", " ", raw.strip())
    if label in {"tim tuong", "gross"}:
        return "gross"
    if label in {"thong thuy", "net"}:
        return "net"
    if label == "carpet":
        return "carpet"
    return ""


def _decimal_text(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def extract_area_basis_mentions_from_html(html_text: str) -> list[tuple[str, str]]:
    """Return only numeric-area/basis pairs; never return source text excerpts."""
    parser = _VisibleText()
    parser.feed(html_text)
    text = _fold(" ".join(parser.parts))
    mentions: set[tuple[str, str]] = set()
    for match in _AREA_BASIS_PAIR_RE.finditer(text):
        first = _decimal_area(match.group("a"))
        second = _decimal_area(match.group("b"))
        basis_a = _basis_label(match.group("la"))
        basis_b = _basis_label(match.group("lb"))
        if first is not None and basis_a:
            mentions.add((_decimal_text(first), basis_a))
        if second is not None and basis_b:
            mentions.add((_decimal_text(second), basis_b))
    for pattern in (_AREA_LABEL_AFTER_RE, _AREA_LABEL_BEFORE_RE):
        for match in pattern.finditer(text):
            area = _decimal_area(match.group("area"))
            basis = _basis_label(match.group("label"))
            if area is not None and basis:
                mentions.add((_decimal_text(area), basis))
    return sorted(mentions)


def resolve_area_basis(
    mentions: list[tuple[str, str]], area_m2: Any
) -> tuple[str | None, str, str]:
    """Accept only one explicit basis label matched to this row's area."""
    if area_m2 is None or isinstance(area_m2, bool):
        return None, "observation_area_missing", "none"
    try:
        area = Decimal(str(area_m2))
    except InvalidOperation:
        return None, "observation_area_invalid", "none"
    matches: set[str] = set()
    for mentioned_area, basis in mentions:
        try:
            source_area = Decimal(mentioned_area)
        except InvalidOperation:
            continue
        if abs(source_area - area) <= Decimal("0.05"):
            matches.add(basis)
    if len(matches) == 1:
        return (
            next(iter(matches)),
            "explicit_area_basis_matched_to_observation_area",
            "high",
        )
    if len(matches) > 1:
        return None, "conflicting_area_basis_for_observation_area", "none"
    return None, "no_explicit_area_basis_for_observation_area", "none"


def _unique_rows(rows: Any, label: str) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list):
        raise ValueError(f"{label} records must be a list")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label} rows must be objects")
        observation_id = row.get("observation_id")
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError(f"{label} has a missing observation_id")
        if observation_id in result:
            raise ValueError(f"{label} has duplicate observation_id: {observation_id}")
        result[observation_id] = row
    return result


def cohort_membership(
    cohort: dict[str, Any],
) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    """Read B partition IDs and the nested A membership without re-splitting."""
    raw = cohort.get("partitions")
    if not isinstance(raw, dict):
        raise ValueError("Cohort partitions are missing")
    b_by_partition: dict[str, list[str]] = {}
    a_by_partition: dict[str, set[str]] = {}
    seen_b: set[str] = set()
    for partition in PARTITION_ORDER:
        block = raw.get(partition)
        if not isinstance(block, dict):
            raise ValueError(f"Cohort partition is missing: {partition}")
        b_ids = block.get("b_ids")
        a_ids = block.get("a_ids")
        if not isinstance(b_ids, list) or not isinstance(a_ids, list):
            raise ValueError(f"Cohort A/B IDs are missing: {partition}")
        if any(not isinstance(item, str) or not item for item in b_ids + a_ids):
            raise ValueError(f"Cohort has invalid IDs: {partition}")
        if len(b_ids) != len(set(b_ids)) or len(a_ids) != len(set(a_ids)):
            raise ValueError(f"Cohort has duplicate A/B IDs: {partition}")
        if not set(a_ids).issubset(set(b_ids)):
            raise ValueError(f"Cohort A IDs are not a subset of B: {partition}")
        if seen_b & set(b_ids):
            raise ValueError("Cohort B partitions overlap")
        seen_b.update(b_ids)
        b_by_partition[partition] = list(b_ids)
        a_by_partition[partition] = set(a_ids)
    if len(seen_b) != cohort.get("eligible_rows"):
        raise ValueError("Cohort B IDs do not match eligible_rows")
    return b_by_partition, a_by_partition


def _feature(
    value: Any,
    *,
    source: str,
    confidence: str,
    resolution_status: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "value": value,
        "source": source,
        "confidence": confidence,
        "resolution_status": resolution_status,
        "evidence": evidence,
    }


def _listing_evidence(
    observation_id: str,
    candidate: dict[str, Any],
    source_field: str,
    snapshot_ref: dict[str, Any],
    candidate_dataset_sha256: str,
) -> dict[str, Any]:
    evidence = {
        "source_observation_id": observation_id,
        "source_listing_id": str(candidate.get("source_listing_id") or ""),
        "source_field": source_field,
        "candidate_dataset_sha256": candidate_dataset_sha256,
        "snapshot_path": snapshot_ref.get("path"),
        "snapshot_sha256": snapshot_ref.get("sha256"),
        "snapshot_hash_verified": snapshot_ref.get("verified") is True,
    }
    evidence["evidence_id"] = _evidence_sha256(evidence)
    return evidence


def _evidence_sha256(evidence: dict[str, Any]) -> str:
    raw = json.dumps(
        evidence, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _field_result(
    candidate: dict[str, Any],
    *,
    field: str,
    normalizer: Any,
    snapshot_ref: dict[str, Any],
    observation_id: str,
    candidate_dataset_sha256: str,
    conflict_values: list[Any] | None = None,
) -> dict[str, Any]:
    evidence = _listing_evidence(
        observation_id, candidate, field, snapshot_ref, candidate_dataset_sha256
    )
    source = "candidate_listing_field_with_verified_local_snapshot"
    if conflict_values:
        return _feature(
            None,
            source=source,
            confidence="none",
            resolution_status="listing_source_conflict",
            evidence={**evidence, "conflicting_normalized_values": conflict_values},
        )
    value, status, confidence = normalizer(candidate.get(field))
    if snapshot_ref.get("verified") is not True:
        return _feature(
            None,
            source="candidate_listing_field",
            confidence="none",
            resolution_status="listing_snapshot_unverified",
            evidence=evidence,
        )
    return _feature(
        value,
        source=source,
        confidence=confidence,
        resolution_status=status,
        evidence=evidence,
    )


def _project_identity(
    candidate: dict[str, Any],
    *,
    snapshot_ref: dict[str, Any],
    listing_ref: dict[str, Any],
    observation_id: str,
    candidate_dataset_sha256: str,
) -> tuple[str | None, str, str, dict[str, Any]]:
    raw_id = candidate.get("project_id")
    metadata = candidate.get("project_metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    metadata_provenance = metadata.get("provenance")
    metadata_provenance = (
        metadata_provenance if isinstance(metadata_provenance, dict) else {}
    )
    source_id = str(metadata.get("source_project_id") or "")
    if not source_id:
        source_id = str(metadata_provenance.get("source_project_id") or "")
    expected = f"batdongsan:pj{source_id}" if source_id.isdigit() else None
    candidate_confidence = candidate.get("project_match_confidence")
    project_match_ok = (
        isinstance(raw_id, str)
        and raw_id == expected
        and candidate.get("project_match_method") == "explicit_project_href"
        and candidate_confidence == 1.0
        and metadata.get("source_project_id") == source_id
        and metadata_provenance.get("source_project_id") == source_id
        and snapshot_ref.get("verified") is True
        and snapshot_ref.get("sha256") == metadata_provenance.get("snapshot_sha256")
        and snapshot_ref.get("snapshot_basename")
        == metadata_provenance.get("snapshot_path")
        and listing_ref.get("verified") is True
    )
    evidence = {
        "source_observation_id": observation_id,
        "source_listing_id": str(candidate.get("source_listing_id") or ""),
        "candidate_source_field": "project_id",
        "candidate_match_method": candidate.get("project_match_method"),
        "candidate_dataset_sha256": candidate_dataset_sha256,
        "listing_snapshot_path": listing_ref.get("path"),
        "listing_snapshot_sha256": listing_ref.get("sha256"),
        "project_source_id": source_id or None,
        "project_snapshot_path": snapshot_ref.get("path"),
        "project_snapshot_sha256": snapshot_ref.get("sha256"),
        "project_record_hash_verified": snapshot_ref.get("verified") is True,
    }
    if project_match_ok:
        return (
            str(raw_id),
            "verified_explicit_project_href_and_project_record",
            "high",
            evidence,
        )
    if raw_id in (None, ""):
        status = "project_id_missing"
    elif (
        listing_ref.get("verified") is not True
        or snapshot_ref.get("verified") is not True
    ):
        status = "project_identity_source_unverified"
    else:
        status = "project_id_or_source_record_mismatch"
    return None, status, "none", evidence


def _collect_conflicts(
    rows: list[dict[str, Any]],
    normalizers: dict[str, Any],
) -> dict[tuple[str, str], list[Any]]:
    values: dict[tuple[str, str], set[str]] = defaultdict(set)
    decoded: dict[tuple[str, str], dict[str, Any]] = defaultdict(dict)
    for row in rows:
        listing_id = str(row.get("source_listing_id") or "")
        if not listing_id:
            continue
        for field, normalizer in normalizers.items():
            value, _, _ = normalizer(row.get(field))
            if value is None:
                continue
            key = (listing_id, field)
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
            values[key].add(encoded)
            decoded[key][encoded] = value
    return {
        key: [decoded[key][item] for item in sorted(encodings)]
        for key, encodings in values.items()
        if len(encodings) > 1
    }


def build_feature_f1_view(
    modeling_view: dict[str, Any],
    cohort: dict[str, Any],
    candidate_dataset: dict[str, Any],
    *,
    input_hashes: dict[str, str],
    listing_snapshot_refs: dict[str, dict[str, Any]],
    project_snapshot_refs: dict[str, dict[str, Any]],
    area_basis_resolutions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Join by observation ID, retain every B row and its frozen membership."""
    view_by_id = _unique_rows(modeling_view.get("records"), "Modeling view")
    candidate_by_id = _unique_rows(
        candidate_dataset.get("records"), "Candidate dataset"
    )
    if set(view_by_id) != set(candidate_by_id):
        raise ValueError("Modeling view and candidate observation IDs differ")
    b_by_partition, a_by_partition = cohort_membership(cohort)
    all_b = {item for values in b_by_partition.values() for item in values}
    if all_b - set(view_by_id):
        raise ValueError("Cohort contains IDs missing from modeling view")

    selected_candidates = [
        candidate_by_id[item] for p in PARTITION_ORDER for item in b_by_partition[p]
    ]
    listing_normalizers = {
        "listing_floor": normalize_floor_claim,
        "listing_furniture": normalize_furnishing_claim,
        "listing_legal_status": normalize_legal_claim,
        "listing_house_orientation": normalize_orientation,
        "listing_balcony_orientation": normalize_orientation,
        "listing_building_tower": normalize_building_tower_claim,
    }
    conflicts = _collect_conflicts(selected_candidates, listing_normalizers)
    project_ids_by_listing: dict[str, set[str]] = defaultdict(set)
    for row in selected_candidates:
        metadata = row.get("project_metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        ref = project_snapshot_refs.get(
            str(metadata.get("source_project_id") or ""), {}
        )
        listing_ref = listing_snapshot_refs.get(str(row.get("observation_id")), {})
        project_id, _, _, _ = _project_identity(
            row,
            snapshot_ref=ref,
            listing_ref=listing_ref,
            observation_id=str(row["observation_id"]),
            candidate_dataset_sha256=input_hashes["candidate_dataset_sha256"],
        )
        if project_id:
            project_ids_by_listing[str(row.get("source_listing_id") or "")].add(
                project_id
            )
    for listing_id, project_ids in project_ids_by_listing.items():
        if len(project_ids) > 1:
            conflicts[(listing_id, "project_id")] = sorted(project_ids)

    project_train_clusters: dict[str, set[str]] = defaultdict(set)
    verified_project_by_id: dict[str, str | None] = {}
    project_snapshot_by_id: dict[str, dict[str, Any]] = {}
    for partition in PARTITION_ORDER:
        for observation_id in b_by_partition[partition]:
            candidate = candidate_by_id[observation_id]
            metadata = candidate.get("project_metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            source_project_id = str(metadata.get("source_project_id") or "")
            project_ref = project_snapshot_refs.get(source_project_id, {})
            listing_ref = listing_snapshot_refs.get(observation_id, {})
            project_id, _, _, _ = _project_identity(
                candidate,
                snapshot_ref=project_ref,
                listing_ref=listing_ref,
                observation_id=observation_id,
                candidate_dataset_sha256=input_hashes["candidate_dataset_sha256"],
            )
            if (
                str(candidate.get("source_listing_id") or ""),
                "project_id",
            ) in conflicts:
                project_id = None
            verified_project_by_id[observation_id] = project_id
            project_snapshot_by_id[observation_id] = project_ref
            if partition == "train" and project_id:
                cluster_id = view_by_id[observation_id].get("property_cluster_id")
                if isinstance(cluster_id, str) and cluster_id.strip():
                    project_train_clusters[project_id].add(cluster_id)

    records: list[dict[str, Any]] = []
    source_conflicts: list[dict[str, Any]] = []
    for (listing_id, field), values in sorted(conflicts.items()):
        if field == "project_id":
            feature_name = field
        else:
            feature_name = {
                "listing_floor": "listing_floor_claim",
                "listing_furniture": "listing_furnishing_claim",
                "listing_legal_status": "listing_legal_claim",
                "listing_house_orientation": "listing_entrance_orientation",
                "listing_balcony_orientation": "listing_balcony_orientation",
                "listing_building_tower": "project_building_tower_key",
            }[field]
        conflict_evidence: list[dict[str, Any]] = []
        conflict_observation_ids: list[str] = []
        for source_row in selected_candidates:
            if str(source_row.get("source_listing_id") or "") != listing_id:
                continue
            observation_id = str(source_row["observation_id"])
            conflict_observation_ids.append(observation_id)
            if field == "project_id":
                project_metadata = source_row.get("project_metadata")
                project_metadata = (
                    project_metadata if isinstance(project_metadata, dict) else {}
                )
                project_ref = project_snapshot_refs.get(
                    str(project_metadata.get("source_project_id") or ""), {}
                )
                conflict_evidence.append(
                    {
                        "evidence_id": _evidence_sha256(
                            {
                                "observation_id": observation_id,
                                "source_listing_id": listing_id,
                                "source_field": field,
                                "project_source_id": project_metadata.get(
                                    "source_project_id"
                                ),
                                "project_snapshot_sha256": project_ref.get("sha256"),
                            }
                        ),
                        "source_observation_id": observation_id,
                        "source_field": field,
                        "candidate_dataset_sha256": input_hashes[
                            "candidate_dataset_sha256"
                        ],
                        "project_source_id": project_metadata.get("source_project_id"),
                        "project_snapshot_path": project_ref.get("path"),
                        "project_snapshot_sha256": project_ref.get("sha256"),
                        "project_snapshot_hash_verified": project_ref.get("verified")
                        is True,
                    }
                )
            else:
                source_field = field
                conflict_evidence.append(
                    _listing_evidence(
                        observation_id,
                        source_row,
                        source_field,
                        listing_snapshot_refs.get(observation_id, {}),
                        input_hashes["candidate_dataset_sha256"],
                    )
                )
        source_conflicts.append(
            {
                "source_listing_id": listing_id,
                "feature": feature_name,
                "normalized_values": values,
                "observation_ids": sorted(conflict_observation_ids),
                "evidence": conflict_evidence,
            }
        )

    for partition in PARTITION_ORDER:
        for observation_id in b_by_partition[partition]:
            candidate = candidate_by_id[observation_id]
            view_row = view_by_id[observation_id]
            for field in (
                "source_listing_id",
                "area_m2",
                "asking_price_vnd",
                "property_cluster_id",
            ):
                if candidate.get(field) != view_row.get(field):
                    raise ValueError(f"Modeling view/candidate mismatch for {field}")
            listing_ref = listing_snapshot_refs.get(observation_id, {})
            project_id = verified_project_by_id[observation_id]
            project_ref = project_snapshot_by_id[observation_id]
            listing_id = str(candidate.get("source_listing_id") or "")
            project_metadata = candidate.get("project_metadata")
            project_metadata = (
                project_metadata if isinstance(project_metadata, dict) else {}
            )
            features: dict[str, dict[str, Any]] = {}
            mapping = (
                ("listing_floor_claim", "listing_floor", normalize_floor_claim),
                (
                    "listing_furnishing_claim",
                    "listing_furniture",
                    normalize_furnishing_claim,
                ),
                ("listing_legal_claim", "listing_legal_status", normalize_legal_claim),
                (
                    "listing_entrance_orientation",
                    "listing_house_orientation",
                    normalize_orientation,
                ),
                (
                    "listing_balcony_orientation",
                    "listing_balcony_orientation",
                    normalize_orientation,
                ),
            )
            for output_name, source_field, normalizer in mapping:
                conflict_values = conflicts.get((listing_id, source_field))
                feature = _field_result(
                    candidate,
                    field=source_field,
                    normalizer=normalizer,
                    snapshot_ref=listing_ref,
                    observation_id=observation_id,
                    candidate_dataset_sha256=input_hashes["candidate_dataset_sha256"],
                    conflict_values=conflict_values,
                )
                if (
                    output_name == "listing_legal_claim"
                    and feature["value"] is not None
                ):
                    feature["evidence"]["verified_legal_status"] = False
                features[output_name] = feature

            area_result = area_basis_resolutions.get(observation_id, {})
            area_evidence = _listing_evidence(
                observation_id,
                candidate,
                "visible_listing_html.explicit_area_label_matched_to_area_m2",
                listing_ref,
                input_hashes["candidate_dataset_sha256"],
            )
            if listing_ref.get("verified") is not True:
                area_result = {
                    "value": None,
                    "status": "listing_snapshot_unverified",
                    "confidence": "none",
                }
            features["area_basis"] = _feature(
                area_result.get("value"),
                source="listing_html_explicit_area_basis",
                confidence=area_result.get("confidence", "none"),
                resolution_status=area_result.get("status", "area_basis_not_resolved"),
                evidence={
                    **area_evidence,
                    "matched_to_observation_area": area_result.get("value") is not None,
                },
            )

            project_evidence = {
                "source_observation_id": observation_id,
                "source_listing_id": listing_id,
                "candidate_dataset_sha256": input_hashes["candidate_dataset_sha256"],
                "listing_snapshot_path": listing_ref.get("path"),
                "listing_snapshot_sha256": listing_ref.get("sha256"),
                "project_snapshot_path": project_ref.get("path"),
                "project_snapshot_sha256": project_ref.get("sha256"),
                "project_source_id": str(
                    project_metadata.get("source_project_id") or ""
                )
                or None,
            }
            project_evidence["evidence_id"] = _evidence_sha256(project_evidence)
            project_status = (
                "verified_explicit_project_href_and_project_record"
                if project_id
                else (
                    "project_source_conflict"
                    if (listing_id, "project_id") in conflicts
                    else "project_id_or_source_unverified"
                )
            )
            features["project_id"] = _feature(
                project_id,
                source="explicit_listing_project_link_joined_to_verified_project_record",
                confidence="high" if project_id else "none",
                resolution_status=project_status,
                evidence=project_evidence,
            )

            tower_conflict = conflicts.get((listing_id, "listing_building_tower"))
            tower_value, tower_status, tower_confidence = (
                normalize_building_tower_claim(candidate.get("listing_building_tower"))
            )
            if tower_conflict:
                tower_value, tower_status, tower_confidence = (
                    None,
                    "listing_source_conflict",
                    "none",
                )
            elif listing_ref.get("verified") is not True:
                tower_value, tower_status, tower_confidence = (
                    None,
                    "listing_snapshot_unverified",
                    "none",
                )
            elif not project_id:
                tower_value, tower_status, tower_confidence = (
                    None,
                    "verified_project_id_required",
                    "none",
                )
            tower_key = (
                f"{project_id}::{tower_value}" if project_id and tower_value else None
            )
            features["project_building_tower_key"] = _feature(
                tower_key,
                source="listing_building_tower_category_scoped_to_verified_project",
                confidence=tower_confidence if tower_key else "none",
                resolution_status=(
                    "verified_project_scoped_tower_key" if tower_key else tower_status
                ),
                evidence={**project_evidence, "source_field": "listing_building_tower"},
            )

            support_count = (
                len(project_train_clusters.get(project_id, set()))
                if project_id
                else None
            )
            support_value = (
                math.log1p(support_count) if support_count is not None else None
            )
            features["train_project_cluster_support_log1p"] = _feature(
                support_value,
                source="distinct_property_clusters_in_frozen_train_partition_only",
                confidence="high" if support_count is not None else "none",
                resolution_status=(
                    "verified_project_seen_in_train"
                    if support_count and support_count > 0
                    else "verified_project_unseen_in_train"
                    if support_count == 0
                    else "project_id_unverified"
                ),
                evidence={
                    **project_evidence,
                    "cohort_sha256": input_hashes["snapshot_cohort_sha256"],
                    "train_distinct_cluster_count": support_count,
                    "source_cluster_ids_sha256": _string_set_sha256(
                        project_train_clusters.get(project_id, set())
                    )
                    if project_id
                    else None,
                },
            )
            records.append(
                {
                    "observation_id": observation_id,
                    "partition": partition,
                    "in_A_subset": observation_id in a_by_partition[partition],
                    "in_B_subset": True,
                    "lineage": {"source_listing_id": listing_id},
                    "base_features": {
                        "area_m2": view_row.get("area_m2"),
                        "bedrooms": view_row.get("bedrooms"),
                        "bathrooms": view_row.get("bathrooms"),
                        "city": view_row.get("city"),
                        "district": view_row.get("district"),
                    },
                    "features": features,
                }
            )

    return {
        "schema_version": "avm-feature-f1-view-v1",
        "input_hashes": dict(sorted(input_hashes.items())),
        "feature_sets": {"F1a": list(FEATURE_F1A), "F1b": list(FEATURE_F1B)},
        "cohort_membership_source": (
            "snapshot_cohort.b_ids; retain a_ids as subset membership"
        ),
        "city_district_source": (
            "modeling_view.json copied verbatim; no boundary mapping"
        ),
        "target_included": False,
        "price_text_or_url_included": False,
        "project_id_encoding": "categorical only; never use numeric ID magnitude",
        "project_scale_or_year_features_included": False,
        "records": records,
        "source_conflicts": source_conflicts,
    }


def _string_set_sha256(values: set[str]) -> str:
    import hashlib

    raw = "\n".join(sorted(values)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def summarize_feature_coverage(view: dict[str, Any]) -> dict[str, Any]:
    """Coverage and missing-status counts overall, by partition, and by city."""
    records = view.get("records")
    if not isinstance(records, list):
        raise ValueError("Feature view records are missing")
    names = list(FEATURE_F1B)
    overall = {name: Counter() for name in names}

    def feature_counters() -> dict[str, Counter[str]]:
        return {name: Counter() for name in names}

    by_partition: dict[str, dict[str, Counter[str]]] = defaultdict(feature_counters)
    by_city: dict[str, dict[str, Counter[str]]] = defaultdict(feature_counters)
    for row in records:
        partition = str(row.get("partition") or "UNKNOWN")
        city = str(row.get("base_features", {}).get("city") or "UNKNOWN")
        for name in names:
            item = row.get("features", {}).get(name) or {}
            present = item.get("value") is not None
            status = str(item.get("resolution_status") or "UNKNOWN")
            for counter in (
                overall[name],
                by_partition[partition][name],
                by_city[city][name],
            ):
                counter["rows"] += 1
                counter["present" if present else "missing"] += 1
                counter[f"status:{status}"] += 1

    def serialize(groups: dict[str, dict[str, Counter[str]]]) -> dict[str, Any]:
        return {
            key: {name: dict(counts) for name, counts in sorted(values.items())}
            for key, values in sorted(groups.items())
        }

    return {
        "schema_version": "avm-feature-f1-coverage-v1",
        "rows": len(records),
        "features": {name: dict(counts) for name, counts in sorted(overall.items())},
        "by_partition": serialize(by_partition),
        "by_city": serialize(by_city),
        "source_conflict_count": len(view.get("source_conflicts") or []),
    }


def assert_feature_view_safe(view: dict[str, Any]) -> None:
    """Reject target, URL, raw text, project scale/year, or spatial leakage."""
    forbidden_keys = {
        "asking_price_vnd",
        "price_vnd",
        "unit_price",
        "price_per_m2",
        "url",
        "project_url",
        "source_url",
        "description",
        "title",
        "project_num_towers",
        "project_num_floors",
        "project_total_units",
        "project_land_area",
        "project_completion_year",
        "project_construction_start_year",
        "project_handover_year",
        "latitude",
        "longitude",
        "coordinates",
    }

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            bad = {str(key).casefold() for key in value} & forbidden_keys
            if bad:
                raise ValueError(f"Forbidden feature-view keys: {sorted(bad)}")
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, str) and _PRICE_OR_URL_RE.search(_fold(value)):
            raise ValueError("Feature view contains price-like text or a URL")

    visit(view)
