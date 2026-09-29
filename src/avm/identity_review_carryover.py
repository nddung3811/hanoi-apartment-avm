"""Build fail-closed proposals for carrying Batdongsan identity reviews."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any

PROPOSAL_SCHEMA = "batdongsan-identity-review-carryover-proposal-v1"
AUDIT_SCHEMA = "batdongsan-identity-review-carryover-audit-v1"
REVIEW_SCHEMA = "batdongsan-identity-review-v4"
ALLOWED_VERDICTS = {"MATCH", "POSSIBLE", "DISTINCT"}
RAW_EVIDENCE_FIELDS = (
    "project",
    "area_m2",
    "bedrooms",
    "title",
    "description",
    "latitude",
    "longitude",
    "asking_price_vnd",
    "price_text",
    "building_tower",
    "floor",
    "posting_date",
    "_snapshot_path",
)
_MISSING = object()


class IdentityCarryoverInputError(ValueError):
    """Raised when source artifacts are ambiguous or inconsistent."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path, label: str) -> tuple[Any, bytes]:
    try:
        data = path.read_bytes()
        return json.loads(data.decode("utf-8")), data
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IdentityCarryoverInputError(
            f"Cannot read {label}: {path}: {exc}"
        ) from exc


def _records_artifact(path: Path, label: str) -> tuple[list[dict[str, Any]], bytes]:
    payload, raw_bytes = _read_json(path, label)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise IdentityCarryoverInputError(
            f"{label} must contain a records array: {path}"
        )
    if any(not isinstance(record, dict) for record in payload["records"]):
        raise IdentityCarryoverInputError(f"{label} records must be objects: {path}")
    return payload["records"], raw_bytes


def _field_value(record: dict[str, Any], field: str) -> Any:
    return record[field] if field in record else _MISSING


def _same_field(left: dict[str, Any], right: dict[str, Any], field: str) -> bool:
    return _field_value(left, field) == _field_value(right, field)


def _normalize_snapshot_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return PurePosixPath(value.strip().replace("\\", "/")).as_posix()


def _pair_key(record: dict[str, Any], label: str) -> tuple[str, str]:
    values = record.get("listing_ids")
    if (
        not isinstance(values, list)
        or len(values) != 2
        or any(value is None or not str(value).strip() for value in values)
    ):
        raise IdentityCarryoverInputError(f"{label} must have exactly two listing_ids")
    pair = tuple(sorted(str(value) for value in values))
    if pair[0] == pair[1]:
        raise IdentityCarryoverInputError(f"{label} has a self-pair: {pair}")
    return pair


def _index_unique_rows(
    rows: list[dict[str, Any]], label: str
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        listing_id = row.get("listing_id")
        if listing_id is None or not str(listing_id).strip():
            raise IdentityCarryoverInputError(f"{label} row is missing listing_id")
        key = str(listing_id)
        if key in indexed:
            raise IdentityCarryoverInputError(f"Duplicate listing_id in {label}: {key}")
        indexed[key] = row
    return indexed


def _index_unique_edges(
    edges: list[dict[str, Any]], label: str
) -> dict[tuple[str, str], dict[str, Any]]:
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for edge in edges:
        pair = _pair_key(edge, f"{label} edge")
        if pair in indexed:
            raise IdentityCarryoverInputError(f"Duplicate pair in {label}: {pair}")
        indexed[pair] = edge
    return indexed


def _frozen_raw_sha256(rows: list[dict[str, Any]]) -> str:
    frozen_rows = sorted(rows, key=lambda row: str(row["listing_id"]))
    payload = json.dumps(frozen_rows, ensure_ascii=False, sort_keys=True).encode(
        "utf-8"
    )
    return _sha256(payload)


def _load_manifest(
    path: Path,
    raw_rows: list[dict[str, Any]],
    raw_index: dict[str, dict[str, Any]],
    label: str,
) -> tuple[dict[str, Any], bytes]:
    manifest, raw_bytes = _read_json(path, f"{label} manifest")
    if not isinstance(manifest, dict):
        raise IdentityCarryoverInputError(f"{label} manifest must be a JSON object")
    expected = manifest.get("frozen_raw_sha256")
    actual = _frozen_raw_sha256(raw_rows)
    if not isinstance(expected, str) or expected != actual:
        raise IdentityCarryoverInputError(
            f"{label} frozen_raw.json does not match manifest frozen_raw_sha256"
        )
    unique_count = manifest.get("unique_listings")
    if unique_count is not None and unique_count != len(raw_index):
        raise IdentityCarryoverInputError(
            f"{label} manifest unique_listings disagrees with frozen_raw.json"
        )
    if not manifest.get("schema_version") or not manifest.get("frozen_version"):
        raise IdentityCarryoverInputError(
            f"{label} manifest lacks dataset version fields"
        )
    return manifest, raw_bytes


def _validate_queue_raw_references(
    edges: dict[tuple[str, str], dict[str, Any]],
    raw_index: dict[str, dict[str, Any]],
    label: str,
) -> None:
    for pair, edge in edges.items():
        missing = [listing_id for listing_id in pair if listing_id not in raw_index]
        if missing:
            raise IdentityCarryoverInputError(
                f"{label} queue references listing IDs missing from "
                f"frozen_raw.json: {missing}"
            )
        verdict = edge.get("human_review", "PENDING")
        if verdict not in ALLOWED_VERDICTS | {"PENDING"}:
            raise IdentityCarryoverInputError(
                f"{label} queue has invalid human_review for {pair}: {verdict!r}"
            )


def _same_tower_floor(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return all(
        a.get(field) is not None and a.get(field) == b.get(field)
        for field in ("building_tower", "floor")
    )


def _same_coordinate(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (
        a.get("latitude") is not None
        and a.get("longitude") is not None
        and a.get("latitude") == b.get("latitude")
        and a.get("longitude") == b.get("longitude")
    )


def _same_price(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a.get("asking_price_vnd") is not None and a.get("asking_price_vnd") == b.get(
        "asking_price_vnd"
    )


def _price_relative_difference(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    left, right = a.get("asking_price_vnd"), b.get("asking_price_vnd")
    if left is None or right is None or max(left, right) == 0:
        return None
    return round(abs(left - right) / max(left, right), 4)


def _expected_legacy_evidence(
    evidence: dict[str, Any],
    edge: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    original_ids: list[str],
) -> dict[str, Any]:
    by_id = {original_ids[0]: left, original_ids[1]: right}
    first, second = by_id[original_ids[0]], by_id[original_ids[1]]
    same_title = first.get("title") == second.get("title")
    same_description = first.get("description") == second.get("description")
    same_coordinate = _same_coordinate(first, second)
    same_price = _same_price(first, second)
    jaccard = edge.get("title_jaccard")
    priority = (
        0
        if same_title and same_description and same_price and same_coordinate
        else 1
        if same_title and same_description
        else 2
        if isinstance(jaccard, (int, float)) and jaccard >= 0.85
        else 3
    )
    expected: dict[str, Any] = {
        "project_id": edge.get("project_id"),
        "area_m2": edge.get("area_m2"),
        "bedrooms": edge.get("bedrooms"),
        "title_jaccard": edge.get("title_jaccard"),
        "same_title": same_title,
        "same_description": same_description,
        "same_coordinate": same_coordinate,
        "same_price": same_price,
        "same_tower_floor": _same_tower_floor(first, second),
        "posting_dates": [first.get("posting_date"), second.get("posting_date")],
        "raw_snapshot_paths": [
            first.get("_snapshot_path"),
            second.get("_snapshot_path"),
        ],
        "prices_vnd": [first.get("asking_price_vnd"), second.get("asking_price_vnd")],
        "floors": [first.get("floor"), second.get("floor")],
        "towers": [first.get("building_tower"), second.get("building_tower")],
        "tower": [first.get("building_tower"), second.get("building_tower")],
        "floor": [first.get("floor"), second.get("floor")],
        "bathrooms": [first.get("bathrooms"), second.get("bathrooms")],
        "price_relative_difference": _price_relative_difference(first, second),
        "priority": priority,
    }
    return expected


def _legacy_evidence_conflicts(
    review: dict[str, Any],
    edge: dict[str, Any] | None,
    raw_index: dict[str, dict[str, Any]],
) -> list[str]:
    pair_values = review.get("listing_ids")
    original_ids = [str(value) for value in pair_values]
    pair = tuple(sorted(original_ids))
    if edge is None:
        return ["old_review_pair_missing_from_old_queue"]
    if any(listing_id not in raw_index for listing_id in pair):
        return ["old_review_pair_missing_from_old_frozen_raw"]
    evidence = review.get("evidence")
    if not isinstance(evidence, dict):
        return ["old_review_evidence_missing"]
    left, right = (raw_index[listing_id] for listing_id in original_ids)
    expected = _expected_legacy_evidence(evidence, edge, left, right, original_ids)
    supported = set(expected) | {"explicit_unit_code", "unit_code_source"}
    conflicts = [
        f"unsupported_legacy_evidence_field:{key}"
        for key in evidence
        if key not in supported
    ]
    for key, value in evidence.items():
        if key in expected and value != expected[key]:
            conflicts.append(f"legacy_evidence_mismatch:{key}")
    code = evidence.get("explicit_unit_code")
    if code is not None:
        source = evidence.get("unit_code_source")
        source_field = {"title": "title", "description": "description"}.get(source)
        if source_field is None:
            conflicts.append("unsupported_legacy_unit_code_source")
        else:
            normalized_code = "".join(str(code).casefold().split())
            if any(
                normalized_code
                not in "".join(str(row.get(source_field) or "").casefold().split())
                for row in (left, right)
            ):
                conflicts.append("legacy_unit_code_not_present_in_both_source_fields")
    return sorted(set(conflicts))


def _pair_evidence_differences(
    old_edge: dict[str, Any],
    new_edge: dict[str, Any],
    old_rows: tuple[dict[str, Any], dict[str, Any]],
    new_rows: tuple[dict[str, Any], dict[str, Any]],
) -> list[str]:
    differences: list[str] = []
    for field in (
        "project_id",
        "area_m2",
        "bedrooms",
        "title_jaccard",
        "same_tower_floor",
    ):
        if old_edge.get(field) != new_edge.get(field):
            differences.append(f"queue_field_changed:{field}")
    for index, (old_row, new_row) in enumerate(zip(old_rows, new_rows, strict=True)):
        listing_id = str(old_row.get("listing_id", index))
        for field in RAW_EVIDENCE_FIELDS:
            if not _same_field(old_row, new_row, field):
                differences.append(f"raw_field_changed:{listing_id}:{field}")
        old_path = _normalize_snapshot_path(old_row.get("_snapshot_path"))
        new_path = _normalize_snapshot_path(new_row.get("_snapshot_path"))
        if old_path is None or new_path is None:
            differences.append(f"snapshot_path_missing:{listing_id}")
        elif old_path != new_path:
            differences.append(f"snapshot_path_changed:{listing_id}")
    return sorted(set(differences))


def _snapshot_sha256(snapshot_path: Any, root: Path) -> tuple[str | None, str | None]:
    normalized = _normalize_snapshot_path(snapshot_path)
    if normalized is None:
        return None, "snapshot_path_missing"
    root_resolved = root.resolve()
    path_value = Path(str(snapshot_path).replace("\\", "/"))
    candidate = path_value if path_value.is_absolute() else root_resolved / path_value
    try:
        candidate_resolved = candidate.resolve()
        if not candidate_resolved.is_relative_to(root_resolved):
            return None, "snapshot_outside_snapshot_root"
        return _sha256(candidate_resolved.read_bytes()), None
    except OSError:
        return None, "snapshot_file_unavailable"


def _evidence_hash(rows: tuple[dict[str, Any], dict[str, Any]]) -> str:
    projection = [
        {field: row.get(field) for field in RAW_EVIDENCE_FIELDS} for row in rows
    ]
    return _sha256(
        json.dumps(projection, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )


def build_carryover_audit(
    *,
    old_review_path: Path,
    old_queue_path: Path,
    old_frozen_raw_path: Path,
    old_manifest_path: Path,
    new_queue_path: Path,
    new_frozen_raw_path: Path,
    new_manifest_path: Path,
    snapshot_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a builder-shaped proposal and its independent audit."""

    review_payload, review_bytes = _read_json(old_review_path, "old review")
    if (
        not isinstance(review_payload, dict)
        or review_payload.get("schema_version") != REVIEW_SCHEMA
        or not isinstance(review_payload.get("records"), list)
    ):
        raise IdentityCarryoverInputError(
            f"Old review must use {REVIEW_SCHEMA} and contain records"
        )
    old_review = review_payload["records"]
    if any(not isinstance(record, dict) for record in old_review):
        raise IdentityCarryoverInputError("Old review records must be objects")
    old_pairs = [_pair_key(record, "old review record") for record in old_review]
    if len(old_pairs) != len(set(old_pairs)):
        raise IdentityCarryoverInputError("Duplicate pair in old review")

    old_queue, old_queue_bytes = _records_artifact(old_queue_path, "old queue")
    new_queue, new_queue_bytes = _records_artifact(new_queue_path, "new queue")
    old_raw, old_raw_bytes = _records_artifact(old_frozen_raw_path, "old frozen_raw")
    new_raw, new_raw_bytes = _records_artifact(new_frozen_raw_path, "new frozen_raw")
    old_raw_index = _index_unique_rows(old_raw, "old frozen_raw")
    new_raw_index = _index_unique_rows(new_raw, "new frozen_raw")
    old_edge_index = _index_unique_edges(old_queue, "old queue")
    new_edge_index = _index_unique_edges(new_queue, "new queue")
    _validate_queue_raw_references(old_edge_index, old_raw_index, "old")
    _validate_queue_raw_references(new_edge_index, new_raw_index, "new")
    old_manifest, old_manifest_bytes = _load_manifest(
        old_manifest_path, old_raw, old_raw_index, "old"
    )
    new_manifest, new_manifest_bytes = _load_manifest(
        new_manifest_path, new_raw, new_raw_index, "new"
    )

    conflicts: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    carried: list[dict[str, Any]] = []
    proposal_records: list[dict[str, str]] = []
    carried_pairs: set[tuple[str, str]] = set()
    snapshot_limitations: set[str] = set()

    for review in sorted(
        old_review, key=lambda record: _pair_key(record, "old review record")
    ):
        pair = _pair_key(review, "old review record")
        verdict = review.get("verdict")
        if verdict not in ALLOWED_VERDICTS:
            raise IdentityCarryoverInputError(
                f"Invalid old review verdict for {pair}: {verdict!r}"
            )
        reason = review.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise IdentityCarryoverInputError(f"Old review lacks reason for {pair}")

        old_edge = old_edge_index.get(pair)
        old_conflicts = _legacy_evidence_conflicts(review, old_edge, old_raw_index)
        if old_conflicts:
            conflicts.append(
                {
                    "listing_ids": list(pair),
                    "verdict": verdict,
                    "reasons": old_conflicts,
                }
            )
            continue

        new_edge = new_edge_index.get(pair)
        if new_edge is None:
            unmatched.append({"listing_ids": list(pair), "verdict": verdict})
            continue

        old_rows = tuple(old_raw_index[listing_id] for listing_id in pair)
        new_rows = tuple(new_raw_index[listing_id] for listing_id in pair)
        differences = _pair_evidence_differences(old_edge, new_edge, old_rows, new_rows)
        if differences:
            changed.append(
                {
                    "listing_ids": list(pair),
                    "verdict": verdict,
                    "differences": differences,
                }
            )
            continue

        current_verdict = new_edge.get("human_review", "PENDING")
        if current_verdict not in ("PENDING", verdict):
            conflicts.append(
                {
                    "listing_ids": list(pair),
                    "verdict": verdict,
                    "current_verdict": current_verdict,
                    "reasons": ["new_queue_has_conflicting_review_verdict"],
                }
            )
            continue

        snapshot_hashes: dict[str, str | None] = {}
        for listing_id, row in zip(pair, new_rows, strict=True):
            snapshot_hash, limitation = _snapshot_sha256(
                row.get("_snapshot_path"), snapshot_root
            )
            snapshot_hashes[listing_id] = snapshot_hash
            if limitation:
                snapshot_limitations.add(limitation)
        evidence_hash = _evidence_hash(new_rows)
        path_warning = (
            " Current snapshot file SHA-256 values are recorded where available, "
            "but the old review stored no historical snapshot SHA-256, so they cannot "
            "prove which bytes the old reviewer saw."
        )
        limitation_code = "proposal_unverified_hash"
        proposal_reason = (
            f"{limitation_code}: proposed carryover of the prior {verdict} decision. "
            "Exact pair, project_id, area, bedrooms, project text, title, description, "
            "coordinates, price, tower, floor, posting date, snapshot path, queue "
            "evidence, and frozen raw record evidence match between the old and new "
            f"cohorts. Evidence SHA-256={evidence_hash}. {path_warning} "
            "This is a proposal requiring human review, not an accepted decision."
        )
        proposal_records.append(
            {"listing_ids": list(pair), "verdict": verdict, "reason": proposal_reason}
        )
        carried_pairs.add(pair)
        carried.append(
            {
                "listing_ids": list(pair),
                "verdict": verdict,
                "evidence_sha256": evidence_hash,
                "snapshot_sha256_current": snapshot_hashes,
                "historical_snapshot_sha256_available": False,
                "status": limitation_code,
            }
        )

    pending = [
        {"listing_ids": list(pair), "decision": edge.get("decision")}
        for pair, edge in sorted(new_edge_index.items())
        if edge.get("human_review", "PENDING") == "PENDING"
        and pair not in carried_pairs
    ]
    input_hashes = {
        "old_review": _sha256(review_bytes),
        "old_queue": _sha256(old_queue_bytes),
        "old_frozen_raw": _sha256(old_raw_bytes),
        "old_manifest": _sha256(old_manifest_bytes),
        "new_queue": _sha256(new_queue_bytes),
        "new_frozen_raw": _sha256(new_raw_bytes),
        "new_manifest": _sha256(new_manifest_bytes),
    }
    fingerprint_source = {
        "input_sha256": input_hashes,
        "current_snapshot_sha256": [row["snapshot_sha256_current"] for row in carried],
        "target_frozen_version": new_manifest["frozen_version"],
    }
    fingerprint = _sha256(
        json.dumps(fingerprint_source, sort_keys=True, ensure_ascii=False).encode(
            "utf-8"
        )
    )[:16]
    proposal = {
        "schema_version": PROPOSAL_SCHEMA,
        "proposal_id": fingerprint,
        "target_dataset_version": new_manifest["frozen_version"],
        "status": "proposal_unverified_hash",
        "records": proposal_records,
    }
    audit = {
        "schema_version": AUDIT_SCHEMA,
        "proposal_id": fingerprint,
        "old_dataset_version": old_manifest["frozen_version"],
        "target_dataset_version": new_manifest["frozen_version"],
        "inputs_sha256": input_hashes,
        "counts": {
            "old_review_records": len(old_review),
            "new_queue_edges": len(new_edge_index),
            "carried_proposals": len(carried),
            "changed": len(changed),
            "unmatched": len(unmatched),
            "conflicts": len(conflicts),
            "pending_new_queue_edges": len(pending),
        },
        "limitations": [
            "The v4 review has no historical per-snapshot SHA-256 values.",
            "A hash computed from a currently available HTML snapshot cannot "
            "establish which bytes the old reviewer saw.",
            "Each carried record is a proposal_unverified_hash and requires human "
            "review; no decision is accepted automatically.",
            *sorted(snapshot_limitations),
        ],
        "carried": carried,
        "changed": changed,
        "unmatched": unmatched,
        "conflicts": conflicts,
        "pending": pending,
    }
    return proposal, audit


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a fail-closed proposal to carry identity decisions between "
            "frozen cohorts."
        )
    )
    for argument, label in (
        ("old-review", "v4 decision review JSON"),
        ("old-queue", "identity_review_queue.json for the old cohort"),
        ("old-frozen-raw", "frozen_raw.json for the old cohort"),
        ("old-manifest", "manifest.json for the old cohort"),
        ("new-queue", "identity_review_queue.json for the target cohort"),
        ("new-frozen-raw", "frozen_raw.json for the target cohort"),
        ("new-manifest", "manifest.json for the target cohort"),
    ):
        parser.add_argument(f"--{argument}", type=Path, required=True, help=label)
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        default=Path.cwd(),
        help="Root for offline snapshot file hashing (default: current directory)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        proposal, audit = build_carryover_audit(
            old_review_path=args.old_review,
            old_queue_path=args.old_queue,
            old_frozen_raw_path=args.old_frozen_raw,
            old_manifest_path=args.old_manifest,
            new_queue_path=args.new_queue,
            new_frozen_raw_path=args.new_frozen_raw,
            new_manifest_path=args.new_manifest,
            snapshot_root=args.snapshot_root,
        )
        proposal_path = (
            args.output_dir
            / f"identity_review_carryover_{proposal['proposal_id']}.json"
        )
        audit_path = (
            args.output_dir
            / f"identity_review_carryover_{proposal['proposal_id']}.audit.json"
        )
        _write_json(proposal_path, proposal)
        _write_json(audit_path, audit)
        print(
            json.dumps(
                {
                    "proposal": str(proposal_path),
                    "audit": str(audit_path),
                    "counts": audit["counts"],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    except IdentityCarryoverInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
