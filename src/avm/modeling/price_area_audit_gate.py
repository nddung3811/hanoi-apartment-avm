"""Validate price/area audit evidence and merge source review decisions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

AUDIT_SCHEMA = "avm-candidate-price-area-semantics-audit-v1"
SOURCE_DECISIONS_SCHEMA = "avm-source-review-decisions-v1"
MERGE_POLICY_VERSION = "avm-source-review-merge-v1"
ACTIONS = {"keep", "manual_review", "quarantine"}
APPROVAL_STATUSES = {"proposed", "approved"}
TRAIN_EXCLUSION_LABELS = {"source_confirmed_high_end", "secondary_inventory"}


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_audit_record_sha256(record: dict[str, Any]) -> str:
    """Hash an audit record using the canonical representation in PLAN.md."""

    canonical = json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return sha256_bytes(canonical)


def _workspace_file(
    raw_path: Any, *, workspace_root: Path, observation_id: str
) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"Missing source snapshot path: {observation_id}")
    root = workspace_root.resolve()
    path = Path(raw_path)
    if not path.is_absolute():
        path = root / path
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Source snapshot is missing: {observation_id}") from exc
    if not resolved.is_relative_to(root):
        raise ValueError(f"Source snapshot path escapes workspace: {observation_id}")
    if not resolved.is_file():
        raise ValueError(f"Source snapshot is not a file: {observation_id}")
    return resolved


def _verified_html_sha256(
    source: dict[str, Any],
    *,
    workspace_root: Path,
    observation_id: str,
    cache: dict[Path, str],
) -> str:
    expected = source.get("snapshot_sha256")
    if (
        source.get("html_trace_status") != "html_sha256_verified"
        or not isinstance(expected, str)
        or len(expected) != 64
        or source.get("html_sha256_verified") != expected
    ):
        raise ValueError(f"Unverified price/area source: {observation_id}")
    path = _workspace_file(
        source.get("snapshot_path"),
        workspace_root=workspace_root,
        observation_id=observation_id,
    )
    actual = cache.get(path)
    if actual is None:
        actual = sha256_bytes(path.read_bytes())
        cache[path] = actual
    if actual != expected:
        raise ValueError(f"Price/area source HTML SHA-256 mismatch: {observation_id}")
    return actual


def review_overlay_from_audit(
    audit: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    workspace_root: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Require a one-to-one current-data match and hold every unresolved finding."""

    if audit.get("schema_version") != AUDIT_SCHEMA:
        raise ValueError("Unexpected price/area audit schema")
    records = audit.get("records")
    if not isinstance(records, list):
        raise ValueError("Price/area audit has no records list")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Price/area audit records must be objects")
    model_by_id = {str(row.get("observation_id")): row for row in rows}
    if len(model_by_id) != len(rows) or "None" in model_by_id:
        raise ValueError("Modeling observation IDs must be present and unique")
    if not isinstance(audit.get("scope"), dict) or audit["scope"].get(
        "observations_scanned"
    ) != len(rows):
        raise ValueError("Price/area audit observation count does not match dataset")
    candidate = audit.get("candidate")
    if not isinstance(candidate, dict) or candidate.get("rows") != len(rows):
        raise ValueError("Price/area audit candidate count does not match dataset")

    audit_ids = [str(record.get("observation_id")) for record in records]
    if len(audit_ids) != len(set(audit_ids)) or set(audit_ids) != set(model_by_id):
        raise ValueError("Price/area audit observation IDs do not match dataset")

    overlay: dict[str, dict[str, Any]] = {}
    actions: Counter[str] = Counter()
    held_by_quality: Counter[str] = Counter()
    html_cache: dict[Path, str] = {}
    for record in records:
        observation_id = str(record["observation_id"])
        model = model_by_id[observation_id]
        current = record.get("current") or {}
        if not isinstance(current, dict):
            raise ValueError(f"Missing price/area current data: {observation_id}")
        for audit_field, model_field in (
            ("total_price_vnd", "asking_price_vnd"),
            ("area_m2", "area_m2"),
        ):
            if current.get(audit_field) != model.get(model_field):
                raise ValueError(
                    f"Price/area audit value mismatch: {observation_id} {model_field}"
                )
        for audit_field, model_field in (
            ("listing_id", "source_listing_id"),
            ("observation_type", "observation_type"),
            ("quality_class", "avm_eligibility"),
            ("price_quality", "price_quality"),
            ("price_outlier_reason", "price_outlier_reason"),
            ("quality_reason", "quality_reason"),
        ):
            if record.get(audit_field) != model.get(model_field):
                raise ValueError(
                    f"Price/area audit metadata mismatch: {observation_id} "
                    f"{model_field}"
                )
        source = record.get("source") or {}
        if not isinstance(source, dict):
            raise ValueError(f"Missing price/area source: {observation_id}")
        provenance = model.get("provenance") or {}
        if source.get("snapshot_path") != provenance.get("raw_snapshot_path"):
            raise ValueError(
                f"Price/area audit snapshot path mismatch: {observation_id}"
            )
        review = record.get("review") or {}
        if not isinstance(review, dict):
            raise ValueError(f"Missing price/area review: {observation_id}")
        action = review.get("suggested_action")
        if not isinstance(action, str) or action not in ACTIONS:
            raise ValueError(f"Unknown price/area audit action: {observation_id}")
        actions[action] += 1
        if action == "keep":
            continue
        causes = review.get("suspected_causes")
        if not isinstance(causes, list) or not causes:
            raise ValueError(f"Missing price/area audit causes: {observation_id}")
        digest = _verified_html_sha256(
            source,
            workspace_root=workspace_root,
            observation_id=observation_id,
            cache=html_cache,
        )
        overlay[observation_id] = {
            "decision": action,
            "reason": causes,
            "confidence": review.get("confidence"),
            "snapshot_sha256": digest,
            "source": "price_area_audit_pending_source_review",
        }
        held_by_quality[str(record["quality_class"])] += 1

    return overlay, {
        "audit_rows": len(records),
        "suggested_action_counts": dict(sorted(actions.items())),
        "held_rows_by_quality_class": dict(sorted(held_by_quality.items())),
        "held_rows": len(overlay),
        "decision_policy": "hold_manual_review_and_quarantine_until_source_review",
    }


def _required_text(record: dict[str, Any], key: str, observation_id: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing source decision {key}: {observation_id}")
    return value.strip()


def _validate_approved_at(value: Any, observation_id: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing approved_at: {observation_id}")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid approved_at timestamp: {observation_id}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"approved_at must include a timezone: {observation_id}")
    return value.strip()


def merge_source_review_decisions(
    decisions: dict[str, Any],
    audit: dict[str, Any],
    rows: list[dict[str, Any]],
    audit_overlay: dict[str, dict[str, Any]],
    *,
    workspace_root: Path,
    candidate_manifest_sha256: str,
    modeling_dataset_sha256: str,
    price_area_audit_sha256: str,
    source_review_decisions_sha256: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Apply a partial, hash-bound source decision file over the full audit."""

    if decisions.get("schema_version") != SOURCE_DECISIONS_SCHEMA:
        raise ValueError("Unexpected source review decisions schema")
    decision_header_hashes = {
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "modeling_dataset_sha256": modeling_dataset_sha256,
        "price_area_audit_sha256": price_area_audit_sha256,
    }
    for key, expected in decision_header_hashes.items():
        if decisions.get(key) != expected:
            raise ValueError(f"Source review decision {key} mismatch")
    expected_hashes = {
        **decision_header_hashes,
        "source_review_decisions_sha256": source_review_decisions_sha256,
    }
    if audit.get("candidate", {}).get("manifest_sha256") != candidate_manifest_sha256:
        raise ValueError("Price/area audit manifest SHA-256 does not match candidate")

    audit_records = audit.get("records")
    decision_records = decisions.get("records")
    if not isinstance(audit_records, list) or not isinstance(decision_records, list):
        raise ValueError("Source review decisions and audit records must be lists")
    if any(not isinstance(record, dict) for record in audit_records):
        raise ValueError("Price/area audit records must be objects")
    audit_by_id = {
        str(record.get("observation_id")): record for record in audit_records
    }
    if len(audit_by_id) != len(audit_records):
        raise ValueError("Price/area audit contains duplicate observation IDs")
    model_by_id = {str(row.get("observation_id")): row for row in rows}
    if len(model_by_id) != len(rows) or set(audit_by_id) != set(model_by_id):
        raise ValueError("Price/area audit observation IDs do not match dataset")

    merged = {key: dict(value) for key, value in audit_overlay.items()}
    decision_ids: set[str] = set()
    approved_ids: set[str] = set()
    statuses: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    labels_seen: Counter[str] = Counter()
    html_cache: dict[Path, str] = {}
    for item in decision_records:
        if not isinstance(item, dict):
            raise ValueError("Source review decision records must be objects")
        observation_id = _required_text(item, "observation_id", "<missing>")
        if observation_id in decision_ids:
            raise ValueError(f"Duplicate source review decision: {observation_id}")
        decision_ids.add(observation_id)
        if observation_id not in audit_by_id or observation_id not in model_by_id:
            raise ValueError(f"Unknown source review observation ID: {observation_id}")
        audit_record = audit_by_id[observation_id]
        model = model_by_id[observation_id]
        action = item.get("decision")
        if not isinstance(action, str) or action not in ACTIONS:
            raise ValueError(f"Unknown source review action: {observation_id}")
        status = item.get("approval_status")
        if not isinstance(status, str) or status not in APPROVAL_STATUSES:
            raise ValueError(f"Unknown source review approval status: {observation_id}")
        actions[action] += 1
        statuses[status] += 1
        if status == "approved":
            approved_ids.add(observation_id)
            _required_text(item, "approved_by", observation_id)
            _validate_approved_at(item.get("approved_at"), observation_id)

        try:
            expected_audit_record_hash = canonical_audit_record_sha256(audit_record)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Cannot canonicalize price/area audit record: {observation_id}"
            ) from exc
        if item.get("audit_record_sha256") != expected_audit_record_hash:
            raise ValueError(
                f"Source decision audit-record SHA-256 mismatch: {observation_id}"
            )

        audit_source = audit_record.get("source") or {}
        provenance = model.get("provenance") or {}
        snapshot_path = audit_source.get("snapshot_path")
        if not snapshot_path or snapshot_path != provenance.get("raw_snapshot_path"):
            raise ValueError(
                f"Source decision snapshot path mismatch: {observation_id}"
            )
        verified_html_sha256 = _verified_html_sha256(
            audit_source,
            workspace_root=workspace_root,
            observation_id=observation_id,
            cache=html_cache,
        )
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError(f"Missing source decision evidence: {observation_id}")
        for entry in evidence:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid source decision evidence: {observation_id}")
            if entry.get("source_type") != "listing_html":
                raise ValueError(f"Unknown source evidence type: {observation_id}")
            if (
                entry.get("snapshot_path") != snapshot_path
                or entry.get("snapshot_sha256") != verified_html_sha256
            ):
                raise ValueError(
                    f"Source decision evidence does not match audit: {observation_id}"
                )
            _required_text(entry, "excerpt", observation_id)
            _required_text(entry, "selector_or_context", observation_id)
        reason = _required_text(item, "reason", observation_id)
        _required_text(item, "review_method", observation_id)
        confidence = item.get("confidence")
        if not isinstance(confidence, str) or confidence not in {
            "low",
            "medium",
            "high",
        }:
            raise ValueError(f"Unknown source review confidence: {observation_id}")
        labels = item.get("labels")
        if not isinstance(labels, list) or any(
            not isinstance(label, str) for label in labels
        ):
            raise ValueError(f"Invalid source review labels: {observation_id}")
        if len(labels) != len(set(labels)) or set(labels) - TRAIN_EXCLUSION_LABELS:
            raise ValueError(
                f"Unknown or duplicate source review labels: {observation_id}"
            )
        labels_seen.update(labels)

        if status == "approved" and action == "keep":
            suggested = (audit_record.get("review") or {}).get("suggested_action")
            has_train_exclusion_label = bool(set(labels) & TRAIN_EXCLUSION_LABELS)
            if observation_id not in merged and not has_train_exclusion_label:
                raise ValueError(
                    f"Approved keep does not adjudicate an audit hold: {observation_id}"
                )
            if suggested == "keep" and observation_id in merged:
                raise ValueError(
                    "Approved keep cannot release a non-held audit row: "
                    f"{observation_id}"
                )
            merged.pop(observation_id, None)
        else:
            hold_decision = action if action != "keep" else "manual_review"
            hold_reasons = [reason]
            if status == "proposed":
                hold_reasons.append(f"source_review_proposed_{action}")
            merged[observation_id] = {
                "decision": hold_decision,
                "reason": hold_reasons,
                "confidence": confidence,
                "snapshot_sha256": verified_html_sha256,
                "source": "source_review_decision",
                "approval_status": status,
                "labels": list(labels),
            }

        if set(labels) & TRAIN_EXCLUSION_LABELS:
            merged[observation_id] = {
                "decision": "quarantine",
                "reason": [f"train_exclusion_label:{label}" for label in labels],
                "confidence": confidence,
                "snapshot_sha256": verified_html_sha256,
                "source": "source_review_train_exclusion_label",
                "approval_status": status,
                "labels": list(labels),
            }

    merged_hold_reasons = {
        observation_id: list(value.get("reason") or [])
        for observation_id, value in sorted(merged.items())
    }
    reason_counts = Counter(
        reason for reasons in merged_hold_reasons.values() for reason in reasons
    )
    audit_hold_reasons = Counter(
        reason for value in audit_overlay.values() for reason in value.get("reason", [])
    )
    return merged, {
        "policy_version": MERGE_POLICY_VERSION,
        **expected_hashes,
        "decision_counts": dict(sorted(actions.items())),
        "approval_status_counts": dict(sorted(statuses.items())),
        "label_counts": dict(sorted(labels_seen.items())),
        "decisions_received": len(decision_records),
        "proposed_pending_count": statuses.get("proposed", 0),
        "approved_count": statuses.get("approved", 0),
        "audit_hold_count": len(audit_overlay),
        "audit_hold_reason_counts": dict(sorted(audit_hold_reasons.items())),
        "merged_hold_count": len(merged),
        "audit_pending_count": len(set(audit_overlay) - approved_ids),
        "audit_pending_ids": sorted(set(audit_overlay) - approved_ids),
        "merged_hold_reason_counts": dict(sorted(reason_counts.items())),
        "merged_hold_reasons_by_id": merged_hold_reasons,
        "unresolved_audit_hold_ids": sorted(set(audit_overlay) - approved_ids),
        "source_decision_pending_ids": sorted(
            item["observation_id"]
            for item in decision_records
            if item.get("approval_status") == "proposed"
        ),
        "train_exclusion_label_ids": sorted(
            item["observation_id"]
            for item in decision_records
            if set(item.get("labels") or []) & TRAIN_EXCLUSION_LABELS
        ),
    }
