"""Create a district-corrected train/validation candidate from pinned v3 inputs.

This is an isolated TASK21 adapter. It does not change the frozen/U0 inputs,
TASK20 v3, the official model, or shared feature/pipeline code.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
import time
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from avm.data import luna_20_dataset_version as task20

TASK_ID = "21_district_feature_version"
DELIVERY_ROOT = Path("reports/avm/coordination_v115/luna_delivery") / TASK_ID
V3_RUN = Path(
    "reports/avm/coordination_v115/luna_delivery/20_recovered_dataset_version/run_task20_task19_merge_v3"
)
V3_MANIFEST_SHA256 = "dd0da5e70c57f202ccc43596240b56f6fd0d23f5ff52a3ca14a79e9fbace9c87"
V3_HANDOFF_SHA256 = "18d2670f3ba27477d2b90a564955e78d38026afbb618f0a63170084a3cd8630d"
V3_OBSERVATIONS_SHA256 = (
    "a47216d074f29879003a1042072f239df6f366e2d643cd980d85e2181f7ae5a1"
)
TASK16B_RUN = Path(
    "reports/avm/coordination_v115/luna_delivery/16b_district_reconciliation/run_20261009T211500Z_reconcile"
)
TASK16B_MANIFEST_SHA256 = (
    "a24ee5758d7861862bfd5bf807a19cbd94a00e06438779ebe8f920b8b5a59b8d"
)
TASK16B_HANDOFF_SHA256 = (
    "868d311cda2f8e4aab30a84937b82f60efdb51eabac400f27caa823d86b5f1ec"
)
TASK16B_FILES = (
    "checks.txt",
    "coverage.json",
    "decisions163.json",
    "district_candidate_overlay_train.json",
    "district_candidate_overlay_validation.json",
    "evidence_manifest.json",
    "limitations.txt",
    "policyfreeze.json",
    "reconciliation_by_id.json",
    "source_contract_diff.json",
    "summary.json",
    "unresolved_queue.json",
)
POLICY_VERSION = "task21-explicit-source-district-v1"
SOURCE_LABEL_EPOCH = "legacy_source_label_epoch_unverified"
PARENT_EPOCH = "parent_district_epoch_unverified"
MIN_CLUSTER_SUPPORT = 5
EXPECTED_PARTITIONS = {"train": 4072, "validation": 949}
EXPECTED_ROWS = sum(EXPECTED_PARTITIONS.values())
EXPECTED_TRAIN_CLUSTERS = 3921
POLICY_DOCS = (
    Path("docs/CURRENT_STATUS.md"),
    Path("docs/PLAN.md"),
    Path("docs/architecture/model_feature_contract.md"),
)


class Task21Error(RuntimeError):
    """Raised when pinned inputs, policy evidence, or train/validation checks fail."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON token is forbidden: {token}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_load(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )


def _nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [_nfc(item) for item in value]
    if isinstance(value, dict):
        return {_nfc(key): _nfc(item) for key, item in value.items()}
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(task20.strict_json_bytes(_nfc(value)))


def _inside_root(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise Task21Error(f"path escapes repository root: {path}")
    return resolved


def _verify_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise Task21Error(f"pinned input missing: {label}")
    actual = sha256_file(path)
    if actual != expected:
        raise Task21Error(f"pinned hash mismatch: {label}")


def _verify_outputs(run_dir: Path, outputs: dict[str, str]) -> None:
    for relative, expected in outputs.items():
        path = _inside_root(run_dir / relative, run_dir)
        _verify_hash(path, expected, f"output:{relative}")


def _verify_task16b_evidence(
    root: Path, decision_rows: Sequence[dict[str, Any]]
) -> dict[str, str]:
    verified: dict[str, str] = {}
    for record in decision_rows:
        if record.get("target_used") is not False:
            raise Task21Error("TASK16b decision includes target use")
        for item in record.get("evidence", []):
            if item.get("hash_status") != "verified":
                raise Task21Error("TASK16b decision evidence is not hash-verified")
            relative = item.get("source_path")
            expected = item.get("source_sha256")
            if not isinstance(relative, str) or not isinstance(expected, str):
                raise Task21Error("TASK16b evidence pointer is incomplete")
            path = Path(relative)
            if not path.is_absolute():
                path = root / path
            path = _inside_root(path, root)
            _verify_hash(path, expected, "TASK16b evidence source")
            rel = path.relative_to(root).as_posix()
            previous = verified.setdefault(rel, expected)
            if previous != expected:
                raise Task21Error("TASK16b evidence path has conflicting hashes")
    return dict(sorted(verified.items()))


def preflight(root: Path) -> dict[str, Any]:
    """Verify explicit v3/TASK16b pins and all evidence attached to decisions."""
    v3_dir = _inside_root(root / V3_RUN, root)
    d16_dir = _inside_root(root / TASK16B_RUN, root)
    _verify_hash(v3_dir / "manifest.json", V3_MANIFEST_SHA256, "v3 manifest")
    _verify_hash(v3_dir / "handoff.json", V3_HANDOFF_SHA256, "v3 handoff")
    _verify_hash(
        v3_dir / "observations.json", V3_OBSERVATIONS_SHA256, "v3 observations"
    )
    _verify_hash(d16_dir / "manifest.json", TASK16B_MANIFEST_SHA256, "TASK16b manifest")
    _verify_hash(d16_dir / "handoff.json", TASK16B_HANDOFF_SHA256, "TASK16b handoff")

    v3_manifest = strict_json_load(v3_dir / "manifest.json")
    v3_handoff = strict_json_load(v3_dir / "handoff.json")
    if (
        v3_manifest.get("status") != "candidate_trainval_dataset_created"
        or v3_handoff.get("observations_sha256") != V3_OBSERVATIONS_SHA256
        or v3_handoff.get("official_adoption") is not False
        or v3_manifest.get("outputs") != v3_handoff.get("output_hashes")
    ):
        raise Task21Error("TASK20 v3 handoff/manifest contract mismatch")
    task20_helper_rel = "code_snapshot/luna_20_dataset_version.py"
    task20_helper_sha = v3_manifest["outputs"].get(task20_helper_rel)
    current_task20_helper = root / "src/avm/data/luna_20_dataset_version.py"
    if not isinstance(task20_helper_sha, str):
        raise Task21Error("TASK20 helper is not pinned by the v3 manifest")
    _verify_hash(current_task20_helper, task20_helper_sha, "TASK20 feature helper")
    _verify_outputs(v3_dir, v3_manifest["outputs"])

    d16_handoff = strict_json_load(d16_dir / "handoff.json")
    if (
        d16_handoff.get("manifest_sha256") != TASK16B_MANIFEST_SHA256
        or d16_handoff.get("official_model_adoption") is not False
        or set(d16_handoff.get("output_hashes", {})) != set(TASK16B_FILES)
    ):
        raise Task21Error("TASK16b handoff contract mismatch")
    _verify_outputs(d16_dir, d16_handoff["output_hashes"])

    v3_16b_ref = v3_manifest["input_hashes"].get("handoff_16b", {})
    if v3_16b_ref.get("sha256") != TASK16B_HANDOFF_SHA256:
        raise Task21Error("TASK20 v3 was not built from the pinned TASK16b handoff")

    decisions_doc = strict_json_load(d16_dir / "decisions163.json")
    reconciliation_doc = strict_json_load(d16_dir / "reconciliation_by_id.json")
    evidence_manifest = strict_json_load(d16_dir / "evidence_manifest.json")
    summary = strict_json_load(d16_dir / "summary.json")
    policy = strict_json_load(d16_dir / "policyfreeze.json")
    if (
        decisions_doc.get("schema_version") != "luna-16b-decisions163-v1"
        or evidence_manifest.get("sources_are_target_free_for_decision") is not True
        or policy.get("historical_approval_unchanged") is not True
        or summary.get("target_used") is not False
        or summary.get("test_rows_loaded") != 0
    ):
        raise Task21Error("TASK16b evidence/policy contract mismatch")
    decisions = decisions_doc.get("records", [])
    reconciliation = reconciliation_doc.get("records", [])
    if len(decisions) != 163 or len(reconciliation) != EXPECTED_ROWS:
        raise Task21Error("TASK16b decision/reconciliation row counts differ")
    if any(row.get("target_used") is not False for row in reconciliation):
        raise Task21Error("TASK16b reconciliation includes target use")
    source_hashes = _verify_task16b_evidence(root, decisions)
    policy_doc_hashes = {
        path.as_posix(): sha256_file(_inside_root(root / path, root))
        for path in POLICY_DOCS
    }

    overlay_by_id: dict[str, dict[str, Any]] = {}
    for filename, partition in (
        ("district_candidate_overlay_train.json", "train"),
        ("district_candidate_overlay_validation.json", "validation"),
    ):
        doc = strict_json_load(d16_dir / filename)
        if (
            doc.get("partition") != partition
            or doc.get("join_cardinality") != "1:1"
            or doc.get("target_included") is not False
        ):
            raise Task21Error(f"TASK16b overlay contract mismatch: {partition}")
        records = doc.get("records", [])
        expected_count = EXPECTED_PARTITIONS[partition]
        if len(records) != expected_count:
            raise Task21Error(f"TASK16b overlay count mismatch: {partition}")
        for row in records:
            oid = row.get("observation_id")
            if not isinstance(oid, str) or oid in overlay_by_id:
                raise Task21Error("TASK16b overlay ID is missing or duplicated")
            if row.get("partition") != partition:
                raise Task21Error("TASK16b overlay partition mismatch")
            overlay_by_id[oid] = row

    decisions_by_id = {row["observation_id"]: row for row in decisions}
    if len(decisions_by_id) != 163:
        raise Task21Error("TASK16b decision IDs are not unique")
    if set(decisions_by_id) != {
        oid
        for oid, row in overlay_by_id.items()
        if (row.get("district_candidate_legacy") or {}).get("status")
        in {"accept_for_candidate_review", "abstain", "conflict"}
    }:
        raise Task21Error("TASK16b decisions do not match overlay review IDs")

    observations_doc = strict_json_load(v3_dir / "observations.json")
    observations = observations_doc.get("records", [])
    if len(observations) != EXPECTED_ROWS:
        raise Task21Error("TASK20 v3 observations row count mismatch")
    rows_by_id = {row.get("observation_id"): row for row in observations}
    if len(rows_by_id) != EXPECTED_ROWS or set(rows_by_id) != set(overlay_by_id):
        raise Task21Error("TASK16b overlay/v3 observation membership mismatch")
    train_ids, validation_ids, _ = task20.load_pinned_membership(root)
    partition_counts = {name: 0 for name in EXPECTED_PARTITIONS}
    for oid, observation in rows_by_id.items():
        overlay = overlay_by_id[oid]
        partition = observation.get("partition")
        if partition not in partition_counts:
            raise Task21Error("TASK20 v3 has a non-train/validation partition")
        partition_counts[partition] += 1
        if (
            overlay.get("partition") != partition
            or overlay.get("source_listing_id") != observation.get("source_listing_id")
            or overlay.get("property_cluster_id")
            != observation.get("property_cluster_id")
            or overlay.get("city_raw") != observation.get("city")
        ):
            raise Task21Error("TASK16b overlay linkage/city differs from v3")
        expected_ids = train_ids if partition == "train" else validation_ids
        if oid not in expected_ids:
            raise Task21Error("TASK20 v3 membership differs from pinned cohort")
    if partition_counts != EXPECTED_PARTITIONS:
        raise Task21Error("TASK20 v3 fixed partitions mismatch")
    reconciliation_by_id = {row.get("observation_id"): row for row in reconciliation}
    if (
        len(reconciliation_by_id) != EXPECTED_ROWS
        or set(reconciliation_by_id) != set(rows_by_id)
        or any(
            reconciliation_by_id[oid].get("partition")
            != rows_by_id[oid].get("partition")
            for oid in rows_by_id
        )
    ):
        raise Task21Error("TASK16b reconciliation IDs/splits differ from v3")
    train_clusters = {
        row["property_cluster_id"]
        for row in observations
        if row["partition"] == "train"
    }
    validation_clusters = {
        row["property_cluster_id"]
        for row in observations
        if row["partition"] == "validation"
    }
    if (
        len(train_clusters) != EXPECTED_TRAIN_CLUSTERS
        or train_clusters & validation_clusters
    ):
        raise Task21Error("TASK20 v3 fixed property-cluster membership mismatch")

    accepted = sum(
        row.get("status") == "accept_for_candidate_review" for row in decisions
    )
    abstain = sum(row.get("status") == "abstain" for row in decisions)
    conflicts = sum(row.get("status") == "conflict" for row in decisions)
    if (accepted, abstain, conflicts) != (130, 26, 7):
        raise Task21Error("TASK16b status counts differ from the pinned handoff")
    for oid, decision in decisions_by_id.items():
        if decision.get("status") != "accept_for_candidate_review":
            continue
        sidecar = (
            rows_by_id[oid]
            .get("task20_candidate_fields", {})
            .get("district_legacy_candidate", {})
        )
        source_candidate = overlay_by_id[oid].get("district_candidate_legacy", {})
        if (
            sidecar.get("value")
            != source_candidate.get("value", source_candidate.get("candidate"))
            or sidecar.get("used_in_X") is not False
        ):
            raise Task21Error("TASK20 v3 legacy-district sidecar differs from TASK16b")

    return {
        "root": root,
        "v3_dir": v3_dir,
        "v3_manifest": v3_manifest,
        "task20_helper_sha256": task20_helper_sha,
        "v3_handoff": v3_handoff,
        "v3_observations_doc": observations_doc,
        "v3_observations": observations,
        "d16_dir": d16_dir,
        "d16_handoff": d16_handoff,
        "d16_decisions": decisions_by_id,
        "d16_overlays": overlay_by_id,
        "d16_reconciliation": {row["observation_id"]: row for row in reconciliation},
        "d16_policy": policy,
        "source_hashes": source_hashes,
        "policy_doc_hashes": policy_doc_hashes,
        "partition_counts": partition_counts,
        "preflight_counts": {
            "accepted_for_candidate_review": accepted,
            "abstain": abstain,
            "conflict": conflicts,
        },
    }


def _norm(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value)).split()).casefold()


def _evidence_decision(
    candidate: dict[str, Any],
    decision: dict[str, Any],
    observation: dict[str, Any],
    verified_sources: dict[str, str],
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Apply the new TASK21 policy without changing historical approval."""
    value = candidate.get("value", candidate.get("candidate"))
    evidence = decision.get("evidence", [])
    sanitized: list[dict[str, Any]] = []
    listing_matches: list[dict[str, Any]] = []
    corroboration_conflict = False
    for item in evidence:
        rel = item.get("source_path")
        digest = item.get("source_sha256")
        normalized_path = Path(rel).as_posix() if isinstance(rel, str) else None
        verified = (
            normalized_path is not None
            and isinstance(digest, str)
            and verified_sources.get(normalized_path) == digest
            and item.get("hash_status") == "verified"
        )
        if not verified:
            return False, "evidence_hash_or_pointer_unverified", sanitized
        field_value = item.get("value")
        source_type = item.get("source_type")
        field = item.get("field")
        entry = {
            "source_type": source_type,
            "source_scope": item.get("source_scope"),
            "field": field,
            "source_path": Path(rel).as_posix(),
            "source_sha256": digest,
            "hash_status": "verified",
            "epoch_evidence": copy.deepcopy(item.get("epoch") or {}),
            "value_match": _norm(field_value) == _norm(value),
        }
        sanitized.append(entry)
        if source_type == "listing_snapshot" and field == "full_location":
            if _norm(field_value) == _norm(value):
                listing_matches.append(entry)
            else:
                corroboration_conflict = True
        elif source_type == "verified_project_snapshot" and field == "address":
            if _norm(field_value) != _norm(value):
                corroboration_conflict = True

    if not isinstance(value, str) or not value.strip():
        return False, "candidate_district_missing", sanitized
    if len(listing_matches) != 1:
        return (
            False,
            "explicit_listing_district_evidence_missing_or_ambiguous",
            sanitized,
        )
    if corroboration_conflict:
        return False, "listing_project_or_epoch_evidence_conflict", sanitized
    if decision.get("raw", {}).get("city_raw") != observation.get("city"):
        return False, "source_city_mismatch", sanitized

    historical = decision.get("old_claims") or {}
    historical_values = [
        claim.get("candidate")
        for claim in historical.values()
        if isinstance(claim, dict) and claim.get("candidate")
    ]
    if any(_norm(old_value) != _norm(value) for old_value in historical_values):
        return False, "historical_epoch_claim_conflict", sanitized

    return (
        True,
        "explicit_listing_label_verified; administrative_epoch_not_inferred",
        sanitized,
    )


def _sanitize_evidence_refs(
    decision: dict[str, Any], verified_sources: dict[str, str]
) -> list[dict[str, Any]]:
    result = []
    for item in decision.get("evidence", []):
        relative = item.get("source_path")
        digest = item.get("source_sha256")
        normalized = Path(relative).as_posix() if isinstance(relative, str) else None
        if (
            normalized is None
            or not isinstance(digest, str)
            or verified_sources.get(normalized) != digest
            or item.get("hash_status") != "verified"
        ):
            raise Task21Error("deferred decision evidence is not hash-verified")
        result.append(
            {
                "source_type": item.get("source_type"),
                "source_scope": item.get("source_scope"),
                "field": item.get("field"),
                "source_path": normalized,
                "source_sha256": digest,
                "hash_status": "verified",
                "epoch_evidence": copy.deepcopy(item.get("epoch") or {}),
            }
        )
    return result


def apply_district_policy(
    observations: Sequence[dict[str, Any]],
    decisions: dict[str, dict[str, Any]],
    overlays: dict[str, dict[str, Any]],
    verified_sources: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Apply, no-op, or defer all 163 reviewed records and add missing lineage."""
    by_id = {row["observation_id"]: copy.deepcopy(row) for row in observations}
    if len(by_id) != len(observations):
        raise Task21Error("v3 observation IDs are not unique")
    outcomes: list[dict[str, Any]] = []
    counts = {"applied": 0, "noop": 0, "deferred": 0}
    reason_counts: dict[str, int] = defaultdict(int)

    for oid in sorted(decisions):
        decision = decisions[oid]
        overlay = overlays[oid]
        candidate = overlay.get("district_candidate_legacy") or {}
        row = by_id[oid]
        status = decision.get("status")
        candidate_status = candidate.get("status")
        if status != candidate_status:
            raise Task21Error("TASK16b overlay/decision status mismatch")
        value = candidate.get("value", candidate.get("candidate"))
        before = row.get("district")
        prior_missing_reason = row.get("district_missing_reason")
        evidence: list[dict[str, Any]] = []
        if status != "accept_for_candidate_review":
            evidence = _sanitize_evidence_refs(decision, verified_sources)
            action = "deferred"
            reason = (
                "epoch_or_source_conflict"
                if status == "conflict"
                else "insufficient_evidence"
            )
            explanation = decision.get("missing_reason") or (
                "TASK16b explicitly marked the row as a source conflict."
                if status == "conflict"
                else "TASK16b abstained; do not infer a district value."
            )
        else:
            policy_ok, explanation, evidence = _evidence_decision(
                candidate, decision, row, verified_sources
            )
            if not policy_ok:
                action = "deferred"
                reason = (
                    "epoch_or_source_conflict"
                    if "conflict" in explanation or "mismatch" in explanation
                    else "insufficient_evidence"
                )
            elif before == value:
                action = "noop"
                reason = "already_matches_candidate"
            elif before is not None and str(before).strip():
                action = "deferred"
                reason = "existing_district_epoch_conflict"
                explanation = (
                    "A non-missing parent district differs from the source-label "
                    "candidate; no crosswalk/overwrite is authorized by this task."
                )
            else:
                action = "applied"
                reason = "explicit_listing_label"
                row["district"] = value
                row["district_missing_reason"] = None

        counts[action] += 1
        reason_counts[reason] += 1
        row["district_missing"] = not bool(
            isinstance(row.get("district"), str) and row["district"].strip()
        )
        if action in {"applied", "noop"}:
            row["district_epoch_status"] = SOURCE_LABEL_EPOCH
        elif row["district_missing"]:
            row["district_epoch_status"] = "unresolved_or_missing"
        else:
            row["district_epoch_status"] = PARENT_EPOCH
        row["task21_district_lineage"] = {
            "schema_version": "task21.district_lineage.v1",
            "policy_version": POLICY_VERSION,
            "policy_decision": action,
            "reason_code": reason,
            "reason": explanation,
            "field": "district",
            "parent_before": before,
            "candidate_value": value,
            "value_after": row.get("district"),
            "historical_task16b_status": status,
            "historical_approval_status": candidate.get("approval_status", "proposed"),
            "historical_approval_changed": False,
            "district_epoch_status": row["district_epoch_status"],
            "administrative_epoch_inferred": False,
            "parent_missing_reason_before": prior_missing_reason,
            "district_missing_after": row["district_missing"],
            "source_tasks": ["16b", "21"],
            "evidence": evidence,
        }
        outcomes.append(
            {
                "observation_id": oid,
                "partition": row["partition"],
                "property_cluster_id": row["property_cluster_id"],
                "source_listing_id": row["source_listing_id"],
                "candidate_value": value,
                "before": before,
                "after": row.get("district"),
                "decision_status": status,
                "historical_approval_status": candidate.get(
                    "approval_status", "proposed"
                ),
                "action": action,
                "reason_code": reason,
                "reason": explanation,
                "district_missing_after": row["district_missing"],
                "district_epoch_status": row["district_epoch_status"],
                "evidence": evidence,
            }
        )

    decision_ids = set(decisions)
    for row in by_id.values():
        if row["observation_id"] in decision_ids:
            continue
        row["district_missing"] = not bool(
            isinstance(row.get("district"), str) and row["district"].strip()
        )
        row["district_epoch_status"] = (
            "unresolved_or_missing" if row["district_missing"] else PARENT_EPOCH
        )

    result = [by_id[row["observation_id"]] for row in observations]
    ledger = {
        "schema_version": "task21.district_corrections.v1",
        "policy_version": POLICY_VERSION,
        "historical_approval_mutated": False,
        "decision_population": len(outcomes),
        "outcomes": outcomes,
    }
    counts_doc = {
        "schema_version": "task21.district_counts.v1",
        "rows": len(result),
        "partition_counts": dict(EXPECTED_PARTITIONS),
        "reviewed_decision_rows": len(outcomes),
        "applied": counts["applied"],
        "noop": counts["noop"],
        "deferred": counts["deferred"],
        "unaffected_rows_without_task16b_decision": len(result) - len(outcomes),
        "deferred_reason_counts": dict(sorted(reason_counts.items())),
        "district_missing_before": sum(
            not bool(isinstance(row.get("district"), str) and row["district"].strip())
            for row in observations
        ),
        "district_missing_after": sum(row["district_missing"] for row in result),
        "by_partition": {
            partition: {
                action: sum(
                    item["partition"] == partition and item["action"] == action
                    for item in outcomes
                )
                for action in ("applied", "noop", "deferred")
            }
            for partition in EXPECTED_PARTITIONS
        },
        "epoch_policy": {
            "applied_values": SOURCE_LABEL_EPOCH,
            "administrative_crosswalk_applied": False,
            "source_fetch_time_is_not_effective_time": True,
        },
    }
    return result, outcomes, {"ledger": ledger, "counts": counts_doc}


def _normalize_key(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return unicodedata.normalize("NFC", " ".join(value.split()))


def _epoch_status(row: dict[str, Any]) -> str:
    status = row.get("district_epoch_status")
    if status in {SOURCE_LABEL_EPOCH, PARENT_EPOCH}:
        return status
    return "missing"


def _district_key(row: dict[str, Any]) -> tuple[str, str] | None:
    district = _normalize_key(row.get("district"))
    epoch = _epoch_status(row)
    if district is None or epoch == "missing":
        return None
    return (epoch, district)


def _city_district_key(row: dict[str, Any]) -> tuple[str, str, str] | None:
    city = _normalize_key(row.get("city"))
    district = _normalize_key(row.get("district"))
    epoch = _epoch_status(row)
    if city is None or district is None or epoch == "missing":
        return None
    return (epoch, city, district)


def _token(value: tuple[str, ...] | None, *, missing: str = "__MISSING__") -> str:
    if value is None:
        return missing
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _cluster_reference_values(
    fit_rows: Sequence[dict[str, Any]],
) -> tuple[
    dict[tuple[str, ...], dict[str, list[float]]],
    dict[str, dict[str, list[float]]],
    dict[str, list[float]],
]:
    by_pair: dict[tuple[str, ...], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_city: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_global_cluster: dict[str, list[float]] = defaultdict(list)
    for row in fit_rows:
        asking, area = row.get("asking_price_vnd"), row.get("area_m2")
        if (
            not isinstance(asking, (int, float))
            or isinstance(asking, bool)
            or not isinstance(area, (int, float))
            or isinstance(area, bool)
            or not math.isfinite(float(asking))
            or not math.isfinite(float(area))
            or asking <= 0
            or area <= 0
        ):
            continue
        value = float(asking) / float(area)
        if not math.isfinite(value):
            continue
        cluster = str(row["property_cluster_id"])
        pair = _city_district_key(row)
        if pair is not None:
            by_pair[pair][cluster].append(value)
        city = _normalize_key(row.get("city"))
        if city is not None:
            by_city[city][cluster].append(value)
        by_global_cluster[cluster].append(value)
    return by_pair, by_city, by_global_cluster


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _cluster_medians(
    groups: dict[str, list[float]],
) -> list[float]:
    return [median for rows in groups.values() if (median := _median(rows)) is not None]


def _validate_fit_query(
    fit_rows: Sequence[dict[str, Any]],
    query_rows: Sequence[dict[str, Any]],
    fit_scope: str,
) -> None:
    if fit_scope not in {"train_oof", "train_to_validation"}:
        raise Task21Error("invalid feature fit scope")
    if any(row.get("partition") != "train" for row in fit_rows):
        raise Task21Error("district encoder/reference may fit train rows only")
    query_partitions = {"train"} if fit_scope == "train_oof" else {"validation"}
    if any(row.get("partition") not in query_partitions for row in query_rows):
        raise Task21Error("feature query contains a forbidden partition")
    fit_ids = {row.get("observation_id") for row in fit_rows}
    query_ids = {row.get("observation_id") for row in query_rows}
    fit_clusters = {row.get("property_cluster_id") for row in fit_rows}
    query_clusters = {row.get("property_cluster_id") for row in query_rows}
    fit_listings = {row.get("source_listing_id") for row in fit_rows}
    query_listings = {row.get("source_listing_id") for row in query_rows}
    if (
        None in fit_ids
        or None in query_ids
        or len(fit_ids) != len(fit_rows)
        or len(query_ids) != len(query_rows)
        or fit_ids & query_ids
        or None in fit_clusters
        or None in query_clusters
        or fit_clusters & query_clusters
        or None in fit_listings
        or None in query_listings
        or fit_listings & query_listings
    ):
        raise Task21Error("district reference fit/query leakage or duplicate IDs")


def _validate_cluster_locations(rows: Sequence[dict[str, Any]]) -> int:
    by_cluster: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for row in rows:
        city = _normalize_key(row.get("city"))
        district = _normalize_key(row.get("district"))
        epoch = _epoch_status(row)
        if city is not None and district is not None and epoch != "missing":
            by_cluster[str(row["property_cluster_id"])].add((epoch, city, district))
    conflicts = sum(len(keys) > 1 for keys in by_cluster.values())
    if conflicts:
        raise Task21Error("district/city labels conflict within a property cluster")
    return conflicts


def _district_features_for_scope(
    fit_rows: Sequence[dict[str, Any]],
    query_rows: Sequence[dict[str, Any]],
    *,
    fit_scope: str,
    base_features: dict[str, dict[str, Any]],
    fit_fold_id: str | int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    _validate_fit_query(fit_rows, query_rows, fit_scope)
    support_by_district: dict[tuple[str, str], set[str]] = defaultdict(set)
    support_by_pair: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in fit_rows:
        cluster = str(row["property_cluster_id"])
        dkey = _district_key(row)
        pkey = _city_district_key(row)
        if dkey is not None:
            support_by_district[dkey].add(cluster)
        if pkey is not None:
            support_by_pair[pkey].add(cluster)

    district_vocab = sorted(
        {
            _token(key)
            for key, clusters in support_by_district.items()
            if len(clusters) >= MIN_CLUSTER_SUPPORT
        }
    )
    pair_vocab = sorted(
        {
            _token(key)
            for key, clusters in support_by_pair.items()
            if len(clusters) >= MIN_CLUSTER_SUPPORT
        }
    )
    reserved = ["__MISSING__", "__RARE__", "__UNSEEN__"]

    by_pair_cluster, by_city, by_global_cluster = _cluster_reference_values(fit_rows)
    pair_values = {
        key: _median(_cluster_medians(cluster_values))
        for key, cluster_values in by_pair_cluster.items()
    }
    pair_cluster_counts = {
        key: len(cluster_values) for key, cluster_values in by_pair_cluster.items()
    }
    city_values = {
        key: _median(_cluster_medians(cluster_values))
        for key, cluster_values in by_city.items()
    }
    city_cluster_counts = {key: len(values) for key, values in by_city.items()}
    global_reference_values = _cluster_medians(by_global_cluster)
    global_value = _median(global_reference_values)
    global_support = len(global_reference_values)

    features: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    for query in query_rows:
        oid = query["observation_id"]
        dkey, pkey = _district_key(query), _city_district_key(query)
        missing = dkey is None
        dtoken = _token(dkey) if dkey is not None else "__MISSING__"
        ptoken = _token(pkey) if pkey is not None else "__MISSING__"
        dsupport = len(support_by_district.get(dkey, set())) if dkey else 0
        psupport = len(support_by_pair.get(pkey, set())) if pkey else 0
        dcategory = (
            dtoken
            if dtoken in district_vocab
            else "__RARE__"
            if dsupport > 0
            else "__UNSEEN__"
            if not missing
            else "__MISSING__"
        )
        pcategory = (
            ptoken
            if ptoken in pair_vocab
            else "__RARE__"
            if psupport > 0
            else "__UNSEEN__"
            if pkey is not None
            else "__MISSING__"
        )

        reference = None
        tier = "missing"
        reference_support = 0
        if pkey is not None and pair_cluster_counts.get(pkey, 0) >= MIN_CLUSTER_SUPPORT:
            reference = pair_values.get(pkey)
            tier = "city_district"
            reference_support = pair_cluster_counts[pkey]
        else:
            city = _normalize_key(query.get("city"))
            if (
                city is not None
                and city_cluster_counts.get(city, 0) >= MIN_CLUSTER_SUPPORT
            ):
                reference = city_values.get(city)
                tier = "city"
                reference_support = city_cluster_counts[city]
            elif global_support >= MIN_CLUSTER_SUPPORT:
                reference = global_value
                tier = "global"
                reference_support = global_support

        values = copy.deepcopy(base_features[oid]["features"])
        values.update(
            {
                "district_missing": int(missing),
                "district_epoch_category": _epoch_status(query),
                "district_category": dcategory,
                "city_district_category": pcategory,
                "district_support_clusters_log1p": math.log1p(dsupport),
                "city_district_reference_ppsqm": reference,
                "city_district_reference_tier": tier,
                "city_district_reference_support_clusters_log1p": math.log1p(
                    reference_support
                ),
            }
        )
        features.append(
            {
                "observation_id": oid,
                "partition": query["partition"],
                "fit_scope": fit_scope,
                "fit_fold_id": fit_fold_id,
                "features": values,
                "audit": {
                    "district_support_clusters": dsupport,
                    "city_district_support_clusters": psupport,
                    "city_district_reference_tier": tier,
                    "city_district_reference_support_clusters": reference_support,
                },
            }
        )
        references.append(
            {
                "observation_id": oid,
                "partition": query["partition"],
                "fit_scope": fit_scope,
                "fit_fold_id": fit_fold_id,
                "key": list(pkey) if pkey is not None else None,
                "value_ppsqm": reference,
                "tier": tier,
                "support_clusters": reference_support,
                "district_epoch_status": _epoch_status(query),
                "fit_target_policy": (
                    "train_cluster_median_oof; query clusters and listing revisions "
                    "excluded"
                ),
            }
        )

    encoding = {
        "fit_scope": fit_scope,
        "fit_fold_id": fit_fold_id,
        "fit_rows": len(fit_rows),
        "query_rows": len(query_rows),
        "fit_property_clusters": len({row["property_cluster_id"] for row in fit_rows}),
        "fit_ids_sha256": hashlib.sha256(
            "\n".join(sorted(str(row["observation_id"]) for row in fit_rows)).encode(
                "utf-8"
            )
        ).hexdigest(),
        "query_ids_sha256": hashlib.sha256(
            "\n".join(sorted(str(row["observation_id"]) for row in query_rows)).encode(
                "utf-8"
            )
        ).hexdigest(),
        "minimum_cluster_support": MIN_CLUSTER_SUPPORT,
        "nominal_encoding": (
            "fold-local vocabulary; tokens, not ordinal numeric codes"
        ),
        "reserved_categories": reserved,
        "district_vocabulary": reserved + district_vocab,
        "city_district_vocabulary": reserved + pair_vocab,
        "district_support_clusters": {
            _token(key): len(clusters)
            for key, clusters in sorted(support_by_district.items())
        },
        "city_district_support_clusters": {
            _token(key): len(clusters)
            for key, clusters in sorted(support_by_pair.items())
        },
    }
    return features, encoding, references


def _build_features(
    rows: list[dict[str, Any]], root: Path
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    train_ids, validation_ids, folds = task20.load_pinned_membership(root)
    working = task20._parent_working_rows(rows)
    lineage_by_id = {
        row["observation_id"]: row.get("task21_district_lineage") for row in rows
    }
    raw_by_id = {row["observation_id"]: row for row in rows}
    for row in working:
        source = raw_by_id[row["observation_id"]]
        lineage = (source.get("task20_lineage") or {}).get("project_id") or {}
        if lineage:
            row["identity_linkage_quality"] = lineage.get("identity_linkage_quality")
            row["profile_verification_status"] = lineage.get(
                "profile_verification_status", "unverified"
            )
        row["district"] = source.get("district")
        row["city"] = source.get("city")
        row["district_epoch_status"] = source.get("district_epoch_status") or (
            PARENT_EPOCH
            if _normalize_key(source.get("district")) is not None
            else "missing"
        )
        row["task21_district_lineage"] = lineage_by_id[row["observation_id"]]

    _validate_cluster_locations(working)

    base = task20._feature_block(working, folds, train_ids, validation_ids)
    base_by_id = {row["observation_id"]: row for row in base}
    by_id = {row["observation_id"]: row for row in working}
    out: list[dict[str, Any]] = []
    encodings: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    for index, fold in enumerate(folds["folds"], start=1):
        fit_rows = [by_id[oid] for oid in fold["fit_ids"]]
        query_rows = [by_id[oid] for oid in fold["oof_ids"]]
        fold_features, encoding, fold_references = _district_features_for_scope(
            fit_rows,
            query_rows,
            fit_scope="train_oof",
            base_features=base_by_id,
            fit_fold_id=fold.get("fold_id", index),
        )
        encodings.append(encoding)
        out.extend(fold_features)
        references.extend(fold_references)

    fit_rows = [by_id[oid] for oid in sorted(train_ids)]
    query_rows = [by_id[oid] for oid in sorted(validation_ids)]
    val_features, encoding, val_references = _district_features_for_scope(
        fit_rows,
        query_rows,
        fit_scope="train_to_validation",
        base_features=base_by_id,
        fit_fold_id="validation_train_fit",
    )
    encodings.append(encoding)
    out.extend(val_features)
    references.extend(val_references)
    out.sort(key=lambda row: row["observation_id"])
    references.sort(key=lambda row: row["observation_id"])
    if (
        len(out) != EXPECTED_ROWS
        or len({row["observation_id"] for row in out}) != EXPECTED_ROWS
    ):
        raise Task21Error("TASK21 feature block is not a 1:1 train/validation view")
    return out, {"fold_encodings": encodings}, references


def _lineage_outputs(
    rows: Sequence[dict[str, Any]], outcomes: Sequence[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    outcome_by_id = {row["observation_id"]: row for row in outcomes}
    missing_rows = []
    lineage_rows = []
    for row in rows:
        outcome = outcome_by_id.get(row["observation_id"])
        missing_rows.append(
            {
                "observation_id": row["observation_id"],
                "partition": row["partition"],
                "district_missing": row["district_missing"],
                "district_missing_reason": row.get("district_missing_reason"),
                "district_epoch_status": row["district_epoch_status"],
                "correction_action": outcome["action"] if outcome else "not_reviewed",
                "reason_code": outcome["reason_code"] if outcome else None,
            }
        )
        if outcome:
            lineage_rows.append(
                {
                    "observation_id": row["observation_id"],
                    "partition": row["partition"],
                    "fields": {
                        "district": {
                            "action": outcome["action"],
                            "before": outcome["before"],
                            "after": outcome["after"],
                            "source_evidence": outcome["evidence"],
                            "policy_version": POLICY_VERSION,
                            "historical_approval_status": outcome[
                                "historical_approval_status"
                            ],
                        },
                        "district_missing": {
                            "value": row["district_missing"],
                            "derived_from": "corrected_feature_value.district",
                            "reason_code": outcome["reason_code"],
                        },
                        "city_district_reference": {
                            "key_fields": ["city", "district", "district_epoch_status"],
                            "epoch_status": row["district_epoch_status"],
                            "fit_policy": (
                                "train cluster-median OOF; validation train-fit"
                            ),
                        },
                        "encoding": {
                            "fit_policy": (
                                "fold-local support/vocabulary; nominal tokens"
                            ),
                            "fit_scope": (
                                "train_oof"
                                if row["partition"] == "train"
                                else "train_to_validation"
                            ),
                        },
                    },
                }
            )
    return (
        {"schema_version": "task21.district_missing.v1", "records": missing_rows},
        {"schema_version": "task21.field_lineage.v1", "records": lineage_rows},
    )


def _write_run(
    root: Path,
    run_id: str,
    inputs: dict[str, Any],
    run_dir: Path,
    started: float,
    command: str,
) -> dict[str, Any]:
    if run_dir.exists():
        raise Task21Error(
            f"run directory already exists; refusing overwrite: {run_dir}"
        )
    run_dir.mkdir(parents=True, exist_ok=False)
    module_path = Path(__file__).resolve()
    runner_path = root / "scripts/run_luna_21_district_version.py"
    snapshot = run_dir / "code_snapshot"
    snapshot.mkdir()
    code_hashes: dict[str, dict[str, str]] = {}
    for src in (module_path, runner_path):
        destination = snapshot / src.name
        shutil.copyfile(src, destination)
        digest = sha256_file(src)
        if sha256_file(destination) != digest:
            raise Task21Error("task-owned code snapshot mismatch")
        code_hashes[src.name] = {
            "source_path": src.relative_to(root).as_posix(),
            "source_sha256": digest,
            "snapshot_path": destination.relative_to(run_dir).as_posix(),
            "snapshot_sha256": digest,
        }
    task20_helper = root / "src/avm/data/luna_20_dataset_version.py"
    task20_snapshot = snapshot / "task20_luna_20_dataset_version.py"
    shutil.copyfile(task20_helper, task20_snapshot)
    if sha256_file(task20_snapshot) != inputs["task20_helper_sha256"]:
        raise Task21Error("TASK20 helper snapshot differs from pinned v3 code")
    code_hashes["task20_feature_helper"] = {
        "source_path": task20_helper.relative_to(root).as_posix(),
        "source_sha256": inputs["task20_helper_sha256"],
        "snapshot_path": task20_snapshot.relative_to(run_dir).as_posix(),
        "snapshot_sha256": inputs["task20_helper_sha256"],
    }

    input_lock = {
        "schema_version": "task21.execution_input_lock.v1",
        "locked_before_merge": True,
        "dataset_merge_executed": False,
        "v3_parent": {
            "path": (V3_RUN / "observations.json").as_posix(),
            "sha256": V3_OBSERVATIONS_SHA256,
            "manifest_sha256": V3_MANIFEST_SHA256,
            "handoff_sha256": V3_HANDOFF_SHA256,
        },
        "task16b": {
            "path": TASK16B_RUN.as_posix(),
            "manifest_sha256": TASK16B_MANIFEST_SHA256,
            "handoff_sha256": TASK16B_HANDOFF_SHA256,
            "output_hashes": inputs["d16_handoff"]["output_hashes"],
            "verified_decision_evidence_paths": inputs["source_hashes"],
        },
        "fixed_cohort_sha256": task20.PINNED_COHORT_SHA256,
        "fixed_fold_manifest_sha256": task20.PINNED_FOLD_MANIFEST_SHA256,
        "task20_helper_sha256": inputs["task20_helper_sha256"],
        "policy_doc_hashes": inputs["policy_doc_hashes"],
        "code_hashes": code_hashes,
    }
    write_json(run_dir / "execution_input_lock.json", input_lock)

    v3_doc = inputs["v3_observations_doc"]
    original_rows = inputs["v3_observations"]
    observations, outcomes, application = apply_district_policy(
        original_rows,
        inputs["d16_decisions"],
        inputs["d16_overlays"],
        inputs["source_hashes"],
    )
    district_cluster_conflicts = _validate_cluster_locations(observations)
    feature_rows, encoding, references = _build_features(observations, root)
    x_columns = [
        "district_missing",
        "district_epoch_category",
        "district_category",
        "city_district_category",
        "district_support_clusters_log1p",
        "city_district_reference_ppsqm",
        "city_district_reference_tier",
        "city_district_reference_support_clusters_log1p",
        "project_id_category",
        "project_support_clusters_log1p",
        "project_reference_ppsqm",
    ]
    if any(set(row["features"]) != set(x_columns) for row in feature_rows):
        raise Task21Error("TASK21 feature allowlist mismatch")

    obs_out = copy.deepcopy(v3_doc)
    obs_out["schema_version"] = "task21.district_trainval_observations.v1"
    obs_out["version"] = "task21_district_feature_candidate_v1"
    obs_out["version_parent"] = {
        "task_id": "20_recovered_dataset_version",
        "run_id": V3_RUN.name,
        "path": (V3_RUN / "observations.json").as_posix(),
        "sha256": V3_OBSERVATIONS_SHA256,
    }
    obs_out["records"] = observations

    counts = application["counts"]
    counts["district_missing_before"] = sum(
        not bool(isinstance(row.get("district"), str) and row["district"].strip())
        for row in original_rows
    )
    counts["district_missing_after"] = sum(
        row["district_missing"] for row in observations
    )
    counts["task16b_decision_statuses"] = inputs["preflight_counts"]
    counts["task16b_evidence_paths_sha_verified"] = len(inputs["source_hashes"])
    counts["validation_target_used_for_fit_or_decision"] = False
    counts["test_rows_loaded"] = 0
    counts["district_cluster_location_conflicts"] = district_cluster_conflicts

    district_missing, field_lineage = _lineage_outputs(observations, outcomes)
    feature_dictionary = {
        "schema_version": "task21.feature_dictionary.v1",
        "feature_columns": x_columns,
        "nominal_encoding": (
            "fold-local vocabularies; tokens, not ordinal numeric encodings"
        ),
        "district_category": (
            "NFC district label + epoch; support >= 5 clusters, else "
            "RARE/UNSEEN/MISSING"
        ),
        "city_district_category": (
            "NFC city + district + epoch; support >= 5 clusters, else "
            "RARE/UNSEEN/MISSING"
        ),
        "district_missing": "Boolean from corrected district; never imputed",
        "city_district_reference_ppsqm": (
            "Train-label reference by city/district/epoch; cluster medians, "
            "then median across clusters; OOF excludes query clusters/revisions"
        ),
        "reference_fallback_order": ["city_district", "city", "global", "missing"],
        "minimum_reference_support_clusters": MIN_CLUSTER_SUPPORT,
        "validation_policy": (
            "fit vocabulary/support/reference on all train; apply to validation"
        ),
        "forbidden_feature_fields": [
            "observation_id",
            "source_listing_id",
            "property_cluster_id",
            "project_id",
            "asking_price_vnd",
            "price_per_m2",
            "url",
            "contact",
        ],
    }
    city_district_ref_doc = {
        "schema_version": "task21.city_district_reference.v1",
        "reference_fit": "train-only; fixed-fold OOF and validation train-fit",
        "target_used_for_candidate_decisions": False,
        "records": references,
    }
    x_doc = {
        "schema_version": "task21.X_district_candidate_feature_block.v1",
        "feature_columns": x_columns,
        "records": feature_rows,
    }
    summary = {
        "schema_version": "task21.summary.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "candidate_district_values_applied_trainval",
        "parent_v3_observations_sha256": V3_OBSERVATIONS_SHA256,
        "official_adoption": False,
        "historical_approval_changed": False,
        "target_used_for_district_decisions": False,
        "test_rows_or_targets_loaded": False,
        "counts": counts,
        "runtime_seconds": round(time.monotonic() - started, 3),
    }
    outputs: dict[str, Any] = {
        "observations.json": obs_out,
        "corrections.json": application["ledger"],
        "counts.json": counts,
        "changes.json": {
            "schema_version": "task21.changes.v1",
            "parent_version_sha256": V3_OBSERVATIONS_SHA256,
            "corrected_field": "district",
            "applied": counts["applied"],
            "noop": counts["noop"],
            "deferred": counts["deferred"],
            "district_missing_before": counts["district_missing_before"],
            "district_missing_after": counts["district_missing_after"],
            "historical_approval_changed": False,
            "district_epoch_crosswalk_applied": False,
        },
        "district_missing.json": district_missing,
        "field_lineage.json": field_lineage,
        "city_district_reference.json": city_district_ref_doc,
        "district_encoding.json": {
            "schema_version": "task21.district_encoding.v1",
            "feature_columns": x_columns,
            "encoding": encoding,
        },
        "feature_dictionary.json": feature_dictionary,
        "X_district_candidate_feature_block.json": x_doc,
        "unresolved_queue.json": {
            "schema_version": "task21.unresolved_queue.v1",
            "records": [row for row in outcomes if row["action"] == "deferred"],
        },
        "conflicts.json": {
            "schema_version": "task21.conflicts.v1",
            "records": [
                row
                for row in outcomes
                if row["reason_code"]
                in {
                    "epoch_or_source_conflict",
                    "existing_district_epoch_conflict",
                }
            ],
        },
        "parent_contract.json": {
            "schema_version": "task21.parent_contract.v1",
            "parent_version": "TASK20 v3 train/validation candidate",
            "parent_observations_sha256": V3_OBSERVATIONS_SHA256,
            "rows": EXPECTED_ROWS,
            "partitions": EXPECTED_PARTITIONS,
            "train_clusters": EXPECTED_TRAIN_CLUSTERS,
            "district_update_policy": POLICY_VERSION,
            "test_rows_loaded": 0,
        },
        "summary.json": summary,
    }
    for filename, value in outputs.items():
        write_json(run_dir / filename, value)

    checks = [
        "Pinned TASK20 v3 and TASK16b handoffs/manifests/output hashes: pass",
        f"Verified TASK16b evidence source hashes: {len(inputs['source_hashes'])}",
        (
            "District applied/noop/deferred: "
            f"{counts['applied']}/{counts['noop']}/{counts['deferred']}"
        ),
        "IDs, clusters, labels, partitions and row order preserved: pass",
        f"Conflicting district/city clusters: {district_cluster_conflicts}",
        "Historical approvals changed: no",
        "District epoch mapped to current administration: no",
        "Train OOF cluster/listing leakage checks and validation train-only fit: pass",
        "Test rows/targets loaded: 0",
        "Feature allowlist and strict JSON/NFC/finite values: pass",
    ]
    (run_dir / "checks.txt").write_text("\n".join(checks) + "\n", encoding="utf-8")
    limitations = [
        "Candidate train/validation version only; no test rows or targets were loaded.",
        (
            "Applied district values are exact source listing labels. Their "
            "effective administrative epoch is not inferred; no current-boundary "
            "crosswalk was applied."
        ),
        (
            "TASK16b approval labels remain proposed; TASK21 records a separate "
            "candidate policy decision."
        ),
        (
            "Abstain/conflict cases remain deferred. Reference/encoding is a "
            "candidate artifact, not a benchmark or official input."
        ),
        "The research notes were not used to decide district values.",
    ]
    (run_dir / "limitations.txt").write_text(
        "\n".join(limitations) + "\n", encoding="utf-8"
    )

    code_output_hashes = {
        info["snapshot_path"]: info["snapshot_sha256"] for info in code_hashes.values()
    }
    output_hashes = {
        path.relative_to(run_dir).as_posix(): sha256_file(path)
        for path in run_dir.rglob("*")
        if path.is_file() and path.name not in {"manifest.json", "handoff.json"}
    }
    if not code_output_hashes.keys() <= output_hashes.keys():
        raise Task21Error("code snapshot absent from manifest output map")
    manifest = {
        "schema_version": "task21.manifest.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "candidate_district_values_applied_trainval",
        "execution": {
            "command": command,
            "runtime_seconds": round(time.monotonic() - started, 3),
            "merge_executed": True,
        },
        "input_hashes": {
            "v3_manifest": {
                "path": (V3_RUN / "manifest.json").as_posix(),
                "sha256": V3_MANIFEST_SHA256,
            },
            "v3_handoff": {
                "path": (V3_RUN / "handoff.json").as_posix(),
                "sha256": V3_HANDOFF_SHA256,
            },
            "v3_observations": {
                "path": (V3_RUN / "observations.json").as_posix(),
                "sha256": V3_OBSERVATIONS_SHA256,
            },
            "task20_feature_helper": {
                "path": "src/avm/data/luna_20_dataset_version.py",
                "sha256": inputs["task20_helper_sha256"],
                "pinned_by_v3_output": "code_snapshot/luna_20_dataset_version.py",
            },
            "task16b_manifest": {
                "path": (TASK16B_RUN / "manifest.json").as_posix(),
                "sha256": TASK16B_MANIFEST_SHA256,
            },
            "task16b_handoff": {
                "path": (TASK16B_RUN / "handoff.json").as_posix(),
                "sha256": TASK16B_HANDOFF_SHA256,
            },
            "task16b_handoff_outputs": inputs["d16_handoff"]["output_hashes"],
            "task16b_decision_evidence_sources": inputs["source_hashes"],
            "fixed_cohort": {
                "path": task20.PINNED_COHORT.as_posix(),
                "sha256": task20.PINNED_COHORT_SHA256,
            },
            "fixed_fold_manifest": {
                "path": task20.PINNED_FOLD_MANIFEST.as_posix(),
                "sha256": task20.PINNED_FOLD_MANIFEST_SHA256,
            },
            "policy_docs": inputs["policy_doc_hashes"],
        },
        "code_hashes": code_hashes,
        "outputs": output_hashes,
        "provenance": {
            "source_decision_policy": POLICY_VERSION,
            "task16b_historical_approval_changed": False,
            "target_used_for_correction_decisions": False,
            "test_rows_or_targets_loaded": False,
            "district_effective_epoch_inferred": False,
            "unicode": "UTF-8_NFC",
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    manifest_sha = sha256_file(run_dir / "manifest.json")
    observations_sha = sha256_file(run_dir / "observations.json")
    handoff = {
        "schema_version": "task21.handoff.v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": manifest["status"],
        "dataset_version_created": True,
        "official_adoption": False,
        "observations_path": (run_dir / "observations.json")
        .relative_to(root)
        .as_posix(),
        "observations_sha256": observations_sha,
        "manifest_path": (run_dir / "manifest.json").relative_to(root).as_posix(),
        "manifest_sha256": manifest_sha,
        "output_hashes": output_hashes,
        "counts": counts,
        "historical_approval_changed": False,
    }
    write_json(run_dir / "handoff.json", handoff)
    _verify_outputs(
        run_dir,
        {
            **output_hashes,
            "manifest.json": manifest_sha,
            "observations.json": observations_sha,
        },
    )
    return {
        "manifest_sha256": manifest_sha,
        "handoff_sha256": sha256_file(run_dir / "handoff.json"),
        "observations_sha256": observations_sha,
        "outputs_verified": len(output_hashes),
        "counts": counts,
    }


def run(root: Path, run_id: str, command: str) -> dict[str, Any]:
    if not run_id or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for char in run_id
    ):
        raise Task21Error(
            "run_id must contain only letters, digits, underscore, or hyphen"
        )
    inputs = preflight(root)
    run_dir = _inside_root(root / DELIVERY_ROOT / run_id, root)
    started = time.monotonic()
    return _write_run(root, run_id, inputs, run_dir, started, command)


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tạo TASK21 district-corrected candidate từ TASK20 v3 đã pin."
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    command = "python scripts/run_luna_21_district_version.py " + " ".join(
        ["--run-id", args.run_id]
    )
    result = run(args.root.resolve(), args.run_id, command)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
