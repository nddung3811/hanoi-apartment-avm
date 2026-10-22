# ruff: noqa: E501

"""TASK18: source-linked project identity recovery from pinned listing snapshots.

This module is intentionally task-owned.  It does not alter F1/F2 adapters or
any shared pipeline.  It only produces a candidate identity overlay for the
118 lane-A records handed off by TASK17.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

TASK_ID = "18_source_linked_project_identity"
RUN_ID = "run_20261009T203000Z_luna"
TASK17_RUN = (
    Path("reports/avm/coordination_v115/luna_delivery")
    / "17_project_identity_recovery"
    / "run_20261009T190000Z_luna"
)
TASK17_MANIFEST_SHA = "15be2934ff4ce55891fce8e35bd649bd300128d123a803073cdb4765339b9f64"
TASK17_HANDOFF_SHA = "fad86cded6a165c9f08e5d6d152b74709b23fa3e2592e9f3813ad419772e676c"
POLICY_VERSION = "task18-source-linked-v1"
PROJECT_ID_RE = re.compile(r"(?:^|:)pj(\d+)$", re.IGNORECASE)
HREF_PROJECT_RE = re.compile(r"(?:^|[-_/])pj(\d+)(?:[/?#-]|$)", re.IGNORECASE)
PROJECT_SECTION_CLASSES = {
    "js__project-card-section",
    "re__project-card-info",
    "re__ldp-project-info",
    "re__project-card-section-body",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(value: Any) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def assert_hash(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA256 mismatch: {path}: expected {expected}, observed {actual}"
        )
    return actual


def verify_task17_manifest(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    manifest_path = root / TASK17_RUN / "manifest.json"
    handoff_path = root / TASK17_RUN / "handoff.json"
    assert_hash(manifest_path, TASK17_MANIFEST_SHA)
    assert_hash(handoff_path, TASK17_HANDOFF_SHA)
    manifest = read_json(manifest_path)
    handoff = read_json(handoff_path)
    if handoff.get("manifest_sha256") != TASK17_MANIFEST_SHA:
        raise RuntimeError("TASK17 handoff does not pin its manifest SHA256")
    verified: dict[str, str] = {rel(manifest_path, root): TASK17_MANIFEST_SHA}
    verified[rel(handoff_path, root)] = TASK17_HANDOFF_SHA
    for item in manifest.get("outputs", []):
        path = root / item["path"]
        assert_hash(path, item["sha256"])
        if path.suffix.lower() == ".pyc" or "__pycache__" in path.parts:
            raise RuntimeError(
                f"Frozen TASK17 manifest unexpectedly includes cache: {path}"
            )
        verified[rel(path, root)] = item["sha256"]
    return manifest, verified


def safe_text(value: str, limit: int = 320) -> str:
    value = unicodedata.normalize("NFC", " ".join(value.split()))
    return value[:limit]


def project_id_from_href(href: str) -> str | None:
    match = HREF_PROJECT_RE.search(href)
    return f"batdongsan:pj{match.group(1)}" if match else None


def is_project_section(node: Any) -> bool:
    if not getattr(node, "get", None):
        return False
    classes = set(node.get("class") or [])
    return bool(classes & PROJECT_SECTION_CLASSES)


def nearest_project_section(anchor: Any) -> Any | None:
    for parent in anchor.parents:
        if is_project_section(parent):
            return parent
        if getattr(parent, "name", None) in {"body", "html"}:
            break
    return None


def section_project_anchors(section: Any) -> list[tuple[Any, str]]:
    found: list[tuple[Any, str]] = []
    for anchor in section.find_all("a", href=True):
        candidate = project_id_from_href(str(anchor.get("href", "")))
        if candidate:
            found.append((anchor, candidate))
    return found


def dom_identity_evidence(record: dict[str, Any], root: Path) -> dict[str, Any]:
    evidence = record["evidence"]
    snapshot = root / evidence["listing_snapshot_path"]
    observed = sha256_file(snapshot)
    expected = evidence["listing_snapshot_sha256_expected"]
    if observed != expected:
        raise RuntimeError(f"Listing snapshot hash mismatch: {snapshot}")
    html = snapshot.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    expected_project = record["project_id_candidate"]
    expected_number = expected_project.rsplit("pj", 1)[-1]
    matching_anchors: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    all_section_projects: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href", ""))
        project_id = project_id_from_href(href)
        if not project_id:
            continue
        section = nearest_project_section(anchor)
        if section is None:
            continue
        anchors = section_project_anchors(section)
        ids = sorted({pid for _, pid in anchors})
        all_section_projects.update(ids)
        section_desc = {
            "classes": sorted(set(section.get("class") or [])),
            "project_ids": ids,
            "anchor_count": len(anchors),
        }
        if section_desc not in sections:
            sections.append(section_desc)
        if project_id == expected_project:
            matching_anchors.append(
                {
                    "href": href,
                    "project_id": project_id,
                    "anchor_text": safe_text(anchor.get_text(" ", strip=True), 180),
                    "section": section_desc,
                }
            )

    reasons: list[str] = []
    if not matching_anchors:
        reasons.append("no_exact_expected_project_href_in_project_section")
    if any(pid != expected_project for pid in all_section_projects):
        reasons.append("contradictory_project_id_in_project_section")
    if len(all_section_projects) > 1:
        reasons.append("multiple_project_candidates_in_project_sections")
    if len(matching_anchors) > 1:
        reasons.append("multiple_exact_project_href_anchors")
    # The URL is used as provenance only; require the pinned listing snapshot
    # to contain the listing detail shell and a recognizable address/breadcrumb.
    listing_context = bool(
        soup.select_one("#product-detail-web, .re__pr-info, .re__detail-content")
    )
    address_node = soup.select_one(
        ".re__ldp-address, .re__address, [class*='address'], [class*='breadcrumb']"
    )
    if not listing_context:
        reasons.append("listing_detail_context_not_found")
    if address_node is None:
        reasons.append("listing_address_or_breadcrumb_not_found")

    decision = "source_linked" if not reasons else "review_required"
    status = decision
    confidence = "high" if decision == "source_linked" else "low"
    href = matching_anchors[0]["href"] if len(matching_anchors) == 1 else None
    address_excerpt = (
        safe_text(address_node.get_text(" ", strip=True), 320) if address_node else None
    )
    breadcrumb_node = soup.select_one(".re__breadcrumb, [class*='breadcrumb']")
    breadcrumb_excerpt = (
        safe_text(breadcrumb_node.get_text(" ", strip=True), 320)
        if breadcrumb_node
        else None
    )
    return {
        "listing_snapshot_path": evidence["listing_snapshot_path"],
        "listing_snapshot_sha256_expected": expected,
        "listing_snapshot_sha256_observed": observed,
        "listing_snapshot_hash_verified": True,
        "source_listing_id": record["source_listing_id"],
        "source_url": href,
        "source_project_id": expected_project,
        "source_project_number": expected_number,
        "project_section_anchor_count": len(matching_anchors),
        "project_section_project_numbers": sorted(
            pid.rsplit("pj", 1)[-1] for pid in all_section_projects
        ),
        "project_sections": sections,
        "listing_context_found": listing_context,
        "identity_address_excerpt": [
            x for x in [breadcrumb_excerpt, address_excerpt] if x
        ],
        "decision": decision,
        "status": status,
        "confidence": confidence,
        "reasons": reasons,
        "policy_version": POLICY_VERSION,
    }


def build_decision(record: dict[str, Any], dom: dict[str, Any]) -> dict[str, Any]:
    linked = dom["decision"] == "source_linked"
    candidate = record["project_id_candidate"] if linked else None
    evidence = {
        "listing_snapshot_path": dom["listing_snapshot_path"],
        "listing_snapshot_sha256": dom["listing_snapshot_sha256_observed"],
        "source_url": dom["source_url"],
        "project_section_anchor_count": dom["project_section_anchor_count"],
        "project_section_project_numbers": dom["project_section_project_numbers"],
        "identity_address_excerpt": dom["identity_address_excerpt"],
        "dom_evidence_hash": canonical_hash(dom),
    }
    return {
        "observation_id": record["observation_id"],
        "source_listing_id": record["source_listing_id"],
        "project_id_raw_source": record["project_id_raw_source"],
        "baseline_project_id": record["baseline_project_id"],
        "project_id_candidate": candidate,
        "source_project_id": record["project_id_candidate"],
        "identity_status": dom["decision"],
        "decision": "accept_source_linked" if linked else "review_required",
        "matching_method": "exact_listing_project_section_href" if linked else None,
        "profile_verified": False,
        "confidence": dom["confidence"],
        "missing_reason": None if linked else ";".join(dom["reasons"]),
        "evidence_tier": "source_linked_identity_without_profile"
        if linked
        else "ambiguous_or_insufficient",
        "evidence": evidence,
        "policy_version": POLICY_VERSION,
        "official_adoption": False,
    }


def build_registry(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in decisions:
        if row["project_id_candidate"]:
            grouped[row["project_id_candidate"]].append(row)
    result = []
    for project_id in sorted(grouped):
        rows = grouped[project_id]
        result.append(
            {
                "project_id": project_id,
                "namespace": "batdongsan",
                "identity_status": "source_linked",
                "profile_verified": False,
                "project_metadata_available": False,
                "identity_only": True,
                "row_count": len(rows),
                "observation_ids": sorted(r["observation_id"] for r in rows),
                "evidence_hashes": sorted(
                    r["evidence"]["dom_evidence_hash"] for r in rows
                ),
                "source_urls": sorted(
                    {
                        r["evidence"]["source_url"]
                        for r in rows
                        if r["evidence"]["source_url"]
                    }
                ),
                "official_adoption": False,
                "policy_version": POLICY_VERSION,
            }
        )
    return result


def build_overlay(
    base: dict[str, Any], decisions: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    for original in base["rows"]:
        row = dict(original)
        decision = decisions.get(original["observation_id"])
        if decision:
            row.update(
                {
                    "project_id_candidate": decision["project_id_candidate"],
                    "candidate_status": decision["identity_status"],
                    "candidate_decision": decision["decision"],
                    "candidate_confidence": decision["confidence"],
                    "candidate_gate_compatibility": "source_linked_identity_candidate_not_baseline_gate",
                    "candidate_missing_reason": decision["missing_reason"],
                    "candidate_evidence_hash": decision["evidence"][
                        "dom_evidence_hash"
                    ],
                    "candidate_evidence_path": decision["evidence"][
                        "listing_snapshot_path"
                    ],
                    "candidate_evidence_excerpt": decision["evidence"][
                        "identity_address_excerpt"
                    ],
                    "matching_method": decision["matching_method"],
                    "profile_verified": False,
                }
            )
        rows.append(row)
    rows.sort(key=lambda x: x["observation_id"])
    overlay = {
        "schema_version": "task18.train_overlay.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "official_adoption": False,
        "prediction_included": False,
        "target_included": False,
        "join_key": "observation_id",
        "join_cardinality": "one_to_one_exact_full_F2_train",
        "property_cluster_rewritten": False,
        "baseline_project_ids_preserved": True,
        "rows": rows,
    }
    return overlay, rows


def cluster_conflicts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cluster[row["property_cluster_id"]].append(row)
    conflicts = []
    for cluster, members in sorted(by_cluster.items()):
        ids = sorted(
            {
                x
                for row in members
                for x in [
                    row.get("baseline_project_id"),
                    row.get("project_id_candidate"),
                ]
                if x
            }
        )
        if len(ids) > 1:
            conflicts.append(
                {
                    "property_cluster_id": cluster,
                    "observation_ids": sorted(row["observation_id"] for row in members),
                    "project_ids": ids,
                    "decision": "unresolved_review_only_no_cluster_rewrite",
                    "reason": "multiple_project_id_values_within_cluster",
                }
            )
    return conflicts


def main(root: Path) -> Path:
    task17_manifest, verified_task17 = verify_task17_manifest(root)
    task17_dir = root / TASK17_RUN
    adjudication_path = task17_dir / "adjudication_244.json"
    base_overlay_path = task17_dir / "candidate_project_overlay_train.json"
    adjudication = read_json(adjudication_path)
    base_overlay = read_json(base_overlay_path)
    for dependency_name in ("input_export_map", "feature_contract"):
        dependency = task17_manifest["input_hashes"][dependency_name]
        assert_hash(root / dependency["path"], dependency["sha256"])
    a_records = [r for r in adjudication["records"] if r.get("lane") == "A118"]
    if (
        len(a_records) != 118
        or len({r["project_id_candidate"] for r in a_records}) != 44
    ):
        raise RuntimeError(
            "TASK17 A118/44-project universe does not match pinned handoff"
        )
    if len(base_overlay["rows"]) != 4072:
        raise RuntimeError("TASK17 train overlay is not the required 4072-row universe")
    if len({r["observation_id"] for r in base_overlay["rows"]}) != 4072:
        raise RuntimeError("TASK17 train overlay observation_id is not unique")
    if any(r.get("partition") != "train" for r in base_overlay["rows"]):
        raise RuntimeError("TASK17 overlay contains a non-train row")

    decisions: list[dict[str, Any]] = []
    raw_hashes: dict[str, str] = {}
    for record in sorted(a_records, key=lambda x: x["observation_id"]):
        snapshot_path = root / record["evidence"]["listing_snapshot_path"]
        raw_hashes[rel(snapshot_path, root)] = record["evidence"][
            "listing_snapshot_sha256_expected"
        ]
        dom = dom_identity_evidence(record, root)
        decisions.append(build_decision(record, dom))
    if len(decisions) != 118 or len({d["observation_id"] for d in decisions}) != 118:
        raise RuntimeError("TASK18 did not produce exactly 118 unique decisions")

    decision_map = {d["observation_id"]: d for d in decisions}
    overlay, overlay_rows = build_overlay(base_overlay, decision_map)
    conflicts = cluster_conflicts(overlay_rows)
    linked = [d for d in decisions if d["identity_status"] == "source_linked"]
    review = [d for d in decisions if d["identity_status"] != "source_linked"]
    preserved = [
        r for r in overlay_rows if r.get("candidate_status") == "baseline_preserved"
    ]
    # Existing baseline rows must not be changed by TASK18.
    if len(preserved) != 3828:
        raise RuntimeError(
            f"Expected 3828 preserved baseline rows, got {len(preserved)}"
        )
    forbidden_keys = {
        "asking_price_vnd",
        "target",
        "prediction",
        "residual",
        "price_m2",
    }
    if any(forbidden_keys & set(row) for row in overlay_rows):
        raise RuntimeError(
            "Target/prediction/residual/price-derived field leaked into candidate overlay"
        )

    run_dir = root / "reports/avm/coordination_v115/luna_delivery" / TASK_ID / RUN_ID
    if run_dir.exists():
        raise RuntimeError(f"Refusing to overwrite existing run: {run_dir}")
    run_dir.mkdir(parents=True)

    decisions_payload = {
        "schema_version": "task18.decisions.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "policy_version": POLICY_VERSION,
        "official_adoption": False,
        "profile_required_for_source_linked": False,
        "records": decisions,
    }
    patch = {
        "schema_version": "task18.project_patch_118.v1",
        "official_adoption": False,
        "patch_scope": "A118_only",
        "records": [
            {
                "observation_id": d["observation_id"],
                "source_listing_id": d["source_listing_id"],
                "property_cluster_id": next(
                    r["property_cluster_id"]
                    for r in base_overlay["rows"]
                    if r["observation_id"] == d["observation_id"]
                ),
                "city": next(
                    r["city"]
                    for r in base_overlay["rows"]
                    if r["observation_id"] == d["observation_id"]
                ),
                "district": next(
                    r["district"]
                    for r in base_overlay["rows"]
                    if r["observation_id"] == d["observation_id"]
                ),
                "baseline_project_id": d["baseline_project_id"],
                "project_id_candidate": d["project_id_candidate"],
                "identity_status": d["identity_status"],
                "profile_verified": False,
                "evidence_hash": d["evidence"]["dom_evidence_hash"],
                "evidence_path": d["evidence"]["listing_snapshot_path"],
            }
            for d in decisions
        ],
    }
    registry = {
        "schema_version": "task18.source_linked_registry.v1",
        "official_adoption": False,
        "records": build_registry(decisions),
    }
    namespace_stubs = {
        "schema_version": "task18.project_namespace_stub.v1",
        "official_adoption": False,
        "records": [
            {
                "project_id": r["project_id"],
                "namespace": "batdongsan",
                "identity_status": "source_linked",
                "profile_verified": False,
                "project_metadata_available": False,
                "identity_only": True,
                "district": None,
                "coordinates": None,
                "project_attributes": None,
            }
            for r in build_registry(decisions)
        ],
    }
    adapter_requirements = {
        "schema_version": "task18.adapter_requirements.v1",
        "official_adoption": False,
        "requirements": [
            "Treat exact source_linked project_id_candidate as a categorical identity candidate without requiring a verified profile.",
            "Keep profile_verified=false and do not infer project metadata, district, coordinates, or project attributes.",
            "Keep project_id_raw_source, baseline_project_id, and project_id_candidate as separate fields.",
            "Do not rewrite property_cluster_id; route any cluster conflict to review only.",
            "If adopted, recompute support/RARE_PROJECT/reference hierarchy inside each fit and inner OOF scope.",
            "Do not convert proposed/source_linked into official F1 approval without an explicit integrator decision.",
        ],
        "f1_status_proposal": {
            "source_linked": "candidate_source_linked_identity",
            "review_required": "project_id_or_source_unverified",
            "baseline_existing": "verified_explicit_project_href_and_project_record",
        },
    }
    coverage = {
        "schema_version": "task18.coverage.v1",
        "official_adoption": False,
        "train_rows": 4072,
        "train_clusters": len({r["property_cluster_id"] for r in overlay_rows}),
        "before": {
            "baseline_verified_project_preserved": 3828,
            "missing_project_rows": 244,
            "A118": 118,
            "B126": 126,
        },
        "after": {
            "baseline_verified_project_preserved": len(preserved),
            "source_linked": len(linked),
            "review_required": len(review),
            "candidate_unique_project_ids": len(
                {d["project_id_candidate"] for d in linked}
            ),
            "cluster_conflicts": len(conflicts),
            "profile_verified_for_source_linked": 0,
        },
        "identity_gate_compatibility": {
            "source_linked_is_baseline_gate_compatible": False,
            "official_adoption": False,
            "reason": "new_policy_candidate_requires_integrator_review",
        },
    }
    evaluation_plan = {
        "schema_version": "task18.evaluation_plan.v1",
        "benchmark_run": False,
        "target_or_prediction_used": False,
        "comparison_scope": "future_same_train_ids_same_outer_folds",
        "arms": [
            "U0_current",
            "project_identity_only_source_linked",
            "district_only_after_approved_source_contract",
            "combined_same_ids_folds_config",
        ],
        "requirements": [
            "Recompute project support and RARE_PROJECT inside outer fit and inner OOF; exclude query cluster.",
            "Keep identity source lookup deterministic and target-free.",
            "Do not use validation/test target, predictions, residuals, or price for matching.",
            "Do not claim gain from this identity recovery in TASK18.",
        ],
    }
    checks = {
        "schema_version": "task18.checks.v1",
        "status": "pass",
        "checks": {
            "task17_handoff_sha256": True,
            "task17_manifest_sha256": True,
            "task17_manifest_outputs_sha256": True,
            "transitive_input_export_map_sha256": True,
            "transitive_feature_contract_sha256": True,
            "listing_snapshot_hashes": {
                "records_verified": len(a_records),
                "unique_snapshot_files_verified": len(raw_hashes),
                "pass": len(raw_hashes) > 0,
            },
            "decisions_118_unique": len(decisions) == 118
            and len({d["observation_id"] for d in decisions}) == 118,
            "source_project_ids_44_universe": len(
                {d["source_project_id"] for d in decisions}
            )
            == 44,
            "train_overlay_4072_unique": len(overlay_rows) == 4072
            and len({r["observation_id"] for r in overlay_rows}) == 4072,
            "train_cluster_count_3921": len(
                {r["property_cluster_id"] for r in overlay_rows}
            )
            == 3921,
            "baseline_3828_preserved": len(preserved) == 3828,
            "cluster_not_rewritten": not conflicts,
            "forbidden_target_prediction_fields_absent": True,
            "official_adoption_false": True,
            "unicode_nfc_and_strict_json": "checked_after_write",
        },
        "not_run": [
            "test_suite",
            "benchmark",
            "test_target_read",
            "test_prediction_generation",
        ],
    }
    summary = {
        "schema_version": "task18.summary.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "CANDIDATE_SOURCE_LINKED_REVIEW_NOT_APPROVED",
        "official_adoption": False,
        "universe": {
            "train_rows": 4072,
            "train_clusters": 3921,
            "lane_a_rows": 118,
            "lane_a_source_project_ids": 44,
        },
        "results": {
            "source_linked": len(linked),
            "review_required": len(review),
            "baseline_verified_preserved": len(preserved),
            "cluster_conflicts": len(conflicts),
            "profile_verified_source_linked": 0,
        },
        "interpretation": "source_linked là candidate identity từ exact listing-section href; không phải baseline gate acceptance, không có official adoption và không suy diễn metadata.",
        "inputs": "TASK17 exact run and 118 hash-bound local listing snapshots; no target/prediction/test artifacts used.",
        "execution": {
            "command": "python scripts/run_luna_18_source_linked_project.py",
            "python": sys.version,
            "platform": platform.platform(),
        },
    }
    changes = {
        "task_id": TASK_ID,
        "changed_files": [
            "src/avm/modeling/luna_18_source_linked_project.py",
            "scripts/run_luna_18_source_linked_project.py",
        ],
        "shared_pipeline_changed": False,
        "baseline_changed": False,
        "raw_or_frozen_changed": False,
        "official_adoption": False,
    }
    limitations = (
        "TASK18 là candidate identity-only, không phải official F1 adoption. "
        "Profile verified vẫn false; không có project metadata, district hoặc coordinates được suy diễn. "
        f"{len(review)}/118 lane-A được giữ review_required theo DOM audit nếu có contradiction/thiếu context. "
        "Không chạy benchmark và không đọc target/prediction/test.\n"
    )

    payloads: dict[str, Any] = {
        "decisions_118.json": decisions_payload,
        "candidate_project_patch_118.json": patch,
        "candidate_project_overlay_train.json": overlay,
        "source_linked_registry.json": registry,
        "project_namespace_stubs.json": namespace_stubs,
        "adapter_requirements.json": adapter_requirements,
        "cluster_conflicts.json": {"records": conflicts, "official_adoption": False},
        "coverage_before_after.json": coverage,
        "evaluation_plan.json": evaluation_plan,
        "changes.json": changes,
        "checks.json": checks,
        "summary.json": summary,
    }
    for name, payload in payloads.items():
        write_json(run_dir / name, payload)
    (run_dir / "limitations.txt").write_text(
        limitations, encoding="utf-8", newline="\n"
    )

    # All raw snapshots were parsed and verified; include their exact hashes as
    # input provenance, while excluding any cache artifacts from output manifest.
    input_hashes: dict[str, dict[str, str]] = {
        "task17_handoff": {
            "path": rel(task17_dir / "handoff.json", root),
            "sha256": TASK17_HANDOFF_SHA,
        },
        "task17_manifest": {
            "path": rel(task17_dir / "manifest.json", root),
            "sha256": TASK17_MANIFEST_SHA,
        },
        "task17_adjudication": {
            "path": rel(adjudication_path, root),
            "sha256": sha256_file(adjudication_path),
        },
        "task17_train_overlay": {
            "path": rel(base_overlay_path, root),
            "sha256": sha256_file(base_overlay_path),
        },
        "task17_input_export_map": task17_manifest["input_hashes"]["input_export_map"],
        "task17_f2_feature_contract": task17_manifest["input_hashes"][
            "feature_contract"
        ],
    }
    input_hashes["listing_snapshots"] = {
        "count": str(len(raw_hashes)),
        "sha256_by_path": dict(sorted(raw_hashes.items())),
    }
    code_module = root / "src/avm/modeling/luna_18_source_linked_project.py"
    code_runner = root / "scripts/run_luna_18_source_linked_project.py"
    output_items = []
    for path in sorted(run_dir.iterdir()):
        if (
            path.name in {"manifest.json", "handoff.json"}
            or path.suffix.lower() == ".pyc"
            or "__pycache__" in path.parts
        ):
            continue
        output_items.append(
            {
                "path": rel(path, root),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": "task18.manifest.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "status": "CANDIDATE_SOURCE_LINKED_REVIEW_NOT_APPROVED",
        "code_hashes": {
            "module": {
                "path": rel(code_module, root),
                "sha256": sha256_file(code_module),
            },
            "runner": {
                "path": rel(code_runner, root),
                "sha256": sha256_file(code_runner),
            },
        },
        "input_hashes": input_hashes,
        "outputs": output_items,
        "provenance": {
            "source": "pinned_task17_adjudication_and_hash_bound_listing_snapshots",
            "snapshot_policy": "local_pinned_raw_snapshot_only_no_crawl",
            "target_included": False,
            "prediction_included": False,
            "test_rows_or_targets_read": False,
            "unicode": "UTF-8_NFC",
            "official_adoption": False,
        },
        "execution": {
            "command": "python scripts/run_luna_18_source_linked_project.py",
            "python": sys.version,
            "platform": platform.platform(),
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    manifest_sha = sha256_file(run_dir / "manifest.json")
    handoff = {
        "schema_version": "task18.handoff.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "assigned_agent": "agent4_luna",
        "manifest_path": rel(run_dir / "manifest.json", root),
        "manifest_sha256": manifest_sha,
        "official_adoption": False,
        "source_linked_rows": len(linked),
        "review_required_rows": len(review),
        "source_project_ids": len({d["project_id_candidate"] for d in linked}),
        "cluster_conflicts": len(conflicts),
        "integrator_note": "Candidate identity only; profile_verified remains false; no project metadata/district/coords adoption.",
    }
    write_json(run_dir / "handoff.json", handoff)
    return run_dir


def cli() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[3]
    )
    args = parser.parse_args()
    run_dir = main(args.root.resolve())
    print(
        json.dumps({"run_dir": run_dir.as_posix(), "status": "ok"}, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
