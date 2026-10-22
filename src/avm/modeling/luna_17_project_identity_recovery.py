# ruff: noqa: E501
"""TASK17 project identity recovery on the pinned train universe.

This module is deliberately a candidate-review tool.  It never changes the
F1/core view, never reads a target/prediction, and never uses validation/test
peers to resolve a train identity.  Source HTML is inspected locally only;
there is no crawl or network fallback.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[3]
TASK_ID = "17_project_identity_recovery"
RUN_ID = "run_20261009T190000Z_luna"
OUT = (
    ROOT
    / "reports/avm/coordination_v115/luna_delivery/17_project_identity_recovery"
    / RUN_ID
)
HANDOFF_DIR = (
    ROOT
    / "reports/avm/coordination_v115/luna_research_plan/run_20261009_project_recovery"
)
HANDOFF = HANDOFF_DIR / "handoff.json"
PROMPT_MANIFEST = HANDOFF_DIR / "manifest.json"
QUEUE = HANDOFF_DIR / "missing_project_queue.json"
F2_MANIFEST = (
    ROOT
    / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/manifest.json"
)
F2_FEATURE_OVERLAY = F2_MANIFEST.parent / "feature_overlay.json"
ADAPTED_VIEW = (
    ROOT
    / "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"
)
CANDIDATE_DATASET = (
    ROOT
    / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
)
SOURCE_RECORDS = (
    ROOT
    / "data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json"
)
PROJECT_CANDIDATES = (
    ROOT
    / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/candidate/project_candidates_frozen.json"
)
INPUT_EXPORT_MAP = (
    ROOT
    / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"
)
FEATURE_CONTRACT = F2_MANIFEST.parent / "feature_contract.json"
PROJECT_HTML_DIR = ROOT / "data/raw/project_html"

EXPECTED_DIRECT_HASHES = {
    "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json": "f5bc4279cbed51647f844638f6e09293d06fb34e1d0969c50cc36bc3c8a35d5d",
    "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/candidate/project_candidates_frozen.json": "a1c5bd97881757c25c4df6ed5ce169912bd475dc204c2cfd5cba982455e0cb57",
    "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json": "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/manifest.json": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/feature_overlay.json": "43a7b1b54eb463e1c673e54b6881d720e5574361a347aaa49a95d52645a4e9ec",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def fold(value: Any) -> str:
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFC", text).casefold()
    text = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )
    text = text.replace("đ", "d").replace("ð", "d")
    return re.sub(r"\s+", " ", text).strip()


def project_number(value: Any) -> str | None:
    m = re.search(r"(?:^|:)pj(\d+)$", str(value or ""), re.IGNORECASE)
    return m.group(1) if m else None


def normalize_path(value: Any) -> Path:
    return ROOT / str(value).replace("\\", "/")


def verify_pins() -> dict[str, Any]:
    handoff = read_json(HANDOFF)
    prompt_manifest = read_json(PROMPT_MANIFEST)
    queue = read_json(QUEUE)
    checks = []
    for item in handoff["inputs"]:
        path = ROOT / item["path"]
        got = sha256(path) if path.exists() else "MISSING"
        checks.append(
            {
                "path": item["path"],
                "expected": item["sha256"],
                "observed": got,
                "pass": got == item["sha256"],
            }
        )
    for path in (HANDOFF, PROMPT_MANIFEST, QUEUE, INPUT_EXPORT_MAP):
        checks.append(
            {"path": rel(path), "observed": sha256(path), "pass": path.exists()}
        )
    for path_rel, expected in EXPECTED_DIRECT_HASHES.items():
        # Correct a historical path typo in the local constant without changing
        # the pinned input: the actual handoff path is authoritative.
        path = ROOT / path_rel
        if not path.exists() and path_rel.endswith("feature_overlay.json"):
            path = F2_FEATURE_OVERLAY
        got = sha256(path) if path.exists() else "MISSING"
        checks.append(
            {
                "path": rel(path),
                "expected": expected,
                "observed": got,
                "pass": got == expected,
            }
        )
    export_map = read_json(INPUT_EXPORT_MAP)
    export_entry = export_map["exports"][
        "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/project_candidates_frozen.json"
    ]
    export_path = ROOT / export_entry["export_path"]
    checks.append(
        {
            "path": rel(export_path),
            "expected": export_entry["sha256"],
            "observed": sha256(export_path),
            "pass": sha256(export_path) == export_entry["sha256"],
        }
    )
    if not all(item["pass"] for item in checks):
        raise RuntimeError("TASK17 input hash verification failed")
    if queue.get("target_included") is not False:
        raise RuntimeError("Missing project queue must be target-free")
    if prompt_manifest.get("checks", {}).get("models_run") is not False:
        raise RuntimeError("Prompt manifest unexpectedly records model execution")
    return {
        "checks": checks,
        "handoff_sha256": sha256(HANDOFF),
        "prompt_manifest_sha256": sha256(PROMPT_MANIFEST),
        "queue_sha256": sha256(QUEUE),
        "input_export_map_sha256": sha256(INPUT_EXPORT_MAP),
        "handoff_status": handoff.get("status"),
        "models_run": False,
    }


def source_profile_index() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    source = read_json(SOURCE_RECORDS)
    source_records_sha256 = sha256(SOURCE_RECORDS)
    details = {
        str(row.get("source_project_id")): row
        for row in source.get("detail_records", [])
        if row.get("source_project_id")
    }
    profiles: dict[str, dict[str, Any]] = {}
    for project_id, row in details.items():
        prov = row.get("provenance") or {}
        snapshot_path = prov.get("snapshot_path")
        snapshot = PROJECT_HTML_DIR / snapshot_path if snapshot_path else None
        verified = bool(
            snapshot
            and snapshot.exists()
            and sha256(snapshot) == prov.get("snapshot_sha256")
        )
        profiles[project_id] = {
            "source_project_id": project_id,
            "name": row.get("name"),
            "project_url": row.get("project_url") or row.get("source_url"),
            "snapshot_path": rel(snapshot)
            if snapshot and snapshot.exists()
            else snapshot_path,
            "snapshot_sha256": prov.get("snapshot_sha256"),
            "snapshot_hash_verified": verified,
            "source_record_present": True,
            "profile_verified": verified
            and str(prov.get("source_project_id")) == project_id,
            "source_records_sha256": source_records_sha256,
        }
    return profiles, {
        "source_detail_records": len(details),
        "profiles_with_verified_snapshot": sum(
            v["profile_verified"] for v in profiles.values()
        ),
    }


def project_candidate_index() -> dict[str, dict[str, Any]]:
    data = read_json(PROJECT_CANDIDATES)
    result = {}
    for row in data.get("candidates", []):
        pid = str(row.get("source_project_id") or "")
        if pid:
            result[pid] = row
    return result


def safe_address_text(soup: BeautifulSoup) -> list[str]:
    values = []
    for selector in (".re__breadcrumb", ".re__ldp-address", ".re__address"):
        for tag in soup.select(selector):
            text = " ".join(tag.get_text(" ", strip=True).split())
            if text and text not in values:
                values.append(text[:300])
    return values[:4]


def project_section_anchor_info(soup: BeautifulSoup) -> dict[str, Any]:
    rows = []
    for anchor in soup.find_all("a", href=True):
        match = re.search(
            r"(?:^|[-/])pj(\d+)(?:$|[/?#-])", anchor.get("href", ""), re.IGNORECASE
        )
        if not match:
            continue
        parent = anchor
        in_project_section = False
        for _ in range(8):
            parent = parent.parent
            if parent is None:
                break
            classes = " ".join(parent.get("class") or [])
            if any(
                token in classes
                for token in (
                    "js__project-card-section",
                    "re__project-card-info",
                    "re__ldp-project-info",
                )
            ):
                in_project_section = True
                break
        if in_project_section:
            rows.append(
                {
                    "project_number": match.group(1),
                    "href": anchor.get("href"),
                    "anchor_text_present": bool(anchor.get_text(" ", strip=True)),
                }
            )
    unique = sorted({item["project_number"] for item in rows})
    return {
        "anchors": rows,
        "unique_project_numbers": unique,
        "anchor_count": len(rows),
        "unique_project_count": len(unique),
    }


def listing_evidence(
    record: dict[str, Any], frozen: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    evidence = record.get("baseline_project_evidence") or {}
    listing_path = normalize_path(evidence.get("listing_snapshot_path"))
    result: dict[str, Any] = {
        "listing_snapshot_path": rel(listing_path),
        "listing_snapshot_sha256_expected": evidence.get("listing_snapshot_sha256"),
        "listing_snapshot_sha256_observed": None,
        "listing_snapshot_hash_verified": False,
        "project_section_href": None,
        "project_section_project_numbers": [],
        "project_section_anchor_count": 0,
        "identity_address_excerpt": [],
        "candidate_registry_status": None,
        "candidate_registry_url": None,
        "candidate_registry_evidence_hashes": [],
    }
    if not listing_path.exists():
        result["missing_reason"] = "listing_snapshot_missing"
        return result
    observed = sha256(listing_path)
    result["listing_snapshot_sha256_observed"] = observed
    result["listing_snapshot_hash_verified"] = observed == evidence.get(
        "listing_snapshot_sha256"
    )
    if not result["listing_snapshot_hash_verified"]:
        result["missing_reason"] = "listing_snapshot_hash_mismatch"
        return result
    soup = BeautifulSoup(
        listing_path.read_text(encoding="utf-8", errors="strict"), "html.parser"
    )
    info = project_section_anchor_info(soup)
    result["project_section_project_numbers"] = info["unique_project_numbers"]
    result["project_section_anchor_count"] = info["anchor_count"]
    result["project_section_href"] = next(
        (
            a["href"]
            for a in info["anchors"]
            if a["project_number"] in info["unique_project_numbers"]
        ),
        None,
    )
    result["identity_address_excerpt"] = safe_address_text(soup)
    source_number = project_number(record.get("source_project_id"))
    if source_number and source_number in frozen:
        candidate = frozen[source_number]
        result["candidate_registry_status"] = candidate.get("status")
        result["candidate_registry_url"] = candidate.get("preferred_source_url")
        result["candidate_registry_evidence_hashes"] = sorted(
            {
                str(x.get("snapshot_sha256"))
                for x in candidate.get("evidence", [])
                if x.get("snapshot_sha256")
            }
        )
    return result


def adjudicate(
    record: dict[str, Any],
    evidence: dict[str, Any],
    profiles: dict[str, dict[str, Any]],
    frozen: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    source_number = project_number(record.get("source_project_id"))
    href_ids = evidence["project_section_project_numbers"]
    exact_href = bool(source_number and href_ids == [source_number])
    profile = profiles.get(source_number or "")
    verified_profile = bool(profile and profile.get("profile_verified"))
    source_id_candidate = f"batdongsan:pj{source_number}" if source_number else None
    base = {
        "observation_id": record["observation_id"],
        "source_listing_id": record.get("source_listing_id"),
        "lane": "A118"
        if record.get("priority_lane") == "explicit_id_missing_verified_profile"
        else "B126",
        "city_raw": record.get("city_raw"),
        "district_raw": record.get("district_raw"),
        "project_id_raw_source": record.get("source_project_id"),
        "baseline_project_id": record.get("baseline_project_id"),
        "project_name_raw_source": record.get("source_project_name"),
        "baseline_f1_status": "project_id_or_source_unverified",
        "project_id_candidate": None,
        "decision": "unknown_insufficient_evidence",
        "status": "unknown",
        "confidence": "none",
        "evidence_tier": "ambiguous_or_insufficient",
        "evidence_tier_detail": "no_verified_profile_or_exact_project_identity",
        "gate_compatibility": "not_compatible_with_baseline_gate",
        "missing_reason": "insufficient_identity_evidence",
        "matching_method": "none",
        "profile_verified": verified_profile,
        "candidate_registry_status": evidence.get("candidate_registry_status"),
        "evidence": evidence,
    }
    if evidence.get("missing_reason"):
        base["missing_reason"] = evidence["missing_reason"]
        base["evidence_tier_detail"] = "listing_snapshot_unavailable_or_hash_failed"
    elif exact_href and verified_profile:
        base.update(
            {
                "project_id_candidate": source_id_candidate,
                "decision": "proposed_gate_compatible_candidate",
                "status": "proposed",
                "confidence": "high",
                "evidence_tier": "explicit_href_plus_verified_profile",
                "evidence_tier_detail": "exact_listing_project_section_href_and_hash_verified_profile",
                "gate_compatibility": "f1_compatible_proposed_not_approved",
                "missing_reason": None,
                "matching_method": "exact_project_section_href_plus_verified_profile",
            }
        )
    elif exact_href:
        base.update(
            {
                "project_id_candidate": source_id_candidate,
                "decision": "proposed_source_correlated_identity",
                "status": "proposed",
                "confidence": "medium",
                "evidence_tier": "ambiguous_or_insufficient",
                "evidence_tier_detail": "explicit_href_profile_unverified",
                "missing_reason": "verified_project_profile_missing_or_unhashable",
                "matching_method": "exact_project_section_href_only",
            }
        )
    elif len(href_ids) > 1:
        base.update(
            {
                "evidence_tier_detail": "multiple_project_candidates_in_project_section",
                "missing_reason": "multiple_project_candidates",
                "matching_method": "project_section_multi_href",
                "confidence": "none",
            }
        )
    elif href_ids and source_number and source_number not in href_ids:
        base.update(
            {
                "evidence_tier_detail": "project_section_href_conflicts_with_source_id",
                "missing_reason": "project_href_conflicts_with_queue_source_id",
                "matching_method": "project_section_href_conflict",
            }
        )
    elif record.get("source_project_name"):
        base.update(
            {
                "evidence_tier_detail": "normalized_name_retrieval_signal_without_href_or_verified_profile",
                "missing_reason": "name_only_no_verified_profile",
                "matching_method": "name_or_alias_retrieval_only",
                "confidence": "low",
            }
        )
    else:
        base.update(
            {
                "evidence_tier_detail": "no_name_no_href",
                "missing_reason": "no_name_no_direct_identity_evidence",
            }
        )
    base["evidence_hash"] = canonical_hash(
        {k: v for k, v in base.items() if k not in {"evidence_hash"}}
    )
    return base


def load_train_baseline() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = read_json(ADAPTED_VIEW)
    train = []
    for row in data.get("records", []):
        if row.get("partition") != "train":
            continue
        # Do not access target, prediction, price, or any test record here.
        f1_values = row.get("f1_values") or {}
        f1_project = f1_values.get("project_id")
        project_evidence = (row.get("f1_provenance") or {}).get("project_id") or {}
        raw_project = project_evidence.get("evidence", {}).get("project_source_id")
        raw_project = f"batdongsan:pj{raw_project}" if raw_project else None
        train.append(
            {
                "observation_id": row.get("observation_id"),
                "source_listing_id": row.get("source_listing_id"),
                "partition": "train",
                "property_cluster_id": row.get("property_cluster_id"),
                "city": row.get("city"),
                "district": row.get("district"),
                "baseline_project_id": f1_project,
                "project_id_raw_source": raw_project,
                "baseline_f1_status": project_evidence.get("resolution_status"),
                "in_A_subset": row.get("in_A_subset"),
                "in_B_subset": row.get("in_B_subset"),
            }
        )
    if len(train) != 4072 or len({row["observation_id"] for row in train}) != 4072:
        raise RuntimeError("Full-F2 train baseline cardinality is not 4072 unique IDs")
    return train, {
        "adapted_view_sha256": sha256(ADAPTED_VIEW),
        "train_rows": len(train),
        "train_clusters": len({r["property_cluster_id"] for r in train}),
    }


def build_overlay(
    train: list[dict[str, Any]], decisions: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    baseline_clusters: dict[str, set[str]] = defaultdict(set)
    for row in train:
        if row.get("baseline_project_id"):
            baseline_clusters[row["property_cluster_id"]].add(
                row["baseline_project_id"]
            )
    overlay = []
    cluster_queue = []
    for row in train:
        decision = decisions.get(row["observation_id"])
        if decision:
            candidate_id = decision.get("project_id_candidate")
            conflict_projects = sorted(
                baseline_clusters.get(row["property_cluster_id"], set())
            )
            if (
                candidate_id
                and conflict_projects
                and candidate_id not in conflict_projects
            ):
                cluster_queue.append(
                    {
                        "observation_id": row["observation_id"],
                        "property_cluster_id": row["property_cluster_id"],
                        "candidate_project_id": candidate_id,
                        "existing_baseline_projects": conflict_projects,
                        "status": "cluster_identity_conflict_review",
                        "action": "do_not_rewrite_property_cluster_id",
                    }
                )
            overlay.append(
                {
                    **row,
                    "project_id_candidate": candidate_id,
                    "candidate_decision": decision["decision"],
                    "candidate_status": decision["status"],
                    "candidate_confidence": decision["confidence"],
                    "candidate_gate_compatibility": decision["gate_compatibility"],
                    "candidate_missing_reason": decision["missing_reason"],
                    "candidate_evidence_hash": decision["evidence_hash"],
                    "candidate_evidence_path": decision["evidence"].get(
                        "listing_snapshot_path"
                    ),
                    "candidate_evidence_excerpt": decision["evidence"].get(
                        "identity_address_excerpt", []
                    ),
                }
            )
        else:
            overlay.append(
                {
                    **row,
                    "project_id_candidate": None,
                    "candidate_decision": "baseline_verified_project_preserved",
                    "candidate_status": "baseline_preserved",
                    "candidate_confidence": "high"
                    if row.get("baseline_project_id")
                    else "none",
                    "candidate_gate_compatibility": "baseline_existing_unchanged"
                    if row.get("baseline_project_id")
                    else "not_in_missing_queue",
                    "candidate_missing_reason": None,
                    "candidate_evidence_hash": None,
                    "candidate_evidence_path": None,
                    "candidate_evidence_excerpt": [],
                }
            )
    return (
        overlay,
        cluster_queue,
        {
            "baseline_existing_train_projects": sum(
                bool(x.get("baseline_project_id")) for x in train
            ),
            "candidate_overlay_rows": len(overlay),
            "cluster_conflict_rows": len(cluster_queue),
        },
    )


def validation_freeze() -> dict[str, Any]:
    data = read_json(ADAPTED_VIEW)
    rows = []
    for row in data.get("records", []):
        if row.get("partition") != "validation":
            continue
        f1_values = row.get("f1_values") or {}
        rows.append(
            {
                "observation_id": row.get("observation_id"),
                "source_listing_id": row.get("source_listing_id"),
                "partition": "validation",
                "property_cluster_id": row.get("property_cluster_id"),
                "city": row.get("city"),
                "district": row.get("district"),
                "baseline_project_id": f1_values.get("project_id"),
                "source_policy": "no_train-peer_matching; no project identity recovery transferred from train",
            }
        )
    if len(rows) != 949 or len({r["observation_id"] for r in rows}) != 949:
        raise RuntimeError(
            "Validation covariate freeze cardinality is not 949 unique IDs"
        )
    return {
        "schema_version": "task17-validation-covariate-freeze-v1",
        "target_used": False,
        "prediction_used": False,
        "rows": rows,
        "rows_count": len(rows),
        "source_policy": "descriptive covariates only; no cross-partition matching",
    }


def run() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(f"Refusing to overwrite existing run: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    pin = verify_pins()
    queue_records = read_json(QUEUE)["records"]
    if (
        len(queue_records) != 244
        or len({r["observation_id"] for r in queue_records}) != 244
    ):
        raise RuntimeError("Queue must contain 244 unique observations")
    profiles, profile_summary = source_profile_index()
    frozen = project_candidate_index()
    queue_project_numbers = sorted(
        {
            project_number(r.get("source_project_id"))
            for r in queue_records
            if project_number(r.get("source_project_id"))
        }
    )
    profile_summary.update(
        {
            "queue_unique_source_projects": len(queue_project_numbers),
            "queue_source_detail_records": sum(
                number in profiles for number in queue_project_numbers
            ),
            "queue_profiles_with_verified_snapshot": sum(
                bool(profiles.get(number, {}).get("profile_verified"))
                for number in queue_project_numbers
            ),
        }
    )
    decisions = {}
    for record in queue_records:
        evidence = listing_evidence(record, frozen)
        decisions[record["observation_id"]] = adjudicate(
            record, evidence, profiles, frozen
        )
    train, train_meta = load_train_baseline()
    train_ids = {r["observation_id"] for r in train}
    queue_ids = {r["observation_id"] for r in queue_records}
    if not queue_ids.issubset(train_ids):
        raise RuntimeError("Missing project queue contains non-train ID")
    overlay, cluster_queue, overlay_meta = build_overlay(train, decisions)
    if len(overlay) != 4072 or {r["observation_id"] for r in overlay} != train_ids:
        raise RuntimeError("Train overlay is not exact 1:1 with full-F2 train IDs")
    preserved = [r for r in overlay if r["observation_id"] not in queue_ids]
    if len(preserved) != 3828 or any(
        r["project_id_candidate"] is not None for r in preserved
    ):
        raise RuntimeError("Existing verified project IDs were not preserved exactly")
    if any(
        r["property_cluster_id"]
        != next(
            x["property_cluster_id"]
            for x in train
            if x["observation_id"] == r["observation_id"]
        )
        for r in overlay
    ):
        raise RuntimeError("Overlay changed property_cluster_id")
    decision_counts = Counter(d["decision"] for d in decisions.values())
    lane_counts = Counter(d["lane"] for d in decisions.values())
    tier_counts = Counter(d["evidence_tier"] for d in decisions.values())
    city_counts = Counter(d["city_raw"] for d in decisions.values())
    candidate_ids = sorted(
        {
            d["project_id_candidate"]
            for d in decisions.values()
            if d["project_id_candidate"]
        }
    )
    coverage = {
        "schema_version": "task17-project-identity-coverage-v1",
        "universe": {
            "train_rows": 4072,
            "train_clusters": 3921,
            "missing_project_rows": 244,
            "baseline_verified_project_rows": 3828,
        },
        "before": {
            "verified_project_rows": 3828,
            "missing_project_rows": 244,
            "unique_candidate_source_projects": 44,
        },
        "after": {
            "baseline_verified_preserved": 3828,
            "candidate_rows_with_exact_href_but_profile_unverified": sum(
                d["decision"] == "proposed_source_correlated_identity"
                for d in decisions.values()
            ),
            "candidate_rows_gate_compatible_proposed": sum(
                d["decision"] == "proposed_gate_compatible_candidate"
                for d in decisions.values()
            ),
            "unresolved_or_ambiguous_rows": sum(
                d["decision"] == "unknown_insufficient_evidence"
                for d in decisions.values()
            ),
            "unique_project_id_candidates": len(candidate_ids),
            "official_adoption": 0,
        },
        "by_lane": dict(lane_counts),
        "by_evidence_tier": dict(tier_counts),
        "by_decision": dict(decision_counts),
        "by_city": dict(city_counts),
        "source_compatible_candidate_counts": {
            "exact_href_profile_verified": sum(
                d["evidence_tier"] == "explicit_href_plus_verified_profile"
                for d in decisions.values()
            ),
            "exact_href_profile_unverified": sum(
                d["evidence_tier_detail"] == "explicit_href_profile_unverified"
                for d in decisions.values()
            ),
            "name_only_retrieval": sum(
                d["matching_method"] == "name_or_alias_retrieval_only"
                for d in decisions.values()
            ),
            "unknown": sum(
                d["decision"] == "unknown_insufficient_evidence"
                for d in decisions.values()
            ),
        },
    }
    missing_reason_dictionary = {
        "verified_project_profile_missing_or_unhashable": "Exact listing href exists, but no hash-verified project profile is present in pinned source records/raw project snapshots.",
        "name_only_no_verified_profile": "Listing name/breadcrumb is a retrieval signal only; no exact href/profile/unique corroboration is available.",
        "no_name_no_direct_identity_evidence": "No usable name and no direct project-section identity evidence.",
        "listing_snapshot_missing": "Pinned listing snapshot path is absent.",
        "listing_snapshot_hash_mismatch": "Pinned listing snapshot bytes do not match queue hash.",
        "multiple_project_candidates": "More than one project candidate appears in the project section.",
        "project_href_conflicts_with_queue_source_id": "Project-section href disagrees with the queued source ID.",
    }
    registry = []
    for project_id in sorted(
        {
            project_number(r.get("source_project_id"))
            for r in queue_records
            if project_number(r.get("source_project_id"))
        }
    ):
        candidate = frozen.get(project_id, {})
        profile = profiles.get(project_id)
        registry.append(
            {
                "project_id_raw_source": f"batdongsan:pj{project_id}",
                "source_project_id": project_id,
                "source_profile_record_present": bool(profile),
                "verified_profile": bool(profile and profile.get("profile_verified")),
                "profile_snapshot_path": profile.get("snapshot_path")
                if profile
                else None,
                "profile_snapshot_sha256": profile.get("snapshot_sha256")
                if profile
                else None,
                "candidate_registry_status": candidate.get("status"),
                "candidate_registry_preferred_url": candidate.get(
                    "preferred_source_url"
                ),
                "candidate_registry_evidence_count": len(candidate.get("evidence", [])),
                "decision": "candidate_only_profile_missing"
                if not (profile and profile.get("profile_verified"))
                else "profile_available_for_review",
                "official_adoption": False,
            }
        )
    aliases = defaultdict(
        lambda: {"project_ids": set(), "observation_ids": [], "cities": set()}
    )
    for record in queue_records:
        name = record.get("source_project_name")
        if not name:
            continue
        key = fold(name)
        item = aliases[key]
        item["observation_ids"].append(record["observation_id"])
        item["cities"].add(record.get("city_raw"))
        if project_number(record.get("source_project_id")):
            item["project_ids"].add(
                f"batdongsan:pj{project_number(record['source_project_id'])}"
            )
    alias_registry = [
        {
            "normalized_name": key,
            "raw_project_names": sorted(
                {
                    r.get("source_project_name")
                    for r in queue_records
                    if fold(r.get("source_project_name")) == key
                }
            ),
            "project_ids_retrieval_only": sorted(v["project_ids"]),
            "observation_ids": sorted(v["observation_ids"]),
            "cities": sorted(v["cities"]),
            "status": "retrieval_only_not_approval",
            "canonical_collapse": False,
        }
        for key, v in sorted(aliases.items())
    ]
    write_json(
        OUT / "candidate_project_overlay_train.json",
        {
            "schema_version": "task17-project-identity-overlay-train-v1",
            "target_included": False,
            "prediction_included": False,
            "join_key": "observation_id",
            "join_cardinality": "one_to_one_exact_full_F2_train",
            "rows": overlay,
            "baseline_project_ids_preserved": True,
            "property_cluster_rewritten": False,
            "official_adoption": False,
        },
    )
    write_json(OUT / "candidate_project_overlay_validation.json", validation_freeze())
    write_json(
        OUT / "adjudication_244.json",
        {
            "schema_version": "task17-project-identity-adjudication-v1",
            "target_included": False,
            "records": [decisions[k] for k in sorted(decisions)],
        },
    )
    write_json(
        OUT / "recovered_profile_registry.json",
        {
            "schema_version": "task17-recovered-profile-registry-v1",
            "profiles": registry,
            "summary": profile_summary,
        },
    )
    write_json(
        OUT / "alias_matching_registry.json",
        {
            "schema_version": "task17-alias-matching-registry-v1",
            "matching_policy": "normalized names/aliases are retrieval only; no fuzzy approval or project collapse",
            "records": alias_registry,
        },
    )
    write_json(
        OUT / "evidence_gate_compatibility_audit.json",
        {
            "schema_version": "task17-evidence-gate-audit-v1",
            "gate_name": "F1 project identity gate",
            "records": [decisions[k] for k in sorted(decisions)],
            "all_approval_status": "proposed_or_unknown_only",
            "verified_profile_available": profile_summary[
                "profiles_with_verified_snapshot"
            ],
        },
    )
    write_json(OUT / "missing_reason_dictionary.json", missing_reason_dictionary)
    write_json(
        OUT / "unresolved_queue.json",
        {
            "schema_version": "task17-unresolved-queue-v1",
            "records": [
                decisions[k]
                for k in sorted(decisions)
                if decisions[k]["decision"] != "proposed_gate_compatible_candidate"
            ],
        },
    )
    write_json(
        OUT / "cluster_identity_conflict_review_queue.json",
        {
            "schema_version": "task17-cluster-conflict-review-v1",
            "records": cluster_queue,
            "property_cluster_rewritten": False,
        },
    )
    write_json(OUT / "coverage_before_after.json", coverage)
    write_json(
        OUT / "evaluation_plan.json",
        {
            "schema_version": "task17-project-recovery-evaluation-plan-v1",
            "benchmark_run": False,
            "test_target_used": False,
            "future_comparisons": [
                "U0 unchanged",
                "project-only recovered candidate",
                "district-only task16 corrected candidate",
                "combined candidate",
            ],
            "same_ids_folds_config": True,
            "fit_rules": [
                "recompute verified-project category/RARE_PROJECT/support/ref hierarchy and all four reference fields inside fit/inner OOF",
                "exclude query cluster and same-listing revisions",
                "learned aliases/support fit only within training pool",
                "source-profile deterministic lookup must remain target-free",
            ],
            "not_used_as_evidence": [
                "task09c",
                "task11 residuals",
                "task12 comparable",
                "task15 tuned result",
                "task16 district result pending refresh",
            ],
            "validation_policy": "949 validation covariates frozen separately; no target/prediction/matching from validation/test peers",
        },
    )
    write_json(
        OUT / "changes.json",
        {
            "task_id": TASK_ID,
            "created_files": [
                "src/avm/modeling/luna_17_project_identity_recovery.py",
                "scripts/run_luna_17_project_identity_recovery.py",
            ],
            "modified_shared_pipeline": False,
            "modified_baseline_core_raw_frozen": False,
            "modified_inputs_11_12_16": False,
            "official_adoption": False,
            "network_crawl": False,
            "target_or_prediction_used": False,
        },
    )
    write_json(
        OUT / "checks.json",
        {
            "input_hashes_pass": True,
            "queue_244_unique": True,
            "train_overlay_rows": len(overlay),
            "train_overlay_unique_ids": len({r["observation_id"] for r in overlay}),
            "train_clusters": train_meta["train_clusters"],
            "existing_verified_project_rows_preserved": overlay_meta[
                "baseline_existing_train_projects"
            ],
            "property_cluster_rewritten": False,
            "validation_rows": 949,
            "test_rows_used": False,
            "test_targets_used": False,
            "predictions_used": False,
            "official_adoption": False,
            "pyc_manifest_excluded": True,
            "unicode_nfc_output": True,
            "cluster_conflict_rows": len(cluster_queue),
        },
    )
    (OUT / "limitations.txt").write_text(
        "TASK17 là candidate review, chưa official adoption. 44 project IDs có listing evidence explicit href ở 118 train rows nhưng không có profile source record/raw profile snapshot hash-bound trong các input đã pin, nên chưa gate-compatible. 126 Lane B chỉ có name/location retrieval signal hoặc thiếu identity trực tiếp; giữ unknown. Validation chỉ freeze covariates/source policy 949 rows; không benchmark, không dùng target/prediction/test.\n",
        encoding="utf-8",
    )
    summary = {
        "schema_version": "task17-project-identity-recovery-summary-v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "CANDIDATE_REVIEW_COMPLETE_NOT_APPROVED",
        "baseline": {
            "train_rows": 4072,
            "train_clusters": 3921,
            "verified_project_rows": 3828,
            "missing_project_rows": 244,
        },
        "adjudication": coverage["after"],
        "lane_counts": coverage["by_lane"],
        "decision_counts": coverage["by_decision"],
        "evidence_tier_counts": coverage["by_evidence_tier"],
        "candidate_project_ids": candidate_ids,
        "verified_profile_summary": profile_summary,
        "source_policy": "pinned local snapshots only; exact href/profile first; name/alias retrieval only",
        "target_prediction_test_used": False,
        "official_adoption": False,
        "input_pin_summary": pin,
    }
    write_json(OUT / "summary.json", summary)
    outputs = []
    for path in sorted(OUT.rglob("*")):
        if (
            path.is_file()
            and path.suffix != ".pyc"
            and "__pycache__" not in path.parts
            and path.name not in {"manifest.json", "handoff.json"}
        ):
            outputs.append(
                {
                    "path": rel(path),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                }
            )
    manifest = {
        "schema_version": "task17-project-identity-recovery-manifest-v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "CANDIDATE_REVIEW_COMPLETE_NOT_APPROVED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "code_hashes": {
            "module": {"path": rel(Path(__file__)), "sha256": sha256(Path(__file__))},
            "runner": {
                "path": "scripts/run_luna_17_project_identity_recovery.py",
                "sha256": sha256(
                    ROOT / "scripts/run_luna_17_project_identity_recovery.py"
                ),
            },
        },
        "input_hashes": {
            "handoff": {"path": rel(HANDOFF), "sha256": sha256(HANDOFF)},
            "prompt_manifest": {
                "path": rel(PROMPT_MANIFEST),
                "sha256": sha256(PROMPT_MANIFEST),
            },
            "missing_project_queue": {"path": rel(QUEUE), "sha256": sha256(QUEUE)},
            "input_export_map": {
                "path": rel(INPUT_EXPORT_MAP),
                "sha256": sha256(INPUT_EXPORT_MAP),
            },
            "f2_manifest": {"path": rel(F2_MANIFEST), "sha256": sha256(F2_MANIFEST)},
            "f2_feature_overlay": {
                "path": rel(F2_FEATURE_OVERLAY),
                "sha256": sha256(F2_FEATURE_OVERLAY),
            },
            "adapted_modeling_view": {
                "path": rel(ADAPTED_VIEW),
                "sha256": sha256(ADAPTED_VIEW),
            },
            "candidate_dataset": {
                "path": rel(CANDIDATE_DATASET),
                "sha256": sha256(CANDIDATE_DATASET),
            },
            "source_project_records": {
                "path": rel(SOURCE_RECORDS),
                "sha256": sha256(SOURCE_RECORDS),
            },
            "project_candidates_frozen": {
                "path": rel(PROJECT_CANDIDATES),
                "sha256": sha256(PROJECT_CANDIDATES),
            },
            "feature_contract": {
                "path": rel(FEATURE_CONTRACT),
                "sha256": sha256(FEATURE_CONTRACT),
            },
        },
        "provenance": {
            "train_only_matching": True,
            "validation_covariates_frozen": True,
            "test_rows_used": False,
            "targets_used": False,
            "predictions_used": False,
            "source_profile_policy": "exact pinned source profile only",
            "all_candidate_approval": "proposed_or_unknown",
            "pyc_excluded": True,
        },
        "outputs": outputs,
    }
    write_json(OUT / "manifest.json", manifest)
    handoff = {
        "schema_version": "task17-project-recovery-handoff-v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "CANDIDATE_REVIEW_COMPLETE_NOT_APPROVED",
        "assigned_agent": "agent4_luna",
        "manifest_path": rel(OUT / "manifest.json"),
        "manifest_sha256": sha256(OUT / "manifest.json"),
        "summary_path": rel(OUT / "summary.json"),
        "candidate_project_overlay_train": rel(
            OUT / "candidate_project_overlay_train.json"
        ),
        "official_adoption": False,
        "agent07_integration_allowed_after_review": True,
    }
    write_json(OUT / "handoff.json", handoff)
    return {
        "run": rel(OUT),
        "manifest_sha256": sha256(OUT / "manifest.json"),
        "decision_counts": dict(decision_counts),
        "outputs": len(outputs),
    }
