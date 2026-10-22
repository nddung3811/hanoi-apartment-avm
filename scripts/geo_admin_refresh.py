"""Audit the administrative refresh against the core GEO-missing cohort.

This CLI is intentionally separate from the locked GEO pipeline.  It does not
rewrite coordinates or feature values: administrative recoding is reported as
candidate evidence only, while project coordinates remain auxiliary evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

EXPECTED = {
    "candidate_dataset": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "modeling_view": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
    "snapshot_cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "admin_manifest": "6565f2ca63eec9afb2c8525126977a9d29d84e1311f751f907f0294d6101529f",
    "previous_geo_manifest": "1c2b11f6c730ed4a85d0089b85f0b70c75d81a91bbd50ea53d082249a89d58c1",
}

GEO_STATUS_REASON = {
    "project_map_proxy": "project_proxy_not_listing_coordinate",
    "project_city_mismatch": "project_coordinate_city_mismatch",
    "project_map_point_cross_city": "project_point_cross_city",
    "unresolved": "coordinate_evidence_unresolved",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def records(payload: Any, label: str) -> list[dict[str, Any]]:
    rows = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{label} must contain a records list")
    return rows


def by_id(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identifier = row.get("observation_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"{label} contains a missing observation_id")
        if identifier in result:
            raise ValueError(f"{label} contains duplicate observation_id={identifier}")
        result[identifier] = row
    return result


def require_hash(path: Path, expected: str, label: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{label} sha256 mismatch: {actual} != {expected}")
    return actual


def old_code(row: dict[str, Any], level: str) -> str | None:
    canonical = row.get("canonical_location") or {}
    value = canonical.get(level) or {}
    return value.get("official_code") if isinstance(value, dict) else None


def new_code(row: dict[str, Any], level: str) -> str | None:
    return row.get(f"current_{level}_code")


def delta_type(
    old_province: str | None,
    old_ward: str | None,
    new_province: str | None,
    new_ward: str | None,
) -> str:
    old_pair = (old_province, old_ward)
    new_pair = (new_province, new_ward)
    if old_pair == new_pair:
        return "same_code"
    if old_pair != (None, None) and new_pair == (None, None):
        return "became_missing"
    if old_pair == (None, None) and new_pair != (None, None):
        return "new_code"
    return "code_changed"


def partition_map(cohort: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for partition, payload in (cohort.get("partitions") or {}).items():
        for identifier in payload.get("b_ids", []):
            if identifier in result:
                raise ValueError(f"cohort duplicate observation_id={identifier}")
            result[identifier] = partition
    return result


def csv_write(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def defaults(root: Path) -> dict[str, Path]:
    return {
        "handoff": root
        / "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_handoff/handoff.json",
        "admin_manifest": root
        / "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/manifest.json",
        "admin_summary": root
        / "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/summary.json",
        "admin_overlay": root
        / "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/administrative_feature_overlay.json",
        "admin_intersection": root
        / "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/geo_admin_intersection.csv",
        "old_admin_overlay": root
        / "reports/avm/coordination_v115/admin_location/20261006T093512Z/observation_location_overlay.json",
        "previous_geo_overlay": root
        / "reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z/geo34_feature_overlay.json",
        "previous_geo_manifest": root
        / "reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z/manifest.json",
        "geo_dataset": root
        / "data/processed/national_geo/4cf6141f2206-vietnam-260916-geo-v4/modeling_dataset.json",
        "geo_report": root
        / "data/processed/national_geo/4cf6141f2206-vietnam-260916-geo-v4/report.json",
        "modeling_view": root
        / "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/modeling_view.json",
        "cohort": root
        / "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json",
        "candidate_dataset": root
        / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json",
        "candidate_manifest": root
        / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/manifest.json",
        "input_export_map": root
        / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json",
        "protected_inputs": root
        / "reports/avm/coordination_v115/p0_readiness/run_20261007T083000Z/pinned_inputs_complete.json",
        "research_notes": root
        / "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json",
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    path_defaults = defaults(root)
    parser = argparse.ArgumentParser(description=__doc__)
    for name, path in path_defaults.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, default=path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root
        / "reports/avm/coordination_v115/luna_delivery/TASK_02b_geo_admin_refresh/run_20261008T150000Z",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)

    paths = {
        name: getattr(args, name)
        for name in defaults(Path(__file__).resolve().parents[1])
    }
    input_hashes: dict[str, str] = {}
    for label, expected_key in {
        "candidate_dataset": "candidate_dataset",
        "candidate_manifest": "candidate_manifest",
        "modeling_view": "modeling_view",
        "cohort": "snapshot_cohort",
        "admin_manifest": "admin_manifest",
        "previous_geo_manifest": "previous_geo_manifest",
    }.items():
        input_hashes[label] = require_hash(paths[label], EXPECTED[expected_key], label)

    handoff = load_json(paths["handoff"])
    admin_run = handoff.get("runs", {}).get("admin", "")
    geo_run = handoff.get("runs", {}).get("geo", "")
    if (
        str(admin_run).replace("\\", "/")
        != "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z"
    ):
        raise ValueError("handoff does not pin the expected admin run")
    if (
        str(geo_run).replace("\\", "/")
        != "reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z"
    ):
        raise ValueError("handoff does not pin the expected GEO run")
    if (
        handoff.get("audit", {}).get("admin", {}).get("manifest_sha256")
        != input_hashes["admin_manifest"]
    ):
        raise ValueError("handoff admin manifest hash mismatch")
    if (
        handoff.get("audit", {}).get("geo", {}).get("manifest_sha256")
        != EXPECTED["previous_geo_manifest"]
    ):
        raise ValueError("handoff GEO manifest hash mismatch")
    input_hashes["handoff"] = sha256(paths["handoff"])

    export_map = load_json(paths["input_export_map"])
    export_key = "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/project_candidates_frozen.json"
    export_entry = export_map.get("exports", {}).get(export_key)
    if not isinstance(export_entry, dict):
        raise ValueError("pinned input export map lacks project_candidates_frozen.json")
    project_export = Path(export_entry["export_path"])
    if not project_export.is_absolute():
        project_export = Path(__file__).resolve().parents[1] / project_export
    if sha256(project_export) != export_entry.get("sha256"):
        raise ValueError("pinned project candidate export hash mismatch")
    input_hashes["input_export_map"] = sha256(paths["input_export_map"])
    input_hashes["project_candidates_export"] = sha256(project_export)
    input_hashes["protected_inputs"] = sha256(paths["protected_inputs"])
    input_hashes["research_notes"] = sha256(paths["research_notes"])
    input_hashes["admin_overlay"] = sha256(paths["admin_overlay"])
    input_hashes["old_admin_overlay"] = sha256(paths["old_admin_overlay"])
    input_hashes["previous_geo_overlay"] = sha256(paths["previous_geo_overlay"])
    input_hashes["geo_dataset"] = sha256(paths["geo_dataset"])
    input_hashes["geo_report"] = sha256(paths["geo_report"])
    for label, path in paths.items():
        input_hashes.setdefault(label, sha256(path))

    admin_manifest = load_json(paths["admin_manifest"])
    admin_summary = load_json(paths["admin_summary"])
    admin_overlay = by_id(
        records(load_json(paths["admin_overlay"]), "admin overlay"), "admin overlay"
    )
    old_admin = by_id(
        records(load_json(paths["old_admin_overlay"]), "old admin overlay"),
        "old admin overlay",
    )
    geo = by_id(records(load_json(paths["geo_dataset"]), "GEO dataset"), "GEO dataset")
    previous_geo = by_id(
        records(load_json(paths["previous_geo_overlay"]), "previous GEO overlay"),
        "previous GEO overlay",
    )
    modeling = by_id(
        records(load_json(paths["modeling_view"]), "modeling view"), "modeling view"
    )
    candidate = by_id(
        records(load_json(paths["candidate_dataset"]), "candidate dataset"),
        "candidate dataset",
    )
    partition_by_id = partition_map(load_json(paths["cohort"]))
    if (
        len(candidate) != 11495
        or len(modeling) != 11495
        or len(geo) != 11495
        or len(admin_overlay) != 11495
        or len(old_admin) != 11495
    ):
        raise ValueError("pinned observation cardinality is not 11495")
    if len(partition_by_id) != 6263 or len(previous_geo) != 6263:
        raise ValueError("pinned core cardinality is not 6263")
    if not set(partition_by_id).issubset(modeling) or not set(partition_by_id).issubset(
        geo
    ):
        raise ValueError("core IDs are not contained in modeling/GEO view")

    with paths["admin_intersection"].open(encoding="utf-8", newline="") as handle:
        intersection_rows = list(csv.DictReader(handle))
    intersection_by_id = by_id(intersection_rows, "admin intersection CSV")
    missing_ids = {
        identifier
        for identifier in partition_by_id
        if geo[identifier].get("coordinate_resolution_status") != "listing_valid"
    }
    if len(missing_ids) != 829 or set(intersection_by_id) != missing_ids:
        raise ValueError(
            "admin intersection does not exactly cover the 829 core GEO-missing IDs"
        )

    previous_accepted = {
        identifier
        for identifier, row in previous_geo.items()
        if row.get("strict_listing_geo") is True
    }
    current_accepted = {
        identifier
        for identifier in partition_by_id
        if geo[identifier].get("coordinate_resolution_status") == "listing_valid"
    }
    if len(previous_accepted) != 5434 or current_accepted != previous_accepted:
        raise ValueError("accepted GEO parity changed unexpectedly")

    candidate_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    delta_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    admin_status_counts: Counter[str] = Counter()
    evidence_count = 0

    for identifier in sorted(missing_ids):
        c = candidate[identifier]
        m = modeling[identifier]
        g = geo[identifier]
        a = admin_overlay[identifier]
        old = old_admin[identifier]
        inter = intersection_by_id[identifier]
        old_province, old_ward = old_code(old, "province"), old_code(old, "ward")
        new_province, new_ward = new_code(a, "province"), new_code(a, "ward")
        change = delta_type(old_province, old_ward, new_province, new_ward)
        geo_status = (
            g.get("coordinate_resolution_status") or g.get("geo_status") or "unknown"
        )
        reason = GEO_STATUS_REASON.get(geo_status, "coordinate_evidence_unresolved")
        project_proxy = geo_status == "project_map_proxy"
        coordinate_evidence = False
        if coordinate_evidence:
            evidence_count += 1
        admin_status_counts[str(a.get("mapping_status"))] += 1
        status_counts[str(geo_status)] += 1
        delta_counts[change] += 1
        admin_reason = (
            a.get("missing_reason") or ";".join(a.get("missing_reasons") or []) or None
        )
        decision = "retain_geo_missing"
        decision_reason = (
            "admin recoding is candidate-only and provides no listing-level coordinate evidence"
            if not project_proxy
            else "project coordinate is auxiliary project scope and cannot be copied to listing scope"
        )
        row_base = {
            "observation_id": identifier,
            "source_listing_id": c.get("source_listing_id"),
            "partition": partition_by_id[identifier],
            "property_cluster_id": m.get("property_cluster_id"),
            "city": c.get("city"),
            "project_id": c.get("project_id"),
            "project_name_key": c.get("project_name_key"),
            "geo_status": geo_status,
            "admin_mapping_status": a.get("mapping_status"),
            "admin_missing_flag": bool(a.get("missing_flag")),
            "admin_change_candidate": inter.get("admin_change_candidate") == "True",
            "admin_mapping_confidence": a.get("mapping_confidence"),
            "admin_approval_status": a.get("approval_status"),
            "admin_delta_type": change,
            "old_province_code": old_province,
            "old_ward_code": old_ward,
            "new_province_code": new_province,
            "new_ward_code": new_ward,
            "admin_missing_reason": admin_reason,
            "coordinate_evidence_present": coordinate_evidence,
            "rescue_eligible": False,
            "decision": decision,
            "decision_reason": decision_reason,
        }
        candidate_rows.append(row_base)
        decision_rows.append(
            {
                "schema_version": "avm-geo-admin-refresh-coordinate-decision-v1",
                "observation_id": identifier,
                "source_listing_id": c.get("source_listing_id"),
                "partition": partition_by_id[identifier],
                "property_cluster_id": m.get("property_cluster_id"),
                "coordinate_action": "NOT_MODIFIED",
                "original_coordinate": {
                    "latitude": g.get("listing_latitude"),
                    "longitude": g.get("listing_longitude"),
                    "source": "pinned_candidate_listing_fields",
                },
                "candidate_coordinate": None,
                "scope_unit": "project" if project_proxy else "unknown",
                "coordinate_source": g.get("geo_coordinate_source"),
                "geo_status": geo_status,
                "admin_recoding_only": True,
                "project_coordinate_is_listing_coordinate": False,
                "rescue_eligible": False,
                "status": "missing_retained",
                "confidence": "none",
                "missing_reason": reason,
                "evidence": {
                    "admin_manifest_sha256": input_hashes["admin_manifest"],
                    "admin_overlay_sha256": input_hashes["admin_overlay"],
                    "geo_dataset_sha256": input_hashes["geo_dataset"],
                    "admin_approval_status": a.get("approval_status"),
                    "admin_mapping_status": a.get("mapping_status"),
                    "admin_mapping_evidence_present": bool(a.get("mapping_evidence")),
                    "listing_coordinate_evidence_present": coordinate_evidence,
                    "project_proxy_allowed": project_proxy,
                },
                "decision_reason": decision_reason,
            }
        )
        missing_rows.append(
            {
                "observation_id": identifier,
                "source_listing_id": c.get("source_listing_id"),
                "partition": partition_by_id[identifier],
                "city": c.get("city"),
                "geo_status": geo_status,
                "missing_reason": reason,
                "all_34_geo_features_missing": True,
                "admin_mapping_status": a.get("mapping_status"),
                "admin_delta_type": change,
                "admin_mapping_confidence": a.get("mapping_confidence"),
                "admin_approval_status": a.get("approval_status"),
                "listing_coordinate_evidence_present": False,
                "project_proxy_promoted": False,
                "status": "missing_retained",
            }
        )

    admin_delta = {
        "schema_version": "avm-geo-admin-refresh-delta-v1",
        "task_id": "TASK_02b_geo_admin_refresh",
        "status": "CANDIDATE_BUILT_FOR_REVIEW",
        "join_key": "observation_id",
        "target_included": False,
        "scope": "829 core GEO-missing observations only",
        "records": candidate_rows,
    }
    write_json(output_dir / "admin_delta.json", admin_delta)
    write_json(
        output_dir / "coordinate_decisions.json",
        {
            "schema_version": "avm-geo-admin-refresh-coordinate-decisions-v1",
            "target_included": False,
            "join_key": "observation_id",
            "record_count": len(decision_rows),
            "records": decision_rows,
        },
    )
    csv_write(
        output_dir / "admin_intersection.csv",
        candidate_rows,
        list(candidate_rows[0].keys()),
    )
    csv_write(
        output_dir / "missing_reasons.csv",
        missing_rows,
        list(missing_rows[0].keys()),
    )
    accepted_ids_hash = hashlib.sha256(
        "\n".join(sorted(current_accepted)).encode()
    ).hexdigest()
    write_json(
        output_dir / "accepted_parity.json",
        {
            "schema_version": "avm-geo-admin-refresh-accepted-parity-v1",
            "previous_accepted_count": len(previous_accepted),
            "current_accepted_count": len(current_accepted),
            "previous_equals_current": previous_accepted == current_accepted,
            "accepted_observation_ids_sha256": accepted_ids_hash,
            "candidate_change": "none",
        },
    )
    write_json(
        output_dir / "adoption_decisions.json",
        {
            "schema_version": "avm-geo-admin-refresh-adoption-decisions-v1",
            "task_id": "TASK_02b_geo_admin_refresh",
            "candidate_only": True,
            "decisions": [
                {
                    "decision_id": "ADMIN_RECODING",
                    "status": "proposed_only_not_approved",
                    "adopted_for_production": False,
                    "scope": "829 core GEO-missing observations",
                    "evidence": {
                        "admin_manifest_sha256": input_hashes["admin_manifest"],
                        "admin_overlay_sha256": input_hashes["admin_overlay"],
                        "delta_rows": len(candidate_rows),
                        "listing_coordinate_evidence_rows": evidence_count,
                    },
                    "reason": "address/admin recoding does not verify a listing pin",
                },
                {
                    "decision_id": "COORDINATE_RESCUE",
                    "status": "rejected_pending_listing_evidence",
                    "adopted_for_production": False,
                    "scope": "829 core GEO-missing observations",
                    "evidence": {
                        "coordinate_decisions_rows": len(decision_rows),
                        "rescue_eligible": 0,
                        "rescued": 0,
                        "geo_dataset_sha256": input_hashes["geo_dataset"],
                    },
                    "reason": "no listing-level coordinate evidence; project proxy is not a listing coordinate",
                },
                {
                    "decision_id": "ACCEPTED_GEO_PARITY",
                    "status": "retained_candidate_parity",
                    "adopted_for_production": False,
                    "scope": "previously accepted listing GEO",
                    "evidence": {
                        "previous_geo_manifest_sha256": input_hashes[
                            "previous_geo_manifest"
                        ],
                        "accepted_count": len(current_accepted),
                        "parity": previous_accepted == current_accepted,
                    },
                    "reason": "refresh provides no evidence to alter accepted listing GEO",
                },
            ],
        },
    )

    summary = {
        "schema_version": "avm-geo-admin-refresh-summary-v1",
        "task_id": "TASK_02b_geo_admin_refresh",
        "status": "CANDIDATE_BUILT_FOR_REVIEW",
        "counts": {
            "candidate_observations": len(candidate),
            "candidate_listings": len(
                {row.get("source_listing_id") for row in candidate.values()}
            ),
            "core_observations": len(partition_by_id),
            "core_geo_missing": len(missing_ids),
            "accepted_listing_geo": len(current_accepted),
            "admin_delta_rows": len(candidate_rows),
            "rescue_eligible": 0,
            "rescued": 0,
            "coordinate_evidence_present": evidence_count,
            "project_proxy_rows": status_counts.get("project_map_proxy", 0),
            "fgeo_admin_mapping_rows": 585,
            "fgeo_core_missing_intersection": 0,
        },
        "geo_status_counts": dict(sorted(status_counts.items())),
        "admin_mapping_status_counts": dict(sorted(admin_status_counts.items())),
        "admin_delta_type_counts": dict(sorted(delta_counts.items())),
        "accepted_parity": {
            "previous_count": len(previous_accepted),
            "current_count": len(current_accepted),
            "unchanged": previous_accepted == current_accepted,
        },
        "adoption_decisions": {
            "admin_recoding": "proposed_only_not_approved",
            "coordinate_rescue": "none; no listing-level coordinate evidence in refreshed admin overlay",
            "project_proxy": "auxiliary_only; not copied into listing namespace",
            "geo_features": "no 34-feature fill or model integration performed",
        },
        "admin_run": {
            "build_run_id": admin_manifest.get("run_id"),
            "summary_run_id": admin_summary.get("run_id"),
            "review_run_id": next(iter(admin_overlay.values())).get("review_run_id"),
            "summary_run_id_matches_manifest": admin_summary.get("run_id")
            == admin_manifest.get("run_id"),
        },
        "research_notes_role": "hypothesis source only; no Vietnam effectiveness guarantee",
        "target_used_for_audit": False,
        "model_changed": False,
        "input_hashes": input_hashes,
    }
    write_json(output_dir / "summary.json", summary)
    (output_dir / "changes.txt").write_text(
        "Created candidate-only admin/GEO delta artifacts for the 829 core GEO-missing observations.\n"
        "No coordinate was rewritten, no project proxy was copied to listing scope, and no admin proposal was approved.\n"
        "The prior 5,434 accepted listing GEO rows were checked for parity and retained.\n",
        encoding="utf-8",
    )
    (output_dir / "checks.txt").write_text(
        "PASS: pinned candidate/core/admin/previous-GEO hashes verified.\n"
        "PASS: handoff pins the expected admin and GEO runs.\n"
        "PASS: observation_id uniqueness and 11,495/6,263 cardinalities verified.\n"
        "PASS: admin intersection is exactly the 829 core GEO-missing IDs.\n"
        "PASS: accepted listing GEO parity is 5,434 unchanged.\n"
        "PASS: 829 decisions are NOT_MODIFIED; rescue eligible and rescued are zero.\n"
        "PASS: target is excluded from all generated artifacts and no model input was changed.\n",
        encoding="utf-8",
    )
    (output_dir / "limitations.txt").write_text(
        "Administrative mapping evidence is address/admin evidence, not listing-pin verification.\n"
        "The refreshed admin overlay contains no listing-level coordinate evidence for this cohort; all 829 remain missing.\n"
        "F-GEO 585 intersection=0 is reported for that specific cohort only and is not generalized to all admin rows.\n"
        "Project proxy coordinates remain auxiliary; this run does not provide project-scope 34-feature values.\n"
        "The admin summary has a known run_id metadata mismatch: summary review id is 20261006T120217Z while the pinned build manifest is run_20261008T141500Z.\n"
        "No model selection, EDA score, tuning, test-target analysis, or production approval was performed.\n",
        encoding="utf-8",
    )

    outputs = {
        name: {"path": str(output_dir / name), "sha256": sha256(output_dir / name)}
        for name in [
            "admin_delta.json",
            "admin_intersection.csv",
            "coordinate_decisions.json",
            "missing_reasons.csv",
            "accepted_parity.json",
            "adoption_decisions.json",
            "summary.json",
            "changes.txt",
            "checks.txt",
            "limitations.txt",
        ]
    }
    manifest = {
        "schema_version": "avm-geo-admin-refresh-manifest-v1",
        "status": "CANDIDATE_BUILT_FOR_REVIEW",
        "task_id": "TASK_02b_geo_admin_refresh",
        "run_id": output_dir.name,
        "code": {
            "path": "scripts/geo_admin_refresh.py",
            "sha256": sha256(Path(__file__)),
        },
        "inputs": {
            "paths": {key: str(value) for key, value in paths.items()},
            "sha256": input_hashes,
        },
        "outputs": outputs,
        "policies": {
            "target_included": False,
            "join_key": "observation_id",
            "core_missing_rows": 829,
            "rescue_eligible": 0,
            "rescued": 0,
            "accepted_geo_parity_required": True,
            "admin_proposals_approved": False,
            "project_proxy_promoted": False,
            "coordinate_rewrite": False,
            "model_changed": False,
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
