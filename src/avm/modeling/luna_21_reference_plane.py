"""Export hash-pinned query reference planes for TASK21 branches."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling import luna_21_recovered_f2 as task21  # noqa: E402
from avm.modeling import luna_15_limited_tuning as task15  # noqa: E402
from avm.modeling import reference_features  # noqa: E402

TASK_ID = "TASK21_reference_plane_export"
SEED = 42
REFERENCE_FOLDS = 5
FOLD_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z/fold_manifest.json"
U0_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
V20_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/20_recovered_dataset_version/run_task20_task19_merge_v3"
DISTRICT_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/21_district_feature_version/run_20261009T223331Z_luna"
PROJECT_ONLY_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK21_recovered_F2_evaluation/run_20261010T_project_only_v20_r3"
PROJECT_DISTRICT_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK21_recovered_F2_evaluation/run_20261010T_project_plus_district_v20_r3"

PINS = {
    "u0_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "v20_observations": "a47216d074f29879003a1042072f239df6f366e2d643cd980d85e2181f7ae5a1",
    "v20_manifest": "dd0da5e70c57f202ccc43596240b56f6fd0d23f5ff52a3ca14a79e9fbace9c87",
    "v20_handoff": "18d2670f3ba27477d2b90a564955e78d38026afbb618f0a63170084a3cd8630d",
    "district_observations": "d0afe3e1f451dca73e0eb6375256376da3165286f0d68563ca57582ab5b99ef6",
    "district_manifest": "08411b5a71ec94b671f531e525843e980cf1bd422ad4a417a223430f5bbe32be",
    "district_handoff": "09877d48b80a2e89c1828e9904d079c03da826b73c63d4ae49a45e2999c2f4d2",
    "project_only_manifest": "2cfa699147ae9b9f5688cab4894622c45718c44bf254c793f3845c8cfc78d020",
    "project_dist_manifest": "8cd499fca310f3dbd93b4bc06c7971d200851964adda46826d747fa37f3f929c",
    "task15_module": "4f627a80ba127b2937fb31fdc5de2d6e1841e5b554a066f8806fb33d76970b1f",
    "snapshot_features_v3": "2fbad64fa7dc049c7ab9c37d05a306a76cd6ada2fdd74b2cb5ed5e5cb9436561",
    "reference_features": "cfd6eef916096b546cc8320d521e7fb82e78bdc52628d847bc786b0e865361c0",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pin(path: Path, expected: str, label: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"PINNED_HASH_MISMATCH:{label}:{observed}!={expected}")
    return {"path": str(path.relative_to(ROOT)), "sha256": observed, "expected": expected, "match": True}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def ids_hash(values: list[str] | set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(str(value) for value in values)).encode("utf-8")).hexdigest()


def verify_run_manifest(directory: Path, expected_manifest: str, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = directory / "manifest.json"
    manifest_pin = pin(manifest_path, expected_manifest, f"{label}_manifest")
    manifest = load_json(manifest_path)
    output_pins = {}
    for name, item in sorted((manifest.get("outputs") or {}).items()):
        if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
            raise ValueError(f"{label} manifest output is not hash-pinned: {name}")
        output_path = ROOT / str(item["path"])
        output_pins[name] = pin(output_path, str(item["sha256"]), f"{label}_output_{name}")
    return manifest, {"manifest": manifest_pin, "outputs": output_pins}


def load_branch_rows(branch: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_rows, _ = task15.load_analysis_rows(validation_target=True)
    if branch == "u0":
        return base_rows, {"branch": branch, "status": "reconstructed_not_verified", "source": "pinned U0 input rows; no historical reference cache exported"}
    v20_payload, v20_rows = task21.load_version20(V20_DIR / "observations.json", PINS["v20_observations"])
    v20_manifest = load_json(V20_DIR / "manifest.json")
    project_corrections, _, v20_corrections_pin = task21.load_project_corrections(v20_manifest, V20_DIR / "manifest.json")
    if branch == "project_only":
        rows, audit = task21.augment_rows(base_rows, v20_rows, project_corrections=project_corrections, apply_district=False)
        audit.update({"branch": branch, "status": "reconstructed_not_verified", "version20_pin": v20_payload["_pin"], "version20_corrections_pin": v20_corrections_pin})
        return rows, audit
    if branch == "project_plus_district":
        district_payload, district_rows = task21.load_candidate_dataset(DISTRICT_DIR / "observations.json", PINS["district_observations"], "district", "district_candidate")
        district_manifest = load_json(DISTRICT_DIR / "manifest.json")
        district_corrections, district_corrections_pin = task21.load_district_corrections(district_manifest, DISTRICT_DIR / "manifest.json")
        rows, audit = task21.augment_rows(base_rows, district_rows, project_corrections=project_corrections, district_corrections=district_corrections, apply_district=True)
        audit.update({"branch": branch, "status": "reconstructed_not_verified", "version20_pin": v20_payload["_pin"], "version20_corrections_pin": v20_corrections_pin, "district_pin": district_payload["_pin"], "district_corrections_pin": district_corrections_pin})
        return rows, audit
    raise ValueError(f"Unknown branch: {branch}")


def scope_hashes(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]]) -> dict[str, Any]:
    fit_ids = [str(row["observation_id"]) for row in fit_rows]
    query_ids = [str(row["observation_id"]) for row in query_rows]
    fit_clusters = [str(row["property_cluster_id"]) for row in fit_rows]
    query_clusters = [str(row["property_cluster_id"]) for row in query_rows]
    fit_listings = [str(row.get("source_listing_id")) for row in fit_rows]
    query_listings = [str(row.get("source_listing_id")) for row in query_rows]
    return {
        "fit_scope_hash": ids_hash(fit_ids),
        "fit_observation_ids_sha256": ids_hash(fit_ids),
        "fit_cluster_ids_sha256": ids_hash(fit_clusters),
        "fit_listing_ids_sha256": ids_hash(fit_listings),
        "query_observation_ids_sha256": ids_hash(query_ids),
        "fit_rows": len(fit_rows),
        "query_rows": len(query_rows),
        "fit_clusters": len(set(fit_clusters)),
        "query_clusters": len(set(query_clusters)),
        "fit_query_cluster_overlap": len(set(fit_clusters) & set(query_clusters)),
        "fit_query_listing_overlap": len(set(fit_listings) & set(query_listings)),
    }


def reference_records(query_rows: list[dict[str, Any]], references: list[dict[str, Any]], scope: dict[str, Any], scope_id: str, outer_fold: int | None) -> list[dict[str, Any]]:
    by_id = {str(item["observation_id"]): item for item in references}
    if set(by_id) != {str(row["observation_id"]) for row in query_rows}:
        raise ValueError(f"Reference query IDs mismatch for {scope_id}")
    records = []
    for row in query_rows:
        item = by_id[str(row["observation_id"])]
        reference_ppsqm = item.get("reference_ppsqm")
        area_times_reference_price = item.get("baseline_total_price_vnd")
        records.append({
            "observation_id": str(row["observation_id"]),
            "partition": row.get("partition"),
            "outer_fold": outer_fold,
            "property_cluster_id": row.get("property_cluster_id"),
            "source_listing_id": row.get("source_listing_id"),
            "reference_ppsqm": reference_ppsqm,
            "area_times_reference_price": area_times_reference_price,
            "reference_level": item.get("fallback_level") or "UNKNOWN",
            "reference_support_clusters": int(item.get("support_cluster_count") or 0),
            "reference_missing": bool(item.get("reference_missing")),
            "project_id_effective": row.get("project_id"),
            "district_effective": row.get("district"),
            "district_missing": bool(row.get("district_missing", row.get("district") in {None, "", "UNKNOWN"})),
            "scope_id": scope_id,
            "fit_scope_hash": scope["fit_scope_hash"],
            "fit_observation_ids_sha256": scope["fit_observation_ids_sha256"],
            "fit_cluster_ids_sha256": scope["fit_cluster_ids_sha256"],
            "fit_listing_ids_sha256": scope["fit_listing_ids_sha256"],
            "fit_query_cluster_overlap": scope["fit_query_cluster_overlap"],
            "fit_query_listing_overlap": scope["fit_query_listing_overlap"],
            "reference_engine": "avm.modeling.reference_features.ReferenceIndex",
            "reference_fit_pool_only": True,
            "target_used_for_query_row": False,
        })
    return records


def export_branch(branch: str, rows: list[dict[str, Any]], fold_manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows = [row for row in rows if row.get("partition") == "train"]
    validation_rows = [row for row in rows if row.get("partition") == "validation"]
    if len(train_rows) != 4072 or len(validation_rows) != 949:
        raise ValueError(f"{branch}: fixed partition counts changed")
    query_records = []
    scope_audit = []
    for outer_fold, fold in enumerate(fold_manifest["folds"]):
        fit_ids = {str(item) for item in fold["fit_ids"]}
        query_ids = {str(item) for item in fold["oof_ids"]}
        outer_fit = [row for row in train_rows if str(row["observation_id"]) in fit_ids]
        outer_query = [row for row in train_rows if str(row["observation_id"]) in query_ids]
        if len(outer_fit) + len(outer_query) != 4072:
            raise ValueError(f"{branch}: outer fold partition mismatch {outer_fold}")
        inner_refs = reference_features.build_oof_features(outer_fit, n_splits=REFERENCE_FOLDS, seed=SEED, smoothing_strength=0.0)
        query_refs = reference_features.ReferenceIndex(outer_fit, smoothing_strength=0.0).transform(outer_query)
        outer_scope = scope_hashes(outer_fit, outer_query)
        inner_scope = scope_hashes(outer_fit, outer_fit)
        query_records.extend(reference_records(outer_query, query_refs, outer_scope, f"outer{outer_fold}.query_fit_only", outer_fold))
        inner_audit = task21._audit_scope(f"outer{outer_fold}.train_inner_oof", outer_fit, outer_fit, inner_refs, "inner_oof_fit_pool_only")
        query_audit = task21._audit_scope(f"outer{outer_fold}.query_fit_only", outer_fit, outer_query, query_refs, "fit_pool_only_query_apply")
        inner_audit.update({"fit_scope_hash": inner_scope["fit_scope_hash"], "query_scope_hash": inner_scope["query_observation_ids_sha256"]})
        query_audit.update(outer_scope)
        scope_audit.extend([inner_audit, query_audit])
    full_inner_refs = reference_features.build_oof_features(train_rows, n_splits=REFERENCE_FOLDS, seed=SEED, smoothing_strength=0.0)
    validation_refs = reference_features.ReferenceIndex(train_rows, smoothing_strength=0.0).transform(validation_rows)
    full_scope = scope_hashes(train_rows, validation_rows)
    query_records.extend(reference_records(validation_rows, validation_refs, full_scope, "fulltrain.validation_fit_only", None))
    inner_audit = task21._audit_scope("fulltrain.train_inner_oof", train_rows, train_rows, full_inner_refs, "inner_oof_fit_pool_only")
    validation_audit = task21._audit_scope("fulltrain.validation_fit_only", train_rows, validation_rows, validation_refs, "fit_pool_only_query_apply")
    inner_audit.update({"fit_scope_hash": full_scope["fit_scope_hash"], "query_scope_hash": full_scope["query_observation_ids_sha256"]})
    validation_audit.update(full_scope)
    scope_audit.extend([inner_audit, validation_audit])
    query_records.sort(key=lambda item: item["observation_id"])
    if len(query_records) != 5021 or len({item["observation_id"] for item in query_records}) != 5021:
        raise ValueError(f"{branch}: query reference plane is not exactly 5021 unique rows")
    return query_records, scope_audit


def run(output_run_id: str) -> Path:
    output_dir = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID / output_run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    package = task21.verify_package()
    base = task21.verify_pinned_base()
    u0_manifest, u0_pins = verify_run_manifest(U0_DIR, PINS["u0_manifest"], "u0")
    project_manifest, project_pins = verify_run_manifest(PROJECT_ONLY_DIR, "2cfa699147ae9b9f5688cab4894622c45718c44bf254c793f3845c8cfc78d020", "project_only")
    project_dist_manifest, project_dist_pins = verify_run_manifest(PROJECT_DISTRICT_DIR, PINS["project_dist_manifest"], "project_plus_district")
    if sha256_file(V20_DIR / "manifest.json") != PINS["v20_manifest"] or sha256_file(V20_DIR / "handoff.json") != PINS["v20_handoff"]:
        raise RuntimeError("Version20 pin drift")
    if sha256_file(DISTRICT_DIR / "manifest.json") != PINS["district_manifest"] or sha256_file(DISTRICT_DIR / "handoff.json") != PINS["district_handoff"]:
        raise RuntimeError("District candidate pin drift")
    fold_manifest = load_json(FOLD_PATH)
    branches = {}
    audits = {}
    branch_audits = {}
    historical_manifest_pins = {"u0": u0_pins["manifest"], "project_only": project_pins["manifest"], "project_plus_district": project_dist_pins["manifest"]}
    historical_module_hashes = {"u0": None, "project_only": project_manifest.get("code_hashes", {}).get("module"), "project_plus_district": project_dist_manifest.get("code_hashes", {}).get("module")}
    current_adapter_hash = sha256_file(ROOT / "src/avm/modeling/luna_21_recovered_f2.py")
    for branch in ("u0", "project_only", "project_plus_district"):
        rows, branch_input_audit = load_branch_rows(branch)
        records, scope_audit = export_branch(branch, rows, fold_manifest)
        branches[branch] = records
        branch_audits[branch] = branch_input_audit
        audits[branch] = {"status": "reconstructed_not_verified", "reason": "No historical per-row reference cache was exported; references replayed from exact fit scopes without model refit.", "historical_manifest_sha256": historical_manifest_pins[branch]["sha256"], "historical_task21_module_sha256": historical_module_hashes[branch], "current_task21_module_sha256": current_adapter_hash, "historical_task21_module_hash_match": historical_module_hashes[branch] == current_adapter_hash if historical_module_hashes[branch] else False, "feature_plane_parity_proven": False, "scopes": scope_audit, "all_cluster_overlaps_zero": all((item.get("fit_query_cluster_overlap") in {None, 0}) and item.get("inner_oof_cluster_overlap_max") == 0 for item in scope_audit), "all_listing_overlaps_zero": all((item.get("fit_query_source_listing_overlap") in {None, 0}) and item.get("inner_oof_source_listing_overlap_max") == 0 for item in scope_audit), "query_rows": len(records), "reference_folds": REFERENCE_FOLDS, "target_used_for_query_rows": False}
    write_json(output_dir / "u0_reference_plane.json", {"schema_version": "task21-reference-plane-v1", "branch": "u0", "status": audits["u0"]["status"], "records": branches["u0"]})
    write_json(output_dir / "project_only_reference_plane.json", {"schema_version": "task21-reference-plane-v1", "branch": "project_only", "status": audits["project_only"]["status"], "records": branches["project_only"]})
    write_json(output_dir / "project_plus_district_reference_plane.json", {"schema_version": "task21-reference-plane-v1", "branch": "project_plus_district", "status": audits["project_plus_district"]["status"], "records": branches["project_plus_district"]})
    write_json(output_dir / "reference_audit.json", {"schema_version": "task21-reference-audit-v1", "branches": audits, "input_audits": branch_audits, "scope_rule": "outer-fit ReferenceIndex for OOF queries; full4072train ReferenceIndex for validation; inner OOF generated for fit feature plane only", "official_model_changed": False, "test_targets_loaded": False, "test_predictions_created": False})
    input_hashes = {"u0_manifest": PINS["u0_manifest"], "fold_manifest": PINS["fold_manifest"], "v20_observations": PINS["v20_observations"], "v20_manifest": PINS["v20_manifest"], "v20_handoff": PINS["v20_handoff"], "v20_corrections": "41af24ddcbe87150cb295f7891319c4a107695c0e28e132e8d86c137c0776e1e", "district_observations": PINS["district_observations"], "district_manifest": PINS["district_manifest"], "district_handoff": PINS["district_handoff"], "district_corrections": "6e2d73ddcc54da7a7e33facd7365531540859fa6121571153246acc74e53e783", "project_only_manifest": PINS["project_only_manifest"], "project_dist_manifest": PINS["project_dist_manifest"]}
    write_json(output_dir / "summary.json", {"schema_version": "task21-reference-summary-v1", "task_id": TASK_ID, "run_id": output_run_id, "status": "reference_export_candidate", "branches": {name: {"status": audits[name]["status"], "query_rows": len(records)} for name, records in branches.items()}, "official_model_changed": False, "test_targets_loaded": False, "test_predictions_created": False, "input_hashes": input_hashes})
    (output_dir / "checks.txt").write_text("PASS: run manifests, pinned inputs, and helper hashes verified.\nPASS: each branch has exactly 4072 OOF + 949 validation reference rows.\nPASS: references use outer-fit/fulltrain fit pools; no full-train target was used for outer queries.\nPASS: query reference rows carry fit-scope and isolation hashes.\nPASS: no model fit, test target/prediction, or official adoption.\nSTATUS: all planes are reconstructed_not_verified because historical per-row reference caches were not exported.\n", encoding="utf-8")
    (output_dir / "limitations.txt").write_text("Reference planes were replayed with the pinned reference engine and exact fit/query scopes. They are not asserted to be byte-identical to historical prediction feature matrices because the historical per-row reference cache was not exported; project-only historical TASK21 module hash differs from the current adapter. No model was refit.\n", encoding="utf-8")
    (output_dir / "handoff.json").write_text(json.dumps({"schema_version": "task21-reference-handoff-v1", "task_id": TASK_ID, "run_id": output_run_id, "status": "reference_export_candidate", "manifest_path": str((output_dir / "manifest.json").relative_to(ROOT)), "official_model_changed": False, "test_targets_used": False, "test_predictions_created": False, "reference_status": "reconstructed_not_verified"}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    outputs = {}
    for path in sorted(output_dir.iterdir()):
        if path.name != "manifest.json":
            outputs[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "task21-reference-manifest-v1", "task_id": TASK_ID, "run_id": output_run_id, "status": "reference_export_candidate", "command": f"python -B scripts/run_luna_21_reference_plane.py --run-id {output_run_id}", "versions": {"python": platform.python_version(), "numpy": np.__version__}, "code_hashes": {"reference_plane_module": sha256_file(Path(__file__)), "task21_adapter": sha256_file(ROOT / "src/avm/modeling/luna_21_recovered_f2.py"), "task15_helper": PINS["task15_module"], "reference_features": PINS["reference_features"]}, "input_hashes": input_hashes, "verified_run_manifests": {"u0": u0_pins, "project_only": project_pins, "project_plus_district": project_dist_pins}, "outputs": outputs, "policies": {"reference_status": "reconstructed_not_verified", "model_fit_count": 0, "test_targets_loaded": False, "test_predictions_created": False, "official_model_changed": False}}
    write_json(output_dir / "manifest.json", manifest)
    return output_dir


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    print(run(args.run_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
