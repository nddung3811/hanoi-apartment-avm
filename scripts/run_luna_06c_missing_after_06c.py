"""Run full-F2 U0 versus native-NaN M1 and hierarchy M2.

This is a new diagnostic run.  It consumes the hash-pinned after-06c U0
predictions as control and fits only the M1/M2 numeric missing routes on the
same full-F2 raw matrix and group folds.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from avm.modeling.luna_06c_full_f2_upgrade import (
    ANCHOR_CONFIG,
    metric_dict,
    prediction_records,
    sha256_file,
)
from run_luna_06c_full_f2_upgrade import (
    check_split,
    load_rows,
    read_json,
    rows_by_id,
    write_json,
)
from avm.modeling.luna_06c_missing_ablation import (
    F2_FEATURE_SET,
    M2_MIN_SUPPORT_UNIQUE_CLUSTERS,
    MissingRouteModel,
)
from run_luna_06c_full_f2_upgrade import evaluate_slices


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "run_20261009T000000Z"
OUT = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade_missing" / RUN_ID
AFTER_HANDOFF_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_review/f2_upgrade/after_06c/handoff.json"
AFTER_VERIFICATION_PATH = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_review/f2_upgrade/after_06c/verification.json"
OLD_RUN = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
FOLD_PATH = OLD_RUN / "fold_manifest.json"
OLD_TRAIN_PRED_PATH = OLD_RUN / "train_oof_predictions.json"
OLD_VALIDATION_PRED_PATH = OLD_RUN / "validation_predictions.json"

AFTER_HANDOFF_SHA = "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e"
AFTER_HANDOFF_FILE_SHA = "78f6ef72e40c9a12e9b2e28a2de946799c5ef091c0f0a718eba39322b06ad8c9"
OLD_OUTPUT_HASHES = {
    "baseline_reproduction.json": "33dc0ccca68ac8638abd9d01f4185d5411201d13db3eb1db983696a806a136b4",
    "train_oof_predictions.json": "9dac35d5e6340dc8df6146115ac2e02e6f6ddd81a2d91e5527bea652a73f223f",
    "validation_predictions.json": "9447e6a3ef7edec9f3c34408389ce0cbe1fb67460c7d39b782689d6066d4a80e",
    "feature_contract.json": "f0821999348e62c626139080ae6c2177c181e30ebaf12a75cee14d6601683886",
    "fold_manifest.json": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "summary.json": "bab3981d3536fdcf40cf5c722908e1f7989f44eca859d83e84b0dd3c29b87cdd",
    "paired_cluster_bootstrap.json": "305c98e53d04e9be369bed4176276b84c7b321c7bb446a0b32769a4e01053423",
}


def json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def verify_after_handoff() -> dict[str, Any]:
    handoff_sha = sha256_file(AFTER_HANDOFF_PATH)
    if handoff_sha != AFTER_HANDOFF_FILE_SHA:
        raise ValueError("after_06c handoff file hash mismatch")
    handoff = read_json(AFTER_HANDOFF_PATH)
    if handoff.get("manifest_sha256") != AFTER_HANDOFF_SHA:
        raise ValueError("after_06c manifest hash pin mismatch")
    checks = []
    for item in handoff.get("files", []):
        path = ROOT / item["path"]
        observed = sha256_file(path)
        checks.append({"path": item["path"], "expected": item["sha256"], "observed": observed, "match": observed == item["sha256"]})
        if observed != item["sha256"]:
            raise ValueError(f"after_06c output hash mismatch: {path}")
    if sha256_file(OLD_RUN / "manifest.json") != AFTER_HANDOFF_SHA:
        raise ValueError("after_06c manifest artifact hash mismatch")
    return {"handoff_path": str(AFTER_HANDOFF_PATH.relative_to(ROOT)), "handoff_sha256": handoff_sha, "manifest_sha256": AFTER_HANDOFF_SHA, "files": checks, "verification_sha256": sha256_file(AFTER_VERIFICATION_PATH)}


def load_control_predictions() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    for name, expected in OLD_OUTPUT_HASHES.items():
        observed = sha256_file(OLD_RUN / name)
        if observed != expected:
            raise ValueError(f"Pinned old output changed: {name}")
    train = read_json(OLD_TRAIN_PRED_PATH)["records"]
    validation = read_json(OLD_VALIDATION_PRED_PATH)["records"]
    train_u0 = [row for row in train if row.get("variant") == "U0"]
    validation_u0 = [row for row in validation if row.get("variant") == "U0"]
    if len(train_u0) != 4072 or len({row["observation_id"] for row in train_u0}) != 4072:
        raise ValueError("Pinned U0 OOF control cardinality mismatch")
    if len(validation_u0) != 949 or len({row["observation_id"] for row in validation_u0}) != 949:
        raise ValueError("Pinned U0 validation control cardinality mismatch")
    return train_u0, validation_u0, {"train_sha256": OLD_OUTPUT_HASHES["train_oof_predictions.json"], "validation_sha256": OLD_OUTPUT_HASHES["validation_predictions.json"]}


def align_control(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> np.ndarray:
    by_id = {record["observation_id"]: record for record in records}
    if set(by_id) != {str(row["observation_id"]) for row in rows}:
        raise ValueError("Control prediction IDs do not match current analysis rows")
    return np.asarray([float(by_id[str(row["observation_id"])]["prediction_vnd"]) for row in rows], dtype=float)


def route_records(
    rows: list[dict[str, Any]], predictions: np.ndarray, *, variant: str, fold: int | None, fit_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    output = prediction_records(rows, predictions, variant=variant, fold=fold, reference_fit_rows=fit_rows)
    return output


def run_route_oof(by_id: dict[str, dict[str, Any]], fold_manifest: dict[str, Any], route: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for fold in fold_manifest["folds"]:
        fit_rows = [by_id[str(item)] for item in fold["fit_ids"]]
        oof_rows = [by_id[str(item)] for item in fold["oof_ids"]]
        if {str(row["property_cluster_id"]) for row in fit_rows} & {str(row["property_cluster_id"]) for row in oof_rows}:
            raise ValueError(f"Fold cluster overlap: {fold['fold']}")
        model = MissingRouteModel.fit(fit_rows, route)
        predictions, metadata = model.predict(oof_rows)
        records.extend(route_records(oof_rows, predictions, variant=f"U0_{route}", fold=int(fold["fold"]), fit_rows=fit_rows))
        diagnostics.append({"fold": int(fold["fold"]), "fit_rows": len(fit_rows), "oof_rows": len(oof_rows), "contract": model.contract_summary(), "route_metadata": _metadata_counts(metadata)})
    return records, diagnostics


def _metadata_counts(metadata: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)  # type: ignore[name-defined]
    for row in metadata:
        for info in row.values():
            counts[str(info.get("level"))] += 1
    return dict(sorted(counts.items()))


def paired_bootstrap_all(rows: list[dict[str, Any]], base: np.ndarray, candidate: np.ndarray, *, seed: int = 42, iterations: int = 500) -> dict[str, Any]:
    clusters = sorted({str(row["property_cluster_id"]) for row in rows})
    by_cluster: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_cluster.setdefault(str(row["property_cluster_id"]), []).append(index)
    rng = np.random.default_rng(seed)
    metric_names = ("MAPE_pct", "MAE_vnd", "p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within_20_pct")
    samples = {name: [] for name in metric_names}
    for _ in range(iterations):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = [index for cluster in sampled for index in by_cluster[cluster]]
        sampled_rows = [rows[index] for index in indices]
        first = metric_dict(sampled_rows, base[indices])
        second = metric_dict(sampled_rows, candidate[indices])
        for name in metric_names:
            samples[name].append(float(second[name] - first[name]))
    first = metric_dict(rows, base)
    second = metric_dict(rows, candidate)
    return {
        "N": len(rows),
        "clusters": len(clusters),
        "iterations": iterations,
        "seed": seed,
        "pairing": "same property_cluster resample for U0 and candidate",
        "base_metrics": first,
        "candidate_metrics": second,
        "observed_delta": {name: second[name] - first[name] for name in metric_names},
        "delta_ci_95": {name: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] for name, values in samples.items()},
    }


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite run: {OUT}")
    OUT.mkdir(parents=True)
    handoff_check = verify_after_handoff()
    control_train, control_validation, control_hashes = load_control_predictions()
    rows, join_audit = load_rows()
    fold_manifest = read_json(FOLD_PATH)
    split_audit = check_split(rows, fold_manifest)
    by_id = rows_by_id(rows)
    train_rows = [row for row in rows if row.get("partition") == "train"]
    validation_rows = [row for row in rows if row.get("partition") == "validation"]
    if len(train_rows) != 4072 or len(validation_rows) != 949:
        raise ValueError("Unexpected train/validation cardinality")
    if split_audit["train_validation_cluster_overlap"] != 0:
        raise ValueError("Validation query clusters overlap outer training reference pool")

    control_oof = align_control(train_rows, control_train)
    control_validation_pred = align_control(validation_rows, control_validation)
    control_oof_metrics = metric_dict(train_rows, control_oof)
    control_validation_metrics = metric_dict(validation_rows, control_validation_pred)

    oof_records = list(control_train)
    validation_records = list(control_validation)
    route_diagnostics: dict[str, Any] = {}
    route_metrics: dict[str, Any] = {"U0": {"oof": control_oof_metrics, "validation": control_validation_metrics}}
    route_slices: dict[str, Any] = {"U0": evaluate_slices(validation_rows, control_validation_pred, train_rows)}
    route_validation_predictions = {"U0": control_validation_pred}
    for route in ("M1", "M2"):
        route_name = f"U0_{route}"
        route_oof, oof_diag = run_route_oof(by_id, fold_manifest, route)
        full_model = MissingRouteModel.fit(train_rows, route)
        validation_pred, validation_meta = full_model.predict(validation_rows)
        route_validation_predictions[route_name] = validation_pred
        route_validation = route_records(validation_rows, validation_pred, variant=route_name, fold=None, fit_rows=train_rows)
        oof_records.extend(route_oof)
        validation_records.extend(route_validation)
        route_diagnostics[route_name] = {"outer_oof": oof_diag, "full_train_validation": {"contract": full_model.contract_summary(), "route_metadata": _metadata_counts(validation_meta)}}
        oof_rows_for_route = [by_id[row["observation_id"]] for row in route_oof]
        oof_pred_for_route = np.asarray([row["prediction_vnd"] for row in route_oof], dtype=float)
        route_metrics[route_name] = {"oof": metric_dict(oof_rows_for_route, oof_pred_for_route), "validation": metric_dict(validation_rows, validation_pred)}
        route_slices[route_name] = evaluate_slices(validation_rows, validation_pred, train_rows)

    bootstrap = {}
    for route_name in ("U0_M1", "U0_M2"):
        bootstrap[route_name] = paired_bootstrap_all(validation_rows, control_validation_pred, route_validation_predictions[route_name], seed=42, iterations=500)

    leaderboard = []
    for variant in ("U0", "U0_M1", "U0_M2"):
        metrics = route_metrics[variant]
        leaderboard.append({
            "variant": variant,
            "role": "M0_control" if variant == "U0" else "missing_route_ablation",
            "validation_N": metrics["validation"]["N"],
            "validation_MAPE_pct": metrics["validation"]["MAPE_pct"],
            "validation_MdAPE_pct": metrics["validation"]["MdAPE_pct"],
            "validation_MAE_vnd": metrics["validation"]["MAE_vnd"],
            "validation_p90_APE_pct": metrics["validation"]["p90_APE_pct"],
            "validation_p95_APE_pct": metrics["validation"]["p95_APE_pct"],
            "validation_p99_APE_pct": metrics["validation"]["p99_APE_pct"],
            "validation_max_APE_pct": metrics["validation"]["max_APE_pct"],
            "validation_within_20_pct": metrics["validation"]["within_20_pct"],
            "oof_N": metrics["oof"]["N"],
            "oof_MAPE_pct": metrics["oof"]["MAPE_pct"],
            "oof_MdAPE_pct": metrics["oof"]["MdAPE_pct"],
            "oof_MAE_vnd": metrics["oof"]["MAE_vnd"],
            "oof_p90_APE_pct": metrics["oof"]["p90_APE_pct"],
            "oof_p95_APE_pct": metrics["oof"]["p95_APE_pct"],
            "oof_p99_APE_pct": metrics["oof"]["p99_APE_pct"],
            "delta_validation_MAPE_vs_U0": metrics["validation"]["MAPE_pct"] - control_validation_metrics["MAPE_pct"],
            "delta_oof_MAPE_vs_U0": metrics["oof"]["MAPE_pct"] - control_oof_metrics["MAPE_pct"],
            "delta_validation_MAE_vs_U0": metrics["validation"]["MAE_vnd"] - control_validation_metrics["MAE_vnd"],
            "delta_oof_MAE_vs_U0": metrics["oof"]["MAE_vnd"] - control_oof_metrics["MAE_vnd"],
        })

    decisions = []
    for route_name in ("U0_M1", "U0_M2"):
        row = next(item for item in leaderboard if item["variant"] == route_name)
        upper = bootstrap[route_name]["delta_ci_95"]["MAPE_pct"][1]
        clear_gain = row["delta_oof_MAPE_vs_U0"] < 0 and row["delta_validation_MAPE_vs_U0"] < 0 and upper < 0
        decisions.append({"variant": route_name, "decision": "candidate_review_only" if clear_gain else "defer_no_clear_gain", "official_model_adoption": False, "evidence": {"validation_delta_mape_pct": row["delta_validation_MAPE_vs_U0"], "oof_delta_mape_pct": row["delta_oof_MAPE_vs_U0"], "paired_cluster_ci95_delta_mape_pct": bootstrap[route_name]["delta_ci_95"]["MAPE_pct"]}, "combined_feature_variants": "not_run; GEO19/admin were already deferred and no reason to open a combined grid"})

    contract_summaries = {"U0_M1": route_diagnostics["U0_M1"]["full_train_validation"]["contract"], "U0_M2": route_diagnostics["U0_M2"]["full_train_validation"]["contract"]}
    if contract_summaries["U0_M1"]["feature_names_sha256"] != contract_summaries["U0_M2"]["feature_names_sha256"]:
        raise ValueError("M1/M2 encoded feature schema mismatch")

    write_json(OUT / "baseline_control.json", {"schema_version": "luna-06c-missing-baseline-control-v1", "source_run": str(OLD_RUN.relative_to(ROOT)), "source_control_hashes": control_hashes, "variant": "U0", "feature_set": F2_FEATURE_SET, "config": ANCHOR_CONFIG, "reference_smoothing_strength": 0.0, "validation_metrics": control_validation_metrics, "oof_metrics": control_oof_metrics, "test_target_used": False})
    write_json(OUT / "missing_route_contract.json", {"schema_version": "luna-06c-missing-route-contract-v1", "control": "U0 uses locked M0 median+missing-indicator pipeline", "variants": {"U0_M1": {"numeric_route": "native_nan", "metadata": "locked missing indicators only", "scaler": "StandardScaler fit within fold on observed numeric values; NaN preserved"}, "U0_M2": {"numeric_route": "hierarchy_median", "levels": ["project", "current_ward_resolved_only", "legacy_district", "city", "global"], "min_support_unique_clusters": M2_MIN_SUPPORT_UNIQUE_CLUSTERS, "metadata": "locked missing indicators only", "fit_scope": "outer training rows only"}}, "same_raw_full_f2_fields": True, "same_transform_reference_onehot": True, "same_missing_flag_schema": True, "same_encoded_feature_names_sha256": contract_summaries["U0_M1"]["feature_names_sha256"], "own_or_heldout_targets_in_reference": False, "test_target_used": False, "unresolved_ward_fallback": "no_current_ward_group; hierarchy proceeds to legacy district/city/global"})
    write_json(OUT / "fold_manifest.json", fold_manifest)
    write_json(OUT / "train_oof_predictions.json", {"schema_version": "luna-06c-missing-oof-v1", "target_included": True, "partition_scope": ["train"], "records": oof_records})
    write_json(OUT / "validation_predictions.json", {"schema_version": "luna-06c-missing-validation-v1", "target_included": True, "partition_scope": ["validation"], "records": validation_records})
    with (OUT / "leaderboard.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(leaderboard[0]))
        writer.writeheader()
        writer.writerows(leaderboard)
    write_json(OUT / "paired_cluster_bootstrap.json", {"schema_version": "luna-06c-missing-paired-cluster-bootstrap-v1", "comparisons": bootstrap})
    write_json(OUT / "validation_slices.json", {"schema_version": "luna-06c-missing-validation-slices-v1", "slices": route_slices})
    write_json(OUT / "route_diagnostics.json", {"schema_version": "luna-06c-missing-route-diagnostics-v1", "routes": route_diagnostics})
    write_json(OUT / "adoption_decisions.json", {"schema_version": "luna-06c-missing-adoption-v1", "official_model_changed": False, "decisions": decisions})
    write_json(OUT / "rejected_deferred_features.json", {"schema_version": "luna-06c-missing-deferred-v1", "items": [{"feature_or_block": "GEO19/admin", "status": "deferred", "reason": "prior full-F2 add-one run had no clear OOF gain; no chase-validation rerun"}, {"feature_or_block": "semantics_new_03c", "status": "deferred", "reason": "03c gate/hold; frozen F2 fields retained"}, {"feature_or_block": "project_geo08", "status": "waiting_for_pinned_handoff", "reason": "08 overlay+manifest SHA not present in this handoff"}, {"feature_or_block": "combined_variants", "status": "not_run", "reason": "no clear M1/M2 gain or approved feature bundle to justify combined experiments"}]})
    write_json(OUT / "checks.json", {"schema_version": "luna-06c-missing-checks-v1", "after_06c_handoff": handoff_check, "old_control_hashes": control_hashes, "join_audit": join_audit, "split_audit": split_audit, "fold_manifest_sha256": sha256_file(FOLD_PATH), "same_ids_control_and_routes": True, "same_encoded_feature_schema_M1_M2": True, "test_target_loaded": False, "test_target_used": False, "locked_config": ANCHOR_CONFIG, "reference_fit_scope": "inner OOF for training feature references; outer training pool for validation/query; no test"})
    write_json(OUT / "changes.json", {"schema_version": "luna-06c-missing-changes-v1", "added_files": ["src/avm/modeling/luna_06c_missing_ablation.py", "scripts/run_luna_06c_missing_after_06c.py"], "new_run_only": True, "old_run_modified": False, "shared_pipeline_modified": False, "model_budget_changed": False, "features_changed": False, "official_model_changed": False})
    write_json(OUT / "limitations.json", {"schema_version": "luna-06c-missing-limitations-v1", "items": ["Existing test partition remains excluded because it was historically exposed.", "No original M0 fit-state object was copied; U0 control uses hash-pinned full-F2 predictions from after-06c.", "M1/M2 are diagnostic missing-route experiments, not official adoption.", "M2 uses only evidence-backed resolved current wards; unresolved ward values are not statistically filled as ward groups.", "Project-GEO08 remains pending its own overlay and manifest hash."]})
    write_json(OUT / "summary.json", {"schema_version": "luna-06c-missing-summary-v1", "task_id": "06c_full_F2_upgrade_missing", "run_id": RUN_ID, "status": "completed_U0_M1_M2", "observations": {"train": len(train_rows), "validation": len(validation_rows), "train_clusters": split_audit["train_clusters"], "validation_clusters": split_audit["validation_clusters"]}, "leaderboard": leaderboard, "decisions": decisions, "official_model_changed": False, "test_target_used": False})

    outputs = {}
    for path in sorted(OUT.iterdir()):
        outputs[path.name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {"schema_version": "luna-06c-missing-manifest-v1", "task_id": "06c_full_F2_upgrade_missing", "run_id": RUN_ID, "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "status": "candidate_research_only", "inputs": {"after_06c_handoff_sha256": AFTER_HANDOFF_SHA, "after_06c_manifest_sha256": AFTER_HANDOFF_SHA, "fold_manifest_sha256": sha256_file(FOLD_PATH), "old_control_train_predictions_sha256": control_hashes["train_sha256"], "old_control_validation_predictions_sha256": control_hashes["validation_sha256"]}, "code_fingerprint": {"new_module": sha256_file(ROOT / "src/avm/modeling/luna_06c_missing_ablation.py"), "new_driver": sha256_file(Path(__file__).resolve())}, "outputs": outputs, "provenance": {"feature_set": F2_FEATURE_SET, "config": ANCHOR_CONFIG, "reference_smoothing_strength": 0.0, "test_target_used": False}}
    write_json(OUT / "manifest.json", manifest)
    print(json.dumps({"run_dir": str(OUT), "leaderboard": leaderboard, "decisions": decisions}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
