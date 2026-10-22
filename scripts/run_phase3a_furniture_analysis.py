"""Create the paired Phase 3A furniture OOF and residual-context reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

from avm.diagnostics.phase3a_error_context import analyze_train_oof_error_context
from avm.diagnostics.phase3a_furniture_analysis import (
    analyze_paired_furniture_oof,
    validate_paired_oof,
)
from avm.diagnostics.strict_json import strict_json_load, strict_json_loads

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("reports/avm/phase3a_furniture_recovery/run_20261011")
CANDIDATE = RUN / "candidate_attempt_003"
CONTROL = Path("reports/avm/phase2_research_basis/run_20261011/oof")
ANALYSIS = RUN / "analysis/candidate_attempt_003"
EXPECTED = {
    "candidate_manifest": "7abd7e0dd4dd0cc26cda0522670e1883cd40d6ba4f9b289b3f94cc9f8c366a4c",
    "candidate_oof": "a2e1f1da321d124867c1033f5ebc30ac044b0aeb216f87c84bee0a81bb4141c0",
    "candidate_audit": "2c986c0cdd4362f067d14ebdd7398f10da08e1f655fa21bdb9bacafa69446f86",
    "candidate_states": "09ed9e895f73d75438ee0b8f7a922dc4360a1a28dedf4c17e97c3474155f9e23",
    "postrun_audit_correction": "876b3ba37fe1b6334a21752958b1c75637ff567273fe19129601660c7c75b2ab",
    "control_manifest": "bbf87e9a9644290e0d68dc90f0ef547413a0a11c41e328e3bf41d4cfd98b829e",
    "control_oof": "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58",
    "control_audit": "82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e",
    "analysis_plan": "22685e28a546e66b443497f57813cbe41756ee28bf9a2dde5bd257bdfe06794d",
    "lineage": "817a4f4818953cd88678712aa7a9925a747980f0c1531baa217b8a8393e2b650",
    "contract": "798fa5c0ba3e482898416ae9767ba63f62d6c7fcf526eca3bb32f6ddda70fb5e",
    "preflight": "d8ea03b5829993fc983de3bc5f5071498fb3000d2d6ee4d8a16a99ae9ac2199b",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        strict_json_loads(line, source=f"{path}:{line_number}")
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if line.strip()
    ]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _verify_inputs() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_path = ROOT / CANDIDATE / "candidate_run_manifest.json"
    manifest = strict_json_load(manifest_path)
    if _sha(manifest_path) != EXPECTED["candidate_manifest"]:
        raise ValueError("candidate_manifest_hash_mismatch")
    if manifest["fit_count"] != 5 or manifest["train_rows"] != 4072:
        raise ValueError("candidate_fit_or_row_count_mismatch")
    if (
        manifest["validation_targets_opened"] is not False
        or manifest["test_targets_opened"] is not False
        or manifest["query_source_opened"] is not False
    ):
        raise ValueError("candidate_target_scope_not_train_only")

    preflight_path = ROOT / manifest["preflight_evidence_path"]
    contract_path = ROOT / manifest["prefit_contract_path"]
    if _sha(preflight_path) != EXPECTED["preflight"]:
        raise ValueError("preflight_evidence_hash_mismatch")
    if _sha(contract_path) != EXPECTED["contract"]:
        raise ValueError("prefit_contract_hash_mismatch")
    if manifest["analysis_plan_sha256"] != EXPECTED["analysis_plan"]:
        raise ValueError("analysis_plan_hash_mismatch")
    if manifest["protocol_lineage_sha256"] != EXPECTED["lineage"]:
        raise ValueError("protocol_lineage_hash_mismatch")

    path_hashes = {
        "candidate_oof": (manifest["candidate_oof_path"], EXPECTED["candidate_oof"]),
        "candidate_audit": (manifest["candidate_fold_audit_path"], EXPECTED["candidate_audit"]),
        "candidate_states": (manifest["candidate_fold_states_path"], EXPECTED["candidate_states"]),
        "control_oof": (CONTROL / "oof_predictions.jsonl", EXPECTED["control_oof"]),
        "control_audit": (CONTROL / "fold_audit.json", EXPECTED["control_audit"]),
        "control_manifest": (CONTROL / "manifest.json", EXPECTED["control_manifest"]),
    }
    for label, (path_or_relative, expected) in path_hashes.items():
        path = path_or_relative if isinstance(path_or_relative, Path) and path_or_relative.is_absolute() else ROOT / path_or_relative
        if _sha(path) != expected:
            raise ValueError(f"{label}_hash_mismatch")

    candidate_oof = _load_jsonl(ROOT / manifest["candidate_oof_path"])
    control_oof = _load_jsonl(ROOT / (CONTROL / "oof_predictions.jsonl"))
    candidate_audit = strict_json_load(ROOT / manifest["candidate_fold_audit_path"])
    correction_path = ROOT / CANDIDATE / "postrun_audit_correction.json"
    correction = strict_json_load(correction_path)
    if _sha(correction_path) != EXPECTED["postrun_audit_correction"]:
        raise ValueError("postrun_audit_correction_hash_mismatch")
    if correction["predictions_changed"] is not False or correction["model_fits_added"] != 0:
        raise ValueError("postrun_correction_not_metadata_only")
    if correction["candidate_oof_sha256"] != EXPECTED["candidate_oof"]:
        raise ValueError("postrun_correction_oof_hash_mismatch")
    corrected_folds = correction["consumption_audit_correction"]["folds"]
    if len(corrected_folds) != 5:
        raise ValueError("postrun_correction_fold_count_mismatch")
    if [fold["furniture_split_count"] for fold in corrected_folds] != [454, 404, 445, 453, 477]:
        raise ValueError("postrun_corrected_split_count_unexpected")
    if candidate_audit["fit_count"] != 5 or candidate_audit["oof_rows"] != 4072:
        raise ValueError("candidate_audit_scope_mismatch")
    if (
        candidate_audit["validation_targets_opened"] is not False
        or candidate_audit["test_targets_opened"] is not False
        or candidate_audit["query_source_opened"] is not False
    ):
        raise ValueError("candidate_audit_target_scope_mismatch")
    folds = candidate_audit["folds"]
    if len(folds) != 5:
        raise ValueError("candidate_fold_audit_count_mismatch")
    for fold in folds:
        if (
            fold["fit_query_cluster_overlap_count"] != 0
            or fold["max_reference_donor_overlap_count"] != 0
            or fold["query_clusters_excluded_from_model_preprocessor_reference"]
            is not True
        ):
            raise ValueError(f"candidate_fold_leakage_gate_failed:{fold['fold']}")
        if len(fold["furniture_fit_counts"]) != 5:
            raise ValueError(f"candidate_furniture_category_count_metadata_invalid:{fold['fold']}")
    return manifest, candidate_audit, control_oof, candidate_oof


def _model_complexity(manifest: dict[str, Any]) -> dict[str, Any]:
    states_path = ROOT / manifest["candidate_fold_states_path"]
    states = joblib.load(states_path)
    folds: dict[str, Any] = {}
    for fold_id, state in sorted(states.items(), key=lambda item: int(item[0])):
        names = [str(name) for name in state["encoded_names"]]
        pipeline = state["pipeline"]
        model = pipeline.named_steps["model"]
        importance_type = getattr(model, "importance_type", None)
        if importance_type != "split":
            raise ValueError(f"unexpected_feature_importance_type:{fold_id}:{importance_type}")
        values = model.feature_importances_
        if len(values) != len(names):
            raise ValueError(f"model_encoded_width_mismatch:{fold_id}")
        furniture_indices = [
            index for index, name in enumerate(names) if name.startswith("categorical__x26_")
        ]
        furniture_names = [names[index] for index in furniture_indices]
        if len(furniture_indices) != 5:
            raise ValueError(f"furniture_encoded_column_count_mismatch:{fold_id}")
        folds[str(fold_id)] = {
            "encoded_width": len(names),
            "furniture_encoded_columns": furniture_names,
            "furniture_split_count": sum(int(values[index]) for index in furniture_indices),
            "importance_type": importance_type,
        }
    return {
        "folds": folds,
        "furniture_split_counts_by_fold": {
            fold: item["furniture_split_count"] for fold, item in folds.items()
        },
        "furniture_encoded_width_by_fold": {
            fold: len(item["furniture_encoded_columns"]) for fold, item in folds.items()
        },
        "feature_index_basis": "frozen logical field index 26 (`listing_furniture`) in encoded names `categorical__x26_<category>`",
        "importance_type": "split count from fitted fold model; no refit",
    }


def main() -> None:
    if (ROOT / ANALYSIS).exists():
        raise SystemExit("phase3a_analysis_output_exists_refusing_overwrite")
    manifest, audit, control, candidate = _verify_inputs()
    paired = validate_paired_oof(control, candidate, expected_observations=4072)
    model_complexity = _model_complexity(manifest)
    analysis = analyze_paired_furniture_oof(
        control,
        candidate,
        expected_observations=4072,
        n_resamples=2000,
        seed=42,
        candidate_metadata={
            "candidate_fit_count": manifest["fit_count"],
            "candidate_fold_fit_seconds": {
                str(fold["fold"]): fold["fit_seconds"] for fold in audit["folds"]
            },
            "control_fit_runtime": "unavailable; exact frozen Phase2B saved OOF reused",
            "candidate_model_complexity": model_complexity,
            "source_semantics": "Phase2E listing-furniture claims; not verified contents",
        },
    )
    context = analyze_train_oof_error_context(
        control, candidate, audit["folds"], expected_observations=4072
    )
    root_path = ROOT / ANALYSIS
    root_path.mkdir(parents=True, exist_ok=False)
    analysis_path = root_path / "paired_oof_analysis.json"
    context_path = root_path / "error_context_diagnostics.json"
    _write_json(analysis_path, analysis)
    _write_json(context_path, context)
    lineage = {
        "schema_version": "avm.phase3a-furniture-analysis-lineage.v1",
        "status": "paired_train_oof_analysis_complete",
        "candidate_manifest_path": str((CANDIDATE / "candidate_run_manifest.json").as_posix()),
        "candidate_manifest_sha256": EXPECTED["candidate_manifest"],
        "candidate_oof_path": manifest["candidate_oof_path"],
        "candidate_oof_sha256": EXPECTED["candidate_oof"],
        "candidate_fold_audit_sha256": EXPECTED["candidate_audit"],
        "postrun_audit_correction_path": str((CANDIDATE / "postrun_audit_correction.json").as_posix()),
        "postrun_audit_correction_sha256": EXPECTED["postrun_audit_correction"],
        "candidate_fold_states_sha256": EXPECTED["candidate_states"],
        "control_oof_path": str((CONTROL / "oof_predictions.jsonl").as_posix()),
        "control_oof_sha256": EXPECTED["control_oof"],
        "preflight_sha256": EXPECTED["preflight"],
        "prefit_contract_sha256": EXPECTED["contract"],
        "analysis_plan_sha256": EXPECTED["analysis_plan"],
        "protocol_lineage_sha256": EXPECTED["lineage"],
        "row_count": len(paired),
        "property_clusters": len({str(row["property_cluster_id"]) for row in paired}),
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "query_source_opened": False,
        "candidate_fit_count": 5,
        "control_fit_count": 0,
        "bootstrap_resamples": 2000,
        "bootstrap_seed": 42,
        "bootstrap_unit": "property_cluster_id",
        "analysis_code": {
            "script": str(Path(__file__).relative_to(ROOT).as_posix()),
            "script_sha256": _sha(Path(__file__)),
            "paired_analysis_module_sha256": _sha(
                ROOT / "src/avm/diagnostics/phase3a_furniture_analysis.py"
            ),
            "error_context_module_sha256": _sha(
                ROOT / "src/avm/diagnostics/phase3a_error_context.py"
            ),
        },
        "outputs": {},
        "limitations": [
            "All target-dependent summaries use only the 4,072 fixed train OOF labels.",
            "Five folds are fixed partitions, not five independent experiments.",
            "Historical correction of listing claims is not a verified furniture inventory.",
            "Residual group differences are descriptive and do not identify data/source causes.",
        ],
    }
    lineage["outputs"] = {
        analysis_path.name: {"sha256": _sha(analysis_path), "bytes": analysis_path.stat().st_size},
        context_path.name: {"sha256": _sha(context_path), "bytes": context_path.stat().st_size},
    }
    lineage_path = root_path / "analysis_manifest.json"
    _write_json(lineage_path, lineage)
    print(
        json.dumps(
            {
                "analysis_path": str(analysis_path.relative_to(ROOT)),
                "analysis_sha256": _sha(analysis_path),
                "error_context_path": str(context_path.relative_to(ROOT)),
                "error_context_sha256": _sha(context_path),
                "manifest_path": str(lineage_path.relative_to(ROOT)),
                "manifest_sha256": _sha(lineage_path),
                "mape_delta_percentage_points": analysis[
                    "mape_delta_percentage_points"
                ],
                "bootstrap_ci": analysis["paired_cluster_bootstrap"]["metrics"],
                "furniture_splits_by_fold": model_complexity[
                    "furniture_split_counts_by_fold"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
