"""Analyze pinned balcony-orientation train OOF without fitting models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from avm.diagnostics.phase3a_feature_context import analyze_train_oof_feature_context
from avm.diagnostics.phase3a_single_feature_analysis import analyze_single_feature_oof

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("reports/avm/phase3a_field_recovery/run_20261012/balcony_orientation")
CANDIDATE = RUN / "candidate_attempt_001"
PREFIT = RUN / "preflight_attempt_001"
CONTROL = Path("reports/avm/phase2_research_basis/run_20261011/oof")
PLAN = RUN / "analysis/frozen_analysis_plan.json"
PROTOCOL = Path("configs/protocols/phase3a_balcony_orientation_recovery.toml")
FEATURE = "listing_balcony_orientation"
CATEGORIES = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"}

EXPECTED = {
    CANDIDATE / "candidate_oof_predictions.jsonl": "b75a5dfae23d886091b15b4cc387aace3ef773e2c8bc71405a87db75ed34ff23",
    CANDIDATE / "candidate_fold_audit.json": "ec15ec4c3d03359a663e5a8d7a1d5c30cb959c788e394b85d2ded10c9c2500ca",
    CANDIDATE / "candidate_fold_states.joblib": "e6a3d27bf5f5342a13e0aec220eda1c3891d2063a3c2914f24d0023fe56b3610",
    CANDIDATE / "candidate_run_manifest.json": "77992d39a05de1f20c47cbe359e6929318733d94cf0f8246cf0fada0212f724f",
    CONTROL / "oof_predictions.jsonl": "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58",
    CONTROL / "fold_audit.json": "82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e",
    CONTROL / "manifest.json": "bbf87e9a9644290e0d68dc90f0ef547413a0a11c41e328e3bf41d4cfd98b829e",
    PREFIT / "prefit_contract.json": "12aca5c0b2580c5e45beed2c214a0360af8da3af3c2e9b2564fb49d5fc8bcb70",
    PREFIT / "preflight_evidence.json": "571046587aac7ff3ec593273c9f78f77dee2cbac4b2c34cf0c6dcc48434c4311",
    PREFIT / "recovery_prefit_receipt.json": "36f98dcec20eeebad1d64b46d93b1856067ca5046e2b3d3ad365bce27d725ad3",
    PREFIT / "reviewer_gate.json": "50d4ee7f6d9a99613071dd603bb063ee8e4d826307235704c2bae75624852ee8",
    PLAN: "7390a06fe4115dd737431bf2fb0544aca96c070ef752d62e4f3648cd913c484a",
    PROTOCOL: "af01b3c84667024bdae461e4dbea171e778bdf7adb041812e38891f4c5a7dd1d",
}


def sha256(path: Path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    actual = {str(path): sha256(path) for path in EXPECTED}
    for path, expected in EXPECTED.items():
        if actual[str(path)] != expected:
            raise ValueError(f"pinned_sha256_mismatch:{path}")

    candidate_oof = read_jsonl(CANDIDATE / "candidate_oof_predictions.jsonl")
    control_oof = read_jsonl(CONTROL / "oof_predictions.jsonl")
    audit = read_json(CANDIDATE / "candidate_fold_audit.json")
    run_manifest = read_json(CANDIDATE / "candidate_run_manifest.json")
    control_audit = read_json(CONTROL / "fold_audit.json")
    prefit = read_json(PREFIT / "preflight_evidence.json")

    if len(candidate_oof) != 4072 or len(control_oof) != 4072:
        raise ValueError("unexpected_oof_count")
    if run_manifest.get("fit_count") != 5 or audit.get("fit_count") != 5:
        raise ValueError("unexpected_candidate_fit_count")
    gates = ("query_source_opened", "validation_targets_opened", "test_targets_opened")
    if any(run_manifest.get(field) is not False for field in gates):
        raise ValueError("query_or_validation_test_target_gate_failed")
    if prefit.get("status") != "PASS" or prefit.get("fit_count") != 0:
        raise ValueError("prefit_packet_not_passed_before_fit")
    if len(audit.get("folds", [])) != 5:
        raise ValueError("candidate_fold_audit_scope_invalid")

    fit_counts: dict[str, dict[str, int]] = {}
    fold_complexity: dict[str, Any] = {}
    for fold_record in audit["folds"]:
        fold = str(fold_record["fold"])
        counts = fold_record.get("candidate_fit_listing_balcony_orientation_counts")
        if not isinstance(counts, dict) or sum(map(int, counts.values())) != int(
            fold_record["fit_observations"]
        ):
            raise ValueError(f"candidate_fold_category_count_invalid:{fold}")
        fit_counts[fold] = {str(k): int(v) for k, v in counts.items()}
        columns = fold_record.get("field_encoded_columns")
        split_use = fold_record.get("field_split_use_by_encoded_column")
        if not isinstance(columns, list) or not isinstance(split_use, dict):
            raise ValueError(f"candidate_fold_complexity_missing:{fold}")
        if set(columns) != set(split_use):
            raise ValueError(f"candidate_fold_encoded_columns_mismatch:{fold}")
        if any(not str(name).startswith("categorical__x29_") for name in columns):
            raise ValueError(f"unexpected_balcony_encoded_column:{fold}")
        if int(fold_record.get("logical_field_index", -1)) != 29:
            raise ValueError(f"unexpected_balcony_logical_index:{fold}")
        if int(fold_record.get("fit_query_cluster_overlap_count", -1)) != 0:
            raise ValueError(f"balcony_fold_cluster_overlap:{fold}")
        if int(fold_record.get("max_reference_donor_overlap_count", -1)) != 0:
            raise ValueError(f"balcony_fold_donor_overlap:{fold}")
        fold_complexity[fold] = {
            "encoded_width_total": fold_record.get("candidate_encoded_width"),
            "balcony_encoded_columns": columns,
            "balcony_split_use_by_encoded_column": split_use,
            "balcony_split_use_total": sum(map(int, split_use.values())),
            "fit_seconds": fold_record.get("fit_seconds"),
            "fit_observations": fold_record.get("fit_observations"),
            "query_observations": fold_record.get("query_observations"),
            "query_categories_unseen_in_fit": fold_record.get(
                "query_categories_unseen_in_fit"
            ),
        }

    analysis = analyze_single_feature_oof(
        control_oof,
        candidate_oof,
        feature_key=FEATURE,
        allowed_categories=CATEGORIES,
        category_fit_counts_by_fold=fit_counts,
        complexity_evidence={
            "folds": fold_complexity,
            "fit_count": run_manifest["fit_count"],
            "candidate_fit_seconds_sum": run_manifest.get("candidate_fit_seconds_sum"),
            "candidate_elapsed_seconds": run_manifest.get("elapsed_seconds"),
            "control_fit_runtime": run_manifest.get("control_fit_runtime"),
            "note": "encoded columns/splits verified from pinned audit; no control fit",
            "control_fold_fit_seconds": {
                str(record["fold"]): record.get("fit_seconds")
                for record in control_audit.get("folds", [])
            },
        },
    )
    context = analyze_train_oof_feature_context(
        control_oof,
        candidate_oof,
        feature_key=FEATURE,
        allowed_categories=CATEGORIES,
        category_fit_counts_by_fold=fit_counts,
    )

    output_dir = ROOT / RUN / "analysis/candidate_attempt_001"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "paired_oof_analysis.json": analysis,
        "feature_context_diagnostics.json": context,
    }
    for name, payload in outputs.items():
        (output_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    generated = {
        name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
        for name in outputs
    }
    manifest = {
        "schema_version": "avm.phase3a-balcony-orientation-analysis-manifest.v1",
        "scope": "fixed corrected-T00 train-only five-fold Group-OOF; no refit",
        "input_sha256": actual,
        "analysis_script_sha256": sha256(
            Path("scripts/run_phase3a_balcony_orientation_analysis.py")
        ),
        "generated_artifacts": generated,
        "bootstrap": {"unit": "property_cluster_id", "resamples": 2000, "seed": 42},
        "fit_count_this_analysis": 0,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "outputs": generated,
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "overall": analysis["overall"],
                "bootstrap": analysis["paired_cluster_bootstrap"],
                "fold_direction": analysis["fold_mape_direction"],
                "category": analysis["category_groups"],
                "context_tail": context["candidate_tail"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
