"""Analyze the pinned house-orientation train OOF without fitting models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from avm.diagnostics.phase3a_feature_context import analyze_train_oof_feature_context
from avm.diagnostics.phase3a_single_feature_analysis import analyze_single_feature_oof

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("reports/avm/phase3a_field_recovery/run_20261012/house_orientation")
CANDIDATE = RUN / "candidate_attempt_001"
CONTROL = Path("reports/avm/phase2_research_basis/run_20261011/oof")
EXPECTED = {
    CANDIDATE / "candidate_oof_predictions.jsonl": (
        "21ae1349afea5bbe0b6cdb70ecbfb8ca3ad216a2a3f665"
        "608c2e0fecc39042d2"
    ),
    CANDIDATE / "candidate_fold_audit.json": (
        "9b8d7cda047ed4214434576b35e04891998b9e8803d"
        "46bde0d089826a0b9536a"
    ),
    CANDIDATE / "candidate_run_manifest.json": (
        "ad50bafdcb5f891a88b03a533df0eb1f22848d9ecada"
        "e36be583498f5a1901ee"
    ),
    CONTROL / "oof_predictions.jsonl": (
        "b50f7938a2405f3396d5169516528f11576e75f563fa"
        "678399a1a35940ea4a58"
    ),
    CONTROL / "fold_audit.json": (
        "82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2"
        "b73d7232af6900edba0e"
    ),
    CONTROL / "manifest.json": (
        "bbf87e9a9644290e0d68dc90f0ef547413a0a11c41e"
        "328e3bf41d4cfd98b829e"
    ),
    RUN / "preflight_attempt_004/prefit_contract.json": (
        "449100004a754f5c6d09a77b427c3f4773b3b2171593"
        "05aeb6058ceacd1bf444"
    ),
    RUN / "preflight_attempt_004/preflight_evidence.json": (
        "4052d5d65e145c970d86ee131ed54ce6e4ed76d9b2a"
        "af51158cb6ce2653f2079"
    ),
}
FEATURE = "listing_house_orientation"
CATEGORIES = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"}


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
    correction_path = CANDIDATE / "postrun_audit_correction.json"
    correction = None
    if (ROOT / correction_path).exists():
        correction = read_json(correction_path)

    if len(candidate_oof) != 4072 or len(control_oof) != 4072:
        raise ValueError("unexpected_oof_count")
    if run_manifest.get("fit_count") != 5:
        raise ValueError("unexpected_candidate_fit_count")
    if any(
        run_manifest.get(field) is not False
        for field in (
            "query_source_opened",
            "validation_targets_opened",
            "test_targets_opened",
        )
    ):
        raise ValueError("query_or_validation_test_target_gate_failed")
    if len(audit.get("folds", [])) != 5:
        raise ValueError("candidate_fold_audit_scope_invalid")

    fit_counts: dict[str, dict[str, int]] = {}
    fold_complexity: dict[str, Any] = {}
    for fold_record in audit["folds"]:
        fold = str(fold_record["fold"])
        counts = fold_record.get("candidate_fit_listing_house_orientation_counts")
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
        if any(not str(name).startswith("categorical__x28_") for name in columns):
            raise ValueError(f"unexpected_house_encoded_column:{fold}")
        if int(fold_record.get("logical_field_index", -1)) != 28:
            raise ValueError(f"unexpected_house_logical_index:{fold}")
        if int(fold_record.get("fit_query_cluster_overlap_count", -1)) != 0:
            raise ValueError(f"house_fold_cluster_overlap:{fold}")
        if int(fold_record.get("max_reference_donor_overlap_count", -1)) != 0:
            raise ValueError(f"house_fold_donor_overlap:{fold}")
        fold_complexity[fold] = {
            "encoded_width_total": fold_record.get("encoded_width"),
            "house_encoded_columns": columns,
            "house_split_use_by_encoded_column": split_use,
            "house_split_use_total": fold_record.get("field_split_use_total"),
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
            "postrun_audit_correction": correction,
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
        "schema_version": "avm.phase3a-house-orientation-analysis-manifest.v1",
        "scope": "fixed corrected-T00 train-only five-fold Group-OOF; no refit",
        "input_sha256": actual,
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
                "manifest_sha256": hashlib.sha256(
                    manifest_path.read_bytes()
                ).hexdigest(),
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
