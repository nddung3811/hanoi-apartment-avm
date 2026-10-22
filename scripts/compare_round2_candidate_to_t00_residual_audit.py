"""Compare a frozen train-OOF candidate against T00 using locked contexts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from avm.diagnostics.round2_paired_oof import analyze_paired_oof

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTEXT = Path(
    "reports/avm/autonomous_research_round2/run_20261012/planning/"
    "t00_champion_residual_audit_v1/attempt_004/train_oof_context_rows.jsonl"
)
CONTEXT_SHA256 = "6a3022a13a72a47ff1d9f42b6f49bf4c443f59f8c6c5cfb0500d98330ae1c517"
CONTEXT_FIELDS = (
    "price_quintile",
    "area_quartile",
    "bedroom_state",
    "bathroom_state",
    "city",
    "district",
    "project_id",
    "missingness_area_m2",
    "missingness_bedrooms",
    "missingness_bathrooms",
    "missingness_city",
    "missingness_district",
    "missingness_project_id",
    "missingness_reference_ppsqm",
    "project_support_bin",
    "project_novelty",
    "any_categorical_ohe_unseen",
    "project_id_ohe_unseen",
    "unseen_categorical_feature_count",
    "fallback_level",
    "reference_support_bin",
    "allowed_donor_support_bin",
    "relative_iqr_quartile",
    "relative_iqr_fallback",
    "signed_log_residual_band",
    "absolute_log_residual_gt_0_25",
    "absolute_log_residual_gt_0_50",
    "absolute_log_residual_gt_1",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _index(rows: list[dict[str, Any]], name: str) -> dict[str, dict[str, Any]]:
    result = {str(row["observation_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"candidate_audit_duplicate_id:{name}")
    return result


def compare(
    context_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    *,
    expected_rows: int = 4072,
) -> dict[str, Any]:
    context = _index(context_rows, "context")
    candidate = _index(candidate_rows, "candidate")
    if len(context) != expected_rows or context.keys() != candidate.keys():
        raise ValueError("candidate_audit_id_coverage_mismatch")
    control_arm = []
    candidate_arm = []
    for oid in sorted(context):
        frozen = context[oid]
        candidate_prediction = candidate[oid]
        for field in ("property_cluster_id", "fold", "target_vnd"):
            if frozen.get(field) != candidate_prediction.get(field):
                raise ValueError(f"candidate_audit_scope_mismatch:{field}:{oid}")
        control_arm.append(dict(frozen))
        trial = dict(frozen)
        trial["prediction_vnd"] = candidate_prediction["prediction_vnd"]
        candidate_arm.append(trial)
    return analyze_paired_oof(
        control_arm,
        candidate_arm,
        expected_rows=expected_rows,
        n_resamples=2000,
        seed=42,
        context_fields=CONTEXT_FIELDS,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-oof", type=Path, required=True)
    parser.add_argument("--candidate-expected-sha256", required=True)
    parser.add_argument("--context-rows", type=Path, default=DEFAULT_CONTEXT)
    parser.add_argument("--context-expected-sha256", default=CONTEXT_SHA256)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    candidate_path = (
        args.candidate_oof
        if args.candidate_oof.is_absolute()
        else ROOT / args.candidate_oof
    ).resolve()
    context_path = (
        args.context_rows
        if args.context_rows.is_absolute()
        else ROOT / args.context_rows
    ).resolve()
    output_dir = (
        args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    ).resolve()
    for path in (candidate_path, context_path):
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"candidate_audit_input_path_invalid:{path}")
    if not output_dir.is_relative_to(ROOT) or output_dir.exists():
        raise ValueError("candidate_audit_output_path_invalid_or_exists")
    candidate_sha = sha(candidate_path)
    context_sha = sha(context_path)
    if candidate_sha != args.candidate_expected_sha256:
        raise ValueError("candidate_audit_candidate_sha_mismatch")
    if context_sha != args.context_expected_sha256:
        raise ValueError("candidate_audit_context_sha_mismatch")
    analysis = compare(read_jsonl(context_path), read_jsonl(candidate_path))
    output_dir.mkdir(parents=True, exist_ok=False)
    analysis_path = output_dir / "paired_residual_context_analysis.json"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    script_path = Path(__file__).resolve()
    helper_path = ROOT / "src/avm/diagnostics/round2_paired_oof.py"
    manifest = {
        "schema_version": "avm.round2-candidate-residual-audit-manifest.v1",
        "status": "PAIRED_TRAIN_OOF_RESIDUAL_AUDIT_COMPLETE",
        "candidate_oof_path": candidate_path.relative_to(ROOT).as_posix(),
        "candidate_oof_sha256": candidate_sha,
        "frozen_context_rows_path": context_path.relative_to(ROOT).as_posix(),
        "frozen_context_rows_sha256": context_sha,
        "script_path": script_path.relative_to(ROOT).as_posix(),
        "script_sha256": sha(script_path),
        "paired_helper_path": helper_path.relative_to(ROOT).as_posix(),
        "paired_helper_sha256": sha(helper_path),
        "analysis_path": analysis_path.relative_to(ROOT).as_posix(),
        "analysis_sha256": sha(analysis_path),
        "rows": 4072,
        "bootstrap": {"unit": "property_cluster_id", "resamples": 2000, "seed": 42},
        "fit_count": 0,
        "validation_or_test_targets_opened": False,
        "label_use": (
            "Train OOF targets are joined after candidate OOF predictions are "
            "complete; used only for paired scoring and retrospective grouping."
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
