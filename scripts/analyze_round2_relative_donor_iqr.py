"""Analyze a completed C1 OOF artifact; this command performs no fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from avm.diagnostics.phase3b_relative_iqr_analysis import analyze_relative_iqr_oof

CONTROL_REL = Path(
    "reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl"
)
CONTROL_SHA256 = "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    def reject_duplicates(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate_json_key:{key}")
            result[key] = value
        return result

    value = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates
    )
    if not isinstance(value, dict):
        raise ValueError("expected_json_object")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"jsonl_row_not_object:{index}")
        rows.append(row)
    return rows


def analyze(manifest_path: Path, output_dir: Path, repo_root: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError("analysis_output_already_exists")
    manifest_path = manifest_path.resolve()
    manifest = _read_json(manifest_path)
    if (
        manifest.get("status")
        != "CANDIDATE_TRAIN_OOF_COMPLETE_METRICS_PENDING_INDEPENDENT_ANALYSIS"
        or manifest.get("fit_count") != 5
        or manifest.get("train_rows") != 4072
        or manifest.get("prediction_rows") != 4072
    ):
        raise ValueError("candidate_manifest_scope_or_fit_gate_failed")

    def resolve(relative: str) -> Path:
        path = (repo_root / Path(relative)).resolve()
        if not path.is_relative_to(repo_root.resolve()) or not path.is_file():
            raise ValueError(f"manifest_artifact_path_invalid:{relative}")
        return path

    candidate_path = resolve(str(manifest["candidate_oof_path"]))
    audit_path = resolve(str(manifest["fold_audit_path"]))
    control_path = repo_root / CONTROL_REL
    if not control_path.is_file() or _sha256(control_path) != CONTROL_SHA256:
        raise ValueError("phase2b_control_oof_hash_mismatch")
    if _sha256(candidate_path) != manifest.get("candidate_oof_sha256"):
        raise ValueError("candidate_oof_hash_mismatch")
    if _sha256(audit_path) != manifest.get("fold_audit_sha256"):
        raise ValueError("candidate_fold_audit_hash_mismatch")

    control_rows = _read_jsonl(control_path)
    candidate_rows = _read_jsonl(candidate_path)
    audit = _read_json(audit_path)
    if audit.get("validation_targets_opened") is not False:
        raise ValueError("validation_target_gate_not_closed")
    if audit.get("test_targets_opened") is not False:
        raise ValueError("test_target_gate_not_closed")
    if audit.get("query_source_opened") is not False:
        raise ValueError("query_target_source_gate_not_closed")
    fold_records = audit.get("folds")
    if not isinstance(fold_records, list) or len(fold_records) != 5:
        raise ValueError("candidate_fold_audit_scope_invalid")
    required_complexity = (
        "relative_iqr_encoded_feature_name",
        "relative_iqr_encoded_feature_index",
        "relative_iqr_split_count",
        "relative_iqr_gain",
    )
    if any(
        any(key not in fold for key in required_complexity) for fold in fold_records
    ):
        raise ValueError("candidate_feature_importance_evidence_missing")
    complexity = {
        "status": "RECORDED_FROM_FITTED_CANDIDATE_FOLD_MODELS",
        "folds": [
            {key: fold[key] for key in required_complexity}
            for fold in sorted(fold_records, key=lambda item: int(item["fold"]))
        ],
    }
    result = analyze_relative_iqr_oof(
        control_rows,
        candidate_rows,
        complexity_evidence=complexity,
        expected_rows=4072,
        n_resamples=2000,
        seed=42,
    )
    output_dir = output_dir.resolve()
    if not output_dir.is_relative_to(repo_root.resolve()):
        raise ValueError("analysis_output_outside_repo")
    output_dir.mkdir(parents=True, exist_ok=False)
    analysis_path = output_dir / "paired_analysis.json"

    def json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [json_safe(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    analysis_path.write_text(
        json.dumps(json_safe(result), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    analysis_manifest = {
        "schema_version": "avm.round2-relative-donor-iqr-analysis-manifest.v1",
        "status": "TRAIN_OOF_PAIRED_ANALYSIS_COMPLETE",
        "candidate_manifest_path": manifest_path.relative_to(
            repo_root.resolve()
        ).as_posix(),
        "candidate_manifest_sha256": _sha256(manifest_path),
        "candidate_oof_path": candidate_path.relative_to(
            repo_root.resolve()
        ).as_posix(),
        "candidate_oof_sha256": _sha256(candidate_path),
        "candidate_fold_audit_path": audit_path.relative_to(
            repo_root.resolve()
        ).as_posix(),
        "candidate_fold_audit_sha256": _sha256(audit_path),
        "control_oof_path": CONTROL_REL.as_posix(),
        "control_oof_sha256": _sha256(control_path),
        "analysis_path": analysis_path.relative_to(repo_root.resolve()).as_posix(),
        "analysis_sha256": _sha256(analysis_path),
        "n_resamples": 2000,
        "bootstrap_seed": 42,
        "fit_count_during_analysis": 0,
        "validation_or_test_targets_opened": False,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(analysis_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return analysis_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest_path = args.candidate_manifest
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    output = args.output
    if not output.is_absolute():
        output = root / output
    result = analyze(manifest_path, output, root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
