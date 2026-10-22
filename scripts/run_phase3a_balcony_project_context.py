"""Add project outer-fit support context from pinned Phase2B query matrices."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from avm.diagnostics.phase3a_feature_context import analyze_train_oof_feature_context

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("reports/avm/phase3a_field_recovery/run_20261012/balcony_orientation")
ANALYSIS = RUN / "analysis/candidate_attempt_001"
PREVIOUS_ANALYSIS_MANIFEST = ANALYSIS / "manifest.json"
PROJECT_CONTEXT = ANALYSIS / "project_support_context.jsonl"
PROJECT_CONTEXT_MANIFEST = ANALYSIS / "project_support_context_manifest_v2.json"
CANDIDATE = RUN / "candidate_attempt_001/candidate_oof_predictions.jsonl"
CANDIDATE_AUDIT = RUN / "candidate_attempt_001/candidate_fold_audit.json"
CONTROL = Path("reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl")
FEATURE = "listing_balcony_orientation"
CATEGORIES = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"}

EXPECTED = {
    PREVIOUS_ANALYSIS_MANIFEST: "5b9b6a87cd6dd6cddad434207e6f997a055a2c4786c0536ed620dc48143f9ba6",
    PROJECT_CONTEXT: "c062e65dbc6d3aa3c9b5a6a4771ac0279f15d3470362fd7d6f58b801938020aa",
    PROJECT_CONTEXT_MANIFEST: "d0dc854d07c8129839144937f841c9327cd4a5ddfd329203e9641c401308de75",
    CANDIDATE: "b75a5dfae23d886091b15b4cc387aace3ef773e2c8bc71405a87db75ed34ff23",
    CANDIDATE_AUDIT: "ec15ec4c3d03359a663e5a8d7a1d5c30cb959c788e394b85d2ded10c9c2500ca",
    CONTROL: "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58",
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
    input_hashes = {str(path): sha256(path) for path in EXPECTED}
    for path, expected in EXPECTED.items():
        if input_hashes[str(path)] != expected:
            raise ValueError(f"pinned_sha256_mismatch:{path}")

    side_manifest = read_json(PROJECT_CONTEXT_MANIFEST)
    if side_manifest.get("data_sha256") != input_hashes[str(PROJECT_CONTEXT)]:
        raise ValueError("project_support_context_data_hash_mismatch")
    if side_manifest.get("row_count") != 4072 or side_manifest.get("logical_index") != 3:
        raise ValueError("project_support_context_scope_mismatch")

    side_rows = read_jsonl(PROJECT_CONTEXT)
    side_by_id: dict[str, dict[str, Any]] = {}
    for row in side_rows:
        key = str(row.get("observation_id") or "").strip()
        if not key or key in side_by_id:
            raise ValueError("project_support_observation_id_missing_or_duplicate")
        if any("target" in str(field).lower() or "price" in str(field).lower() for field in row):
            raise ValueError("project_support_context_contains_target_field")
        side_by_id[key] = row

    candidate_rows = read_jsonl(CANDIDATE)
    control_rows = read_jsonl(CONTROL)
    candidate_audit = read_json(CANDIDATE_AUDIT)
    candidate_by_id = {str(row["observation_id"]): row for row in candidate_rows}
    control_by_id = {str(row["observation_id"]): row for row in control_rows}
    if set(side_by_id) != set(candidate_by_id) or set(side_by_id) != set(control_by_id):
        raise ValueError("project_support_oof_id_set_mismatch")

    checked_buckets: dict[str, int] = {"0": 0, "1-2": 0, "3-5": 0, "6+": 0}
    for observation_id, side in side_by_id.items():
        candidate = candidate_by_id[observation_id]
        control = control_by_id[observation_id]
        value = float(side["project_cluster_count_log1p"])
        count = round(math.expm1(value))
        if abs(math.log1p(count) - value) > 1e-8:
            raise ValueError(f"project_support_not_integer_reconstructable:{observation_id}")
        bucket = "0" if count == 0 else "1-2" if count <= 2 else "3-5" if count <= 5 else "6+"
        if side.get("project_support_bucket") != bucket:
            raise ValueError(f"project_support_bucket_mismatch:{observation_id}")
        if candidate.get("fold") != side.get("fold") or control.get("fold") != side.get("fold"):
            raise ValueError(f"project_support_fold_mismatch:{observation_id}")
        if candidate.get("property_cluster_id") != control.get("property_cluster_id"):
            raise ValueError(f"paired_cluster_mismatch:{observation_id}")
        # The sidecar is the exact frozen project support feature from the T00
        # outer-fit query matrix. Attach it only to in-memory diagnostic rows.
        candidate["project_cluster_count_log1p"] = value
        control["project_cluster_count_log1p"] = value
        checked_buckets[bucket] += 1

    if sum(checked_buckets.values()) != 4072:
        raise ValueError("project_support_bucket_total_mismatch")
    context = analyze_train_oof_feature_context(
        control_rows,
        candidate_rows,
        feature_key=FEATURE,
        allowed_categories=CATEGORIES,
        category_fit_counts_by_fold={
            str(fold["fold"]): {
                str(k): int(v)
                for k, v in fold["candidate_fit_listing_balcony_orientation_counts"].items()
            }
            for fold in candidate_audit["folds"]
        },
    )
    # The feature-context checker needs per-fold feature counts to distinguish
    # outer-fit-seen from unseen; those are already pinned in the candidate audit.
    if not context.get("error_group_summaries"):
        raise ValueError("project_support_context_group_summaries_missing")

    # Extract just the support cross-section and keep the original full context
    # artifact immutable. Selected-cell support and donor-pool support remain
    # separate dimensions in the original context output.
    payload = {
        "schema_version": "avm.phase3a-balcony-project-support-context.v2",
        "scope": "exact fixed train-only five-fold OOF query project support from T00 raw matrix index 3",
        "feature_provenance": side_manifest["feature_provenance"],
        "source_manifest_sha256": input_hashes[str(PROJECT_CONTEXT_MANIFEST)],
        "source_data_sha256": input_hashes[str(PROJECT_CONTEXT)],
        "candidate_oof_sha256": input_hashes[str(CANDIDATE)],
        "control_oof_sha256": input_hashes[str(CONTROL)],
        "rows": len(side_by_id),
        "bins": checked_buckets,
        "outer_fit_project_support": context["error_group_summaries"]["project_support_from_outer_fit"],
        "selected_reference_cell_support": context["error_group_summaries"]["reference_selected_cell_support"],
        "eligible_reference_donor_support": context["error_group_summaries"]["allowed_donor_pool_support"],
        "interpretation_limit": "Descriptive OOF slices only; project support derives from each row's outer-fit pool. Reference cell/donor support are not substitutes.",
    }
    output = ANALYSIS / "project_support_context_diagnostics_v2.json"
    (ROOT / output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    output_sha = sha256(output)
    script_path = Path("scripts/run_phase3a_balcony_project_context.py")
    manifest = {
        "schema_version": "avm.phase3a-balcony-project-support-analysis-manifest.v2",
        "status": "PASS",
        "scope": "train-only; no labels opened; no fit",
        "input_sha256": input_hashes,
        "analysis_script_sha256": sha256(script_path),
        "output_path": str(output),
        "output_sha256": output_sha,
        "previous_analysis_manifest_sha256": input_hashes[str(PREVIOUS_ANALYSIS_MANIFEST)],
        "project_support_data_manifest_sha256": input_hashes[str(PROJECT_CONTEXT_MANIFEST)],
        "validated_ids_folds_rows": len(side_by_id),
        "feature_project_support_buckets": checked_buckets,
        "fit_count_this_analysis": 0,
    }
    manifest_path = ANALYSIS / "project_support_analysis_manifest_v2.json"
    (ROOT / manifest_path).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "output_sha256": output_sha, "manifest_sha256": sha256(manifest_path), "buckets": checked_buckets}, sort_keys=True))


if __name__ == "__main__":
    main()
