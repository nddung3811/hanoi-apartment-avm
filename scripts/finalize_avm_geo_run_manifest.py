"""Create an immutable handoff manifest after a GEO protocol evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run = args.run_dir
    selection = read(run / "selection_lock.json")
    evaluation = read(run / "evaluation_manifest.json")
    outputs = {
        "model_lock": {
            "path": str(run / "selection_lock.json"),
            "sha256": sha(run / "selection_lock.json"),
            "canonical_sha256": evaluation["model_lock_sha256_canonical"],
        },
        "validation_leaderboard": {
            "path": str(run / "validation_leaderboard.json"),
            "sha256": sha(run / "validation_leaderboard.json"),
        },
        "geo_overlay": {
            "path": str(run / "geo_overlay.json"),
            "sha256": sha(run / "geo_overlay.json"),
        },
        "geo_overlay_manifest": {
            "path": str(run / "geo_overlay_manifest.json"),
            "sha256": sha(run / "geo_overlay_manifest.json"),
        },
        "geo_coverage": {
            "path": str(run / "geo_coverage.json"),
            "sha256": sha(run / "geo_coverage.json"),
        },
        "evaluation_manifest": {
            "path": str(run / "evaluation_manifest.json"),
            "sha256": sha(run / "evaluation_manifest.json"),
        },
        "test_evaluation": {
            "path": str(run / "test_evaluation.json"),
            "sha256": sha(run / "test_evaluation.json"),
        },
        "test_artifacts_manifest": {
            "path": str(run / "test_artifacts" / "manifest.json"),
            "sha256": sha(run / "test_artifacts" / "manifest.json"),
        },
        "test_slices": {
            "path": str(run / "test_artifacts" / "test_slices.json"),
            "sha256": sha(run / "test_artifacts" / "test_slices.json"),
        },
        "geo_test_slices": {
            "path": str(run / "test_artifacts" / "geo_test_slices.json"),
            "sha256": sha(run / "test_artifacts" / "geo_test_slices.json"),
        },
        "paired_cluster_bootstrap": {
            "path": str(run / "test_artifacts" / "paired_cluster_bootstrap.json"),
            "sha256": sha(run / "test_artifacts" / "paired_cluster_bootstrap.json"),
        },
        "shap_report": evaluation["shap_report"],
    }
    final = {
        "schema_version": "avm-snapshot-protocol-v3-geo-final-run",
        "run_id": run.name,
        "status": "completed_diagnostic_test_evaluation",
        "protocol_version": 3,
        "test_partition_previously_viewed": True,
        "selection_target_values_used": 0,
        "evaluation_target_values_used_for_metrics": 1242,
        "inputs_sha256": evaluation["input_sha256"],
        "execution_code_fingerprint": evaluation["execution_code_fingerprint"],
        "registry_sha256": evaluation["registry_sha256"],
        "selection_rule": selection["selection_rule"],
        "overall_selection_rule": selection["overall_selection_rule"],
        "validation_scope": {
            "common_validation_count": len(selection["validation_ids"]),
            "validation_B_all_rows_count": selection["validation_B_all_rows_count"],
            "validation_B_missing_count": selection["validation_B_missing_count"],
        },
        "winner": evaluation["winner"],
        "outputs": outputs,
    }
    output = run / "final_run_manifest.json"
    output.write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(output)
    print(sha(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
