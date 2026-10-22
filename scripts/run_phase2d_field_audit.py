"""Generate target-gated Phase 2D field, missingness and categorical tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

from avm.diagnostics.phase2d_data import (
    load_phase2d_covariates,
    load_training_labels,
)
from avm.diagnostics.phase2d_missing import (
    analyze_phase2d_fields,
    write_phase2d_field_artifacts,
)
from avm.diagnostics.phase2d_stages import load_phase2d_stage_audit


def _write_json(path: Path, value: Any) -> str:
    text = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(*, repo_root: Path, output_dir: Path) -> dict[str, Any]:
    print("Loading pinned Phase 2D covariates and train-only labels...", flush=True)
    data = load_phase2d_covariates(repo_root)
    labels = load_training_labels(repo_root)
    anchor_path = repo_root / "configs/anchors/corrected_t00_20261010.toml"
    anchor_payload = tomllib.loads(anchor_path.read_text(encoding="utf-8"))
    logical_fields = set(anchor_payload["features"]["logical_order"])
    print("Scanning hash-pinned target-safe source stages...", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_audit = load_phase2d_stage_audit(
        repo_root=repo_root,
        corrected_rows=data.corrected_rows,
        logical_fields=logical_fields,
        checkpoint_path=output_dir / "inventory" / "stage_scope_progress.json",
    )
    print("Stage scan complete; assembling descriptive tables...", flush=True)
    result = analyze_phase2d_fields(data, labels, stage_audit=stage_audit)
    result["input_provenance"] = data.coverage
    result["anchor_verification"] = data.verification
    result["train_label_provenance"] = {
        "anchor_id": labels.anchor_id,
        "target_field": labels.target_field,
        "decoded_target_count": labels.decoded_target_count,
        "observation_ids_sha256": labels.observation_ids_sha256,
        "source_path": labels.source_path,
        "source_sha256": labels.source_sha256,
        "fold_manifest_sha256": labels.fold_manifest_sha256,
        "skipped_target_counts": labels.skipped_target_counts,
        "validation_test_targets_decoded": 0,
    }
    hashes = write_phase2d_field_artifacts(result, output_dir)
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["input_provenance"] = data.coverage
    manifest["anchor_verification"] = data.verification
    manifest["train_label_provenance"] = result["train_label_provenance"]
    manifest["stage_audit"] = result["stage_audit"]
    hashes["manifest.json"] = _write_json(manifest_path, manifest)
    return {
        "artifact_dir": str(output_dir),
        "artifact_hashes": hashes,
        "field_count": len(result["inventory"]),
        "seven_field_count": len(result["seven_field_audit"]),
        "train_label_count": labels.decoded_target_count,
        "model_fit_count": 0,
        "candidate_experiments": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/avm/phase2d_data_eda/run_20261011"),
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    result = run(repo_root=repo_root, output_dir=output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
