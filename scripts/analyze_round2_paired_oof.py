"""Hash-bound CLI for generic paired train-OOF analysis (no model fitting)."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

from avm.diagnostics.round2_paired_oof import analyze_paired_oof


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"jsonl_row_not_object:{line_number}")
        rows.append(row)
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control-prediction-field", default="prediction_vnd")
    parser.add_argument("--candidate-prediction-field", default="prediction_vnd")
    parser.add_argument("--control-expected-sha256")
    parser.add_argument("--candidate-expected-sha256")
    parser.add_argument("--expected-rows", type=int, default=4072)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-fields", default="")
    args = parser.parse_args()
    root = args.root.resolve()

    def resolve(value: Path) -> Path:
        path = value if value.is_absolute() else root / value
        path = path.resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"input_path_invalid:{value}")
        return path

    control_path = resolve(args.control)
    candidate_path = resolve(args.candidate)
    control_sha = _sha256(control_path)
    candidate_sha = _sha256(candidate_path)
    if (
        args.control_expected_sha256 is not None
        and control_sha != args.control_expected_sha256
    ):
        raise ValueError("control_input_expected_sha256_mismatch")
    if (
        args.candidate_expected_sha256 is not None
        and candidate_sha != args.candidate_expected_sha256
    ):
        raise ValueError("candidate_input_expected_sha256_mismatch")
    output_dir = args.output if args.output.is_absolute() else root / args.output
    output_dir = output_dir.resolve()
    if not output_dir.is_relative_to(root) or output_dir.exists():
        raise ValueError("output_path_outside_root_or_already_exists")

    control_rows = _read_jsonl(control_path)
    candidate_rows = _read_jsonl(candidate_path)
    context_fields = tuple(
        field.strip() for field in args.context_fields.split(",") if field.strip()
    )
    analysis = analyze_paired_oof(
        control_rows,
        candidate_rows,
        control_prediction_field=args.control_prediction_field,
        candidate_prediction_field=args.candidate_prediction_field,
        expected_rows=args.expected_rows,
        n_resamples=args.resamples,
        seed=args.seed,
        context_fields=context_fields,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    analysis_path = output_dir / "paired_analysis.json"
    _write_json(analysis_path, analysis)

    module_path = root / "src/avm/diagnostics/round2_paired_oof.py"
    manifest = {
        "schema_version": "avm.round2-paired-oof-analysis-manifest.v1",
        "status": "TRAIN_OOF_PAIRED_ANALYSIS_COMPLETE",
        "inputs": {
            "control": {
                "path": control_path.relative_to(root).as_posix(),
                "sha256": control_sha,
                "expected_sha256": args.control_expected_sha256,
                "hash_pre_pinned": args.control_expected_sha256 is not None,
            },
            "candidate": {
                "path": candidate_path.relative_to(root).as_posix(),
                "sha256": candidate_sha,
                "expected_sha256": args.candidate_expected_sha256,
                "hash_pre_pinned": args.candidate_expected_sha256 is not None,
            },
        },
        "analysis_path": analysis_path.relative_to(root).as_posix(),
        "analysis_sha256": _sha256(analysis_path),
        "analyzer_source": {
            "script_path": Path(__file__).resolve().relative_to(root).as_posix(),
            "script_sha256": _sha256(Path(__file__).resolve()),
            "module_path": module_path.relative_to(root).as_posix(),
            "module_sha256": _sha256(module_path),
        },
        "runtime": {"python_version": platform.python_version()},
        "bootstrap": {"n_resamples": args.resamples, "seed": args.seed},
        "fit_count": 0,
        "validation_or_test_targets_opened": False,
    }
    if _sha256(control_path) != control_sha or _sha256(candidate_path) != candidate_sha:
        raise ValueError("analysis_input_changed_during_run")
    manifest_path = output_dir / "manifest.json"
    _write_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
