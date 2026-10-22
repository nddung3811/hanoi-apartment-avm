"""Select snapshot A/B configurations, then evaluate a hash-bound model lock."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

from avm.modeling.snapshot_ab import (
    CATEGORICAL_ENCODING_RULE,
    FEATURE_ALLOWLIST,
    FEATURE_TRANSFORMS,
    MISSING_INDICATORS,
    MODEL_NAMES,
    MODEL_TARGET_TRANSFORMS,
    canonical_sha256,
    evaluate_snapshot_models,
    select_snapshot_models,
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path, *, field: str) -> tuple[Any, bytes]:
    try:
        raw = path.read_bytes()
        return json.loads(raw), raw
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {field}: {exc}") from exc


def _dataset_rows(payload: Any) -> list[dict[str, Any]]:
    rows = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Input JSON must contain a records list of objects")
    return rows


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_artifacts(
    output_dir: Path,
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    report: dict[str, Any],
    fitted: dict[str, Any],
    *,
    input_sha256: str,
    cohort_sha256: str,
    model_lock_sha256: str,
) -> Path:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Artifact directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    by_id = {str(row["observation_id"]): row for row in rows}
    prediction_path = output_dir / "predictions.jsonl"
    model_manifest: dict[str, Any] = {}
    with prediction_path.open("w", encoding="utf-8") as handle:
        for family in MODEL_NAMES:
            model_manifest[family] = {}
            family_predictions = fitted["predictions"][family]
            for variant in ("A_complete", "B_missing_allowed"):
                model = fitted["models"][family][variant]
                model_path = output_dir / f"{family}__{variant}.joblib"
                joblib.dump(model, model_path)
                model_manifest[family][variant] = {
                    "config": report["models"][family]["config"],
                    "fit_rows_train_plus_validation": report["models"][family][variant][
                        "fit_rows_train_plus_validation"
                    ],
                    "model_file": model_path.name,
                    "model_sha256": _sha256(model_path.read_bytes()),
                }
                slices = family_predictions[variant]
                for partition, ids_key in (
                    ("common_test", "common_test_ids"),
                    ("missing_feature_test", "b_missing_feature_test_ids"),
                ):
                    ids = cohort[ids_key]
                    predictions = slices.get(partition, ())
                    if variant == "A_complete" and partition == "missing_feature_test":
                        ids = []
                    if len(ids) != len(predictions):
                        raise ValueError(
                            f"Prediction count mismatch: {family} {variant} {partition}"
                        )
                    for observation_id, prediction in zip(
                        ids, predictions, strict=True
                    ):
                        row = by_id[observation_id]
                        handle.write(
                            json.dumps(
                                {
                                    "observation_id": observation_id,
                                    "property_cluster_id": row["property_cluster_id"],
                                    "model_family": family,
                                    "config": report["models"][family]["config"],
                                    "variant": variant,
                                    "partition": partition,
                                    "fit_scope": "train_plus_validation",
                                    "actual_price_vnd": row["asking_price_vnd"],
                                    "predicted_price_vnd": float(prediction),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
    manifest = {
        "schema_version": "avm-snapshot-train-val-test-artifacts-v2",
        "input_sha256": input_sha256,
        "cohort_sha256": cohort_sha256,
        "model_lock_sha256": model_lock_sha256,
        "model_lock_sha256_kind": "canonical_json",
        "quality_review_status": cohort.get("quality_review_status", "unknown"),
        "evaluation_scope": report["evaluation_scope"],
        "feature_allowlist": list(FEATURE_ALLOWLIST),
        "feature_transforms": FEATURE_TRANSFORMS,
        "categorical_encoding_rule": CATEGORICAL_ENCODING_RULE,
        "model_target_transforms": MODEL_TARGET_TRANSFORMS,
        "missing_indicators": list(MISSING_INDICATORS),
        "target": report["target"],
        "selection_rule": (
            "locked before test evaluation; no tuning in evaluation phase"
        ),
        "common_test_rows": report["common_test_rows"],
        "missing_feature_test_rows": report["missing_feature_test_rows"],
        "models": model_manifest,
        "predictions_file": prediction_path.name,
        "predictions_sha256": _sha256(prediction_path.read_bytes()),
    }
    manifest_path = output_dir / "manifest.json"
    _write_json_new(manifest_path, manifest)
    return manifest_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    select = subparsers.add_parser(
        "select", help="Fit train candidates and write a validation-only model lock."
    )
    select.add_argument("--input", required=True, type=Path)
    select.add_argument("--cohort", required=True, type=Path)
    select.add_argument(
        "--output", required=True, type=Path, help="New model lock JSON."
    )
    evaluate = subparsers.add_parser(
        "evaluate", help="Verify a model lock, refit, and evaluate test once."
    )
    evaluate.add_argument("--input", required=True, type=Path)
    evaluate.add_argument("--cohort", required=True, type=Path)
    evaluate.add_argument("--model-lock", required=True, type=Path)
    evaluate.add_argument(
        "--model-lock-sha256",
        required=True,
        help=(
            "Canonical JSON SHA-256 printed by select; this is not the lock "
            "file-bytes hash."
        ),
    )
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument(
        "--artifacts-dir",
        type=Path,
        help="Save locked fitted models, predictions and a hash manifest.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        payload, input_raw = _read_json(args.input, field="input dataset")
        cohort, cohort_raw = _read_json(args.cohort, field="cohort manifest")
        if not isinstance(cohort, dict):
            raise ValueError("Cohort manifest must be a JSON object")
        rows = _dataset_rows(payload)
        input_sha256 = _sha256(input_raw)
        cohort_sha256 = _sha256(cohort_raw)
        if cohort.get("input_sha256") != input_sha256:
            raise ValueError("Cohort input SHA-256 does not match dataset")

        if args.command == "select":
            lock = select_snapshot_models(
                rows,
                cohort,
                input_sha256=input_sha256,
                cohort_sha256=cohort_sha256,
            )
            _write_json_new(args.output, lock)
            print(args.output)
            print(f"model_lock_sha256={canonical_sha256(lock)}")
            print("model_lock_sha256_kind=canonical_json")
            return 0

        lock, _lock_raw = _read_json(args.model_lock, field="model lock")
        if not isinstance(lock, dict):
            raise ValueError("Model lock must be a JSON object")
        if (
            args.artifacts_dir
            and args.artifacts_dir.exists()
            and any(args.artifacts_dir.iterdir())
        ):
            raise ValueError(f"Artifact directory is not empty: {args.artifacts_dir}")
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}")
        evaluated = evaluate_snapshot_models(
            rows,
            cohort,
            lock,
            expected_lock_sha256=args.model_lock_sha256,
            input_sha256=input_sha256,
            cohort_sha256=cohort_sha256,
            return_artifacts=bool(args.artifacts_dir),
        )
        if args.artifacts_dir:
            report, fitted = evaluated
            artifact_manifest = _write_artifacts(
                args.artifacts_dir,
                rows,
                cohort,
                report,
                fitted,
                input_sha256=input_sha256,
                cohort_sha256=cohort_sha256,
                model_lock_sha256=args.model_lock_sha256,
            )
            report["artifact_manifest"] = str(artifact_manifest)
            report["artifact_manifest_sha256"] = _sha256(artifact_manifest.read_bytes())
        else:
            report = evaluated
        _write_json_new(args.output, report)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
