"""No-fit fold-zero check for mixed encoded prefix comparison behavior."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.data.lineage import load_anchor
from avm.modeling.historical_t00 import build_scope_matrices, historical_matrix_hash
from scripts.prepare_data_v2_comparable_v6 import (
    ANCHOR,
    COHORT,
    CONTROL,
    FIT_MANIFEST,
    _sha256,
)
from scripts.run_data_v2_comparable_v7_compat import same_encoded_numeric
from scripts.run_data_v2_t00_baseline import _feature_rows, _fold_split, read_jsonl


def run_smoke(root: Path, output: Path) -> dict[str, Any]:
    root = root.resolve()
    output = output if output.is_absolute() else root / output
    if output.exists():
        raise FileExistsError("comparable_v7_compat_smoke_output_exists")
    rows_path = root / COHORT / "development_rows.jsonl"
    folds_path = root / COHORT / "fold_assignments.jsonl"
    rows = read_jsonl(rows_path)
    folds = read_jsonl(folds_path)
    feature_rows = _feature_rows(rows)
    outer_fit, outer_query = next(iter(_fold_split(feature_rows, folds)))
    anchor = load_anchor(root / ANCHOR, repo_root=root)
    matrices = build_scope_matrices(
        outer_fit,
        [
            {key: value for key, value in row.items() if key != "asking_price_vnd"}
            for row in outer_query
        ],
        anchor=anchor,
    )
    manifest = json.loads((root / FIT_MANIFEST).read_text(encoding="utf-8"))
    fold = manifest["folds"][0]
    fit_hash = historical_matrix_hash(matrices.fit.matrix)
    query_hash = historical_matrix_hash(matrices.query.matrix)
    if fit_hash != fold["fit_raw_matrix_sha256"]:
        raise ValueError("comparable_v7_compat_smoke_fit_matrix_mismatch")
    if query_hash != fold["query_raw_matrix_sha256"]:
        raise ValueError("comparable_v7_compat_smoke_query_matrix_mismatch")

    pipeline_path = root / CONTROL / fold["pipeline_path"]
    if _sha256(pipeline_path) != fold["pipeline_sha256"]:
        raise ValueError("comparable_v7_compat_smoke_baseline_pipeline_hash_mismatch")
    baseline = joblib.load(pipeline_path)
    preprocessor = baseline.named_steps["preprocess"]
    fit_encoded = preprocessor.transform(matrices.fit.matrix)
    query_encoded = preprocessor.transform(matrices.query.matrix)
    # A heterogeneous candidate ColumnTransformer may expose the unchanged
    # numeric encoded prefix as object dtype. Exercise that representation on
    # real saved T00 encodings without fitting a new preprocessor.
    fit_object = np.asarray(fit_encoded, dtype=object)
    query_object = np.asarray(query_encoded, dtype=object)
    if not same_encoded_numeric(fit_object, fit_encoded):
        raise ValueError("comparable_v7_compat_smoke_fit_encoded_prefix_mismatch")
    if not same_encoded_numeric(query_object, query_encoded):
        raise ValueError("comparable_v7_compat_smoke_query_encoded_prefix_mismatch")

    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema_version": "avm.data-v2.comparable-v7-compat-smoke.v1",
        "status": "PASS_NO_FIT",
        "cohort_manifest_sha256": _sha256(root / COHORT / "cohort_manifest.json"),
        "development_rows_sha256": _sha256(rows_path),
        "fold_assignments_sha256": _sha256(folds_path),
        "saved_t00_fit_matrix_sha256": fit_hash,
        "saved_t00_query_matrix_sha256": query_hash,
        "fit_rows": len(outer_fit),
        "query_rows": len(outer_query),
        "encoded_fit_shape": list(fit_encoded.shape),
        "encoded_query_shape": list(query_encoded.shape),
        "object_to_float64_comparison": "PASS_EXACT_VALUES_AND_NAN_POSITIONS",
        "candidate_preprocessor_fit_count": 0,
        "candidate_estimator_fit_count": 0,
        "prediction_or_scoring": False,
        "heldout_access": False,
    }
    receipt_path = output / "compat_smoke_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    receipt["receipt_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.root, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
