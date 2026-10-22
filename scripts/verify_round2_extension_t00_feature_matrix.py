"""Check T00 34-slot query-matrix construction without fitting or scoring."""
# ruff: noqa: E501

from __future__ import annotations

import json
from datetime import UTC, datetime

from avm.data.lineage import load_anchor
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import build_query_matrix, historical_matrix_hash
from scripts.build_round2_extension_geo_parity import DEV, OUT, ROOT, sha
from scripts.run_data_v2_t00_baseline import _feature_rows

ANCHOR = ROOT / "configs/anchors/corrected_t00_20261010.toml"
RECEIPT = OUT / "t00_matrix_parity_receipt.json"


def verify() -> dict:
    if RECEIPT.exists():
        raise FileExistsError("t00_matrix_parity_receipt_exists")
    fit_rows_raw = [json.loads(line) for line in DEV.open(encoding="utf-8")]
    fit_rows = _feature_rows(fit_rows_raw)
    queries: dict[str, list[dict]] = {s: [] for s in ("validation", "test")}
    sidecar = OUT / "baseline_feature_rows.jsonl"
    for line in sidecar.open(encoding="utf-8"):
        row = json.loads(line)
        queries[row["partition"]].append(row)
    anchor = load_anchor(ANCHOR, repo_root=ROOT)
    results = {}
    for split, rows in queries.items():
        matrices, isolation = build_query_matrix(
            fit_rows, rows, feature_contract(anchor.payload)
        )
        if matrices.matrix.shape != (len(rows), 34):
            raise ValueError(f"t00_feature_matrix_shape_mismatch:{split}")
        if matrices.logical_columns != tuple(
            anchor.payload["features"]["logical_order"]
        ):
            raise ValueError(f"t00_feature_matrix_schema_mismatch:{split}")
        query_ids = {row["observation_id"] for row in rows}
        reference_ids = {str(row["observation_id"]) for row in matrices.references}
        if query_ids != reference_ids:
            raise ValueError(f"t00_query_reference_ids_mismatch:{split}")
        results[split] = {
            "query_rows": len(rows),
            "raw_matrix_sha256": historical_matrix_hash(matrices.matrix),
            "logical_columns": list(matrices.logical_columns),
            "reference_rows": len(matrices.references),
            "group_isolation": isolation,
            "all_seven_locked_features_unknown": all(
                row.get(field) is None
                for row in rows
                for field in (
                    "area_basis",
                    "listing_floor",
                    "listing_furniture",
                    "listing_legal_status_claim",
                    "listing_house_orientation",
                    "listing_balcony_orientation",
                    "listing_building_tower",
                )
            ),
        }
    receipt = {
        "schema_version": "avm.round2-extension.t00-matrix-parity-receipt.v1",
        "status": "PASS_NO_PREPROCESSOR_OR_ESTIMATOR_FIT",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "builder": "avm.modeling.historical_t00.build_query_matrix",
        "builder_sha256": sha(ROOT / "src/avm/modeling/historical_t00.py"),
        "contract_sha256": sha(ROOT / "src/avm/modeling/features/contracts.py"),
        "anchor_sha256": sha(ANCHOR),
        "fit_scope": "current authorized DEV attempt_004 (8,035 rows); donor targets are used only inside the existing target-reference feature builder",
        "heldout_targets_or_source_text_decoded": False,
        "heldout_label_access": False,
        "preprocessor_fit_count": 0,
        "estimator_fit_count": 0,
        "prediction_or_scoring": False,
        "partitions": results,
    }
    RECEIPT.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    receipt["receipt_sha256"] = sha(RECEIPT)
    return receipt


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
