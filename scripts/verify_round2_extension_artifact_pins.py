"""Verify final parity gate, receipts, outputs, and live source code pins."""
# ruff: noqa: E501

from __future__ import annotations

import json
from datetime import UTC, datetime

from scripts.build_round2_extension_geo_parity import CHECKPOINT, OUT, ROOT, sha

OUTPUT = OUT / "artifact_pin_verification.json"


def verify() -> dict:
    if OUTPUT.exists():
        raise FileExistsError("artifact_pin_verification_exists")
    gate = json.loads((OUT / "parity_gate_receipt.json").read_text(encoding="utf-8"))
    geo = json.loads((OUT / "validation_receipt.json").read_text(encoding="utf-8"))
    feature = json.loads((OUT / "feature_row_validation_receipt.json").read_text(encoding="utf-8"))
    matrix = json.loads((OUT / "t00_matrix_parity_receipt.json").read_text(encoding="utf-8"))
    checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    matched = {
        "geo_sidecar": gate["source_and_output_sha256"]["heldout_geo_sidecar"] == sha(OUT / "heldout_geo_sidecar.jsonl"),
        "baseline_feature_rows": gate["source_and_output_sha256"]["baseline_feature_rows"] == sha(OUT / "baseline_feature_rows.jsonl"),
        "geo_validation_receipt": gate["source_and_output_sha256"]["geo_source_receipt"] == sha(OUT / "validation_receipt.json"),
        "feature_row_validation_receipt": gate["source_and_output_sha256"]["feature_row_receipt"] == sha(OUT / "feature_row_validation_receipt.json"),
        "matrix_parity_receipt": gate["source_and_output_sha256"]["base34_matrix_receipt"] == sha(OUT / "t00_matrix_parity_receipt.json"),
        "cohort_pin": gate["cohort_manifest_sha256"] == checkpoint["current_control"]["cohort_manifest"]["sha256"],
        "feature_builder_pin": feature["feature_builder_sha256"] == sha(ROOT / "scripts/run_data_v2_t00_baseline.py"),
        "feature_contract_pin": feature["feature_contract_sha256"] == sha(ROOT / "src/avm/modeling/features/contracts.py"),
        "matrix_builder_pin": matrix["builder_sha256"] == sha(ROOT / "src/avm/modeling/historical_t00.py"),
        "matrix_contract_pin": matrix["contract_sha256"] == sha(ROOT / "src/avm/modeling/features/contracts.py"),
        "geo_receipt_pass": geo["status"] == "PASS" and geo["checks"]["heldout_rows"] == 2191,
        "feature_receipt_pass": feature["status"] == "PASS" and feature["heldout_ids"] == 2191,
        "base34_matrix_pass": matrix["status"] == "PASS_NO_PREPROCESSOR_OR_ESTIMATOR_FIT",
        "gate_pass": gate["status"] == "PASS" and gate["base34_full_mapping_parity"] == "PASS",
    }
    if not all(matched.values()):
        raise ValueError(f"artifact_pin_validation_failed:{matched}")
    code_paths = (
        "scripts/build_round2_extension_geo_parity.py",
        "scripts/verify_round2_extension_geo_parity.py",
        "scripts/build_round2_extension_feature_row_parity.py",
        "scripts/verify_round2_extension_t00_feature_matrix.py",
        "scripts/finalize_round2_extension_parity_gate.py",
        "scripts/run_data_v2_t00_baseline.py",
        "src/avm/modeling/historical_t00.py",
        "src/avm/modeling/features/contracts.py",
    )
    receipt = {
        "schema_version": "avm.round2-extension.artifact-pin-verification.v1",
        "status": "PASS",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "matched_checks": matched,
        "current_code_sha256": {path: sha(ROOT / path) for path in code_paths},
        "gate_receipt_sha256": sha(OUT / "parity_gate_receipt.json"),
        "gate_scope": "FEATURE_PIPELINE_PARITY=YES; raw base34 mapping under current DEV donor scope",
        "heldout_target_or_source_text_decoded": False,
        "model_fit_or_scoring": False,
    }
    OUTPUT.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return receipt


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
