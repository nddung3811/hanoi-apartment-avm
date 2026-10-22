"""Freeze source/data/runtime pins for M0 v2 with ID-first target loading."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import sklearn

from avm.data.lineage import load_anchor
from avm.modeling.features.contracts import feature_contract
from avm.modeling.m0_no_reference_v1 import (
    M0_EXCLUDED_RAW_FEATURES_V1,
    m0_feature_contract_v1,
)

ROOT_DIR = Path.cwd()
CHECKPOINT = Path(
    "reports/avm/data_v2/run_20261012/root_resume_review_attempt_001/current_checkpoint.json"
)
ANCHOR = Path("configs/anchors/corrected_t00_20261010.toml")
FIT_MANIFEST = Path(
    "reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/candidate_attempt_001/fit_manifest.json"
)
GEO_PARITY_RECEIPT = Path(
    "reports/avm/round2_extension/run_20261012/geo_parity_attempt_001/parity_gate_receipt.json"
)
SOURCES = (
    "scripts/freeze_data_v2_m0_noref_protocol_v2.py",
    "scripts/prepare_data_v2_m0_noref_v2.py",
    "scripts/run_data_v2_m0_noref_v2.py",
    "src/avm/modeling/m0_no_reference_v1.py",
    "src/avm/modeling/m0_target_loader_v2.py",
    "src/avm/modeling/features/contracts.py",
    "src/avm/modeling/preprocessing.py",
    "src/avm/modeling/historical_t00.py",
    "src/avm/modeling/reference_features.py",
    "src/avm/modeling/splits.py",
    "src/avm/modeling/models.py",
    "src/avm/modeling/geo_features_v3.py",
    "src/avm/modeling/snapshot_features_v3.py",
    "src/avm/data/lineage.py",
    "tests/test_m0_no_reference_v1.py",
    "tests/test_m0_target_loader_v2.py",
    "tests/test_m0_noref_runner_v2.py",
    "tests/test_m0_preflight_v1.py",
    "tests/test_m0_preflight_v2.py",
    "scripts/run_data_v2_t00_baseline.py",
    "docs/research/m0_no_reference_v1_rationale_vi.md",
    "docs/research/m0_complementarity_analysis_contract_vi.md",
    str(ANCHOR).replace("\\", "/"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _runtime() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "joblib": joblib.__version__,
    }


def freeze(*, root: Path, output_dir: Path) -> dict[str, Any]:
    root = root.resolve()
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError("m0_v1_protocol_attempt_exists")

    checkpoint_path = root / CHECKPOINT
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint.get("status") != "ROOT_REVIEW_COMPLETE_RESEARCH_READY":
        raise ValueError("m0_v1_checkpoint_not_research_ready")
    current = checkpoint["current_control"]
    fit_manifest_path = root / current["fit_manifest"]["path"]
    if _sha256(fit_manifest_path) != current["fit_manifest"]["sha256"]:
        raise ValueError("m0_v1_fit_manifest_checkpoint_pin_mismatch")
    fit_manifest = json.loads(fit_manifest_path.read_text(encoding="utf-8"))
    geo_receipt_path = root / GEO_PARITY_RECEIPT
    geo_receipt_sha = _sha256(geo_receipt_path)
    geo_receipt = json.loads(geo_receipt_path.read_text(encoding="utf-8"))
    if (
        geo_receipt.get("status") != "PASS"
        or geo_receipt.get("feature_pipeline_parity") != "YES"
        or geo_receipt.get("base34_full_mapping_parity") != "PASS"
        or geo_receipt.get("cohort_manifest_sha256")
        != current["cohort_manifest"]["sha256"]
        or geo_receipt.get("development_rows_sha256")
        != current["development_rows"]["sha256"]
    ):
        raise ValueError("m0_v1_geo_parity_receipt_not_bound_pass")
    if fit_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE":
        raise ValueError("m0_v1_baseline_fit_manifest_not_complete")
    anchor = load_anchor(root / ANCHOR, repo_root=root)
    base_contract = feature_contract(anchor.payload)
    contract = m0_feature_contract_v1(base_contract)
    source_pins: dict[str, str] = {}
    for relative in SOURCES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"m0_v1_source_missing:{relative}")
        source_pins[relative] = _sha256(path)

    output_dir.mkdir(parents=True)
    protocol_path = output_dir / "m0_noref_protocol_v2.json"
    snapshot_rel_dir = Path(str(output_dir.relative_to(root))) / "source_snapshot_v2"
    protocol: dict[str, Any] = {
        "schema_version": "avm.round2-extension.m0-noref-protocol.v2",
        "protocol_id": f"data_v2_m0_no_reference_{output_dir.name}",
        "status": "FROZEN_PRE_FIT",
        "purpose": (
            "Five-fold OOF M0 sensitivity run on the exact current T00 cohort, "
            "using saved baseline raw matrices and excluding all target-derived "
            "reference/comparable raw slots."
        ),
        "cohort_version": "data_v2_quality_flag_exclusion_v1",
        "row_count": 8035,
        "fold_ids": [0, 1, 2, 3, 4],
        "cohort_manifest_sha256": current["cohort_manifest"]["sha256"],
        "development_rows_sha256": current["development_rows"]["sha256"],
        "fold_assignments_sha256": current["fold_assignments"]["sha256"],
        "fit_manifest_sha256": current["fit_manifest"]["sha256"],
        "geo_parity_receipt_path": str(GEO_PARITY_RECEIPT).replace("\\", "/"),
        "geo_parity_receipt_sha256": geo_receipt_sha,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "control_pins": {key: item["sha256"] for key, item in current.items()},
        "baseline_scope_state_pins": {
            str(item["scope_state_path"]): item["scope_state_sha256"]
            for item in fit_manifest["folds"]
        },
        "baseline_raw34_matrix_hashes": {
            str(item["fold_id"]): {
                "fit": item["fit_raw_matrix_sha256"],
                "query": item["query_raw_matrix_sha256"],
            }
            for item in fit_manifest["folds"]
        },
        "raw_input_feature_count": len(base_contract.logical_order),
        "m0_raw_feature_count": len(contract.logical_order),
        "m0_excluded_raw_features": list(M0_EXCLUDED_RAW_FEATURES_V1),
        "m0_raw_logical_order": list(contract.logical_order),
        "retained_project_support_field": "project_cluster_count_log1p",
        "project_support_policy": (
            "Use the saved baseline covariate column; do not reconstruct or use "
            "price/target. Project identity/count remains a covariate."
        ),
        "project_support_static_lineage": {
            "source": "src/avm/modeling/features/contracts.py::build_historical_matrix",
            "derivation": (
                "Count unique property_cluster_id values per project_id from "
                "fit_rows, then log1p; no asking_price_vnd, reference, or target "
                "field is read in this derivation."
            ),
            "M0_behavior": (
                "Retain the saved project_cluster_count_log1p column; do not "
                "recompute it."
            ),
        },
        "retained_feature_source_trace": {
            "area_bed_bath_city_district": (
                "Target-free row covariates in build_historical_matrix."
            ),
            "project_identity_and_support": (
                "project_id plus fit-scope property_cluster_id support only."
            ),
            "geo_numeric": (
                "Saved DEV T00 matrix values from `_geo_values`; GEO source and "
                "materialization are pinned by the PASS parity receipt and the "
                "pinned geo_features_v3 implementation."
            ),
            "locked_listing_fields": (
                "The seven locked T00 listing fields remain UNKNOWN under the "
                "pinned historical adapter."
            ),
            "target_derived_fields": (
                "All four reference/price-derived raw fields are removed; no "
                "comparable field is constructed."
            ),
        },
        "matrix_policy": (
            "Select the 30 retained columns from each saved T00 raw34 scope state; "
            "never rebuild historical matrices or reference features."
        ),
        "fit_query_isolation": (
            "Reuse exact five saved outer scopes. Fit target parser decodes "
            "asking_price_vnd only for fit observation IDs; query targets, "
            "validation/test records, and raw text are not decoded. Fit/query "
            "listing and property-cluster disjointness is checked."
        ),
        "preprocessing_policy": (
            "Historical T00 numeric median imputation, StandardScaler, all "
            "numeric missing indicators, district_missing passthrough, "
            "categorical UNKNOWN imputation, OneHotEncoder handle_unknown=ignore; "
            "M0 has 19 numeric fields, district_missing index 19, and categorical "
            "fields 20–29."
        ),
        "estimator_policy": (
            "Same T00 LightGBM configuration from the corrected T00 anchor and "
            "log(asking_price_vnd) target; five outer folds; pipeline serialized "
            "then exact replay checked; no candidate metrics/scoring in runner."
        ),
        "target_transform": "natural_log_asking_price_vnd",
        "baseline_model_params": fit_manifest["folds"][0]["model_params"],
        "fit_authorization_required": True,
        "target_loader_policy": (
            "Lexically find top-level observation_id while skipping all values; "
            "only after whitelist membership decode top-level asking_price_vnd. "
            "Arbitrary key order supported; duplicates and malformed/trailing "
            "content fail closed."
        ),
        "required_root_fit_authorization": "AUTHORIZED_M0_FIVE_FOLD_OOF",
        "required_paired_decision_selection": "M0",
        "runtime": _runtime(),
        "source_pins": source_pins,
        "source_snapshot_receipt_path": str(
            snapshot_rel_dir / "source_snapshot_receipt.json"
        ).replace("\\", "/"),
        "no_fit_preflight_output_path": str(
            (output_dir.relative_to(root) / "preflight_attempt_001").as_posix()
        ),
        "candidate_output_path": str(
            (output_dir.relative_to(root) / "candidate_attempt_001").as_posix()
        ),
        "prohibited": [
            "changing cohort membership or historical fold assignments",
            (
                "rebuilding or reading target-derived reference/comparable fields "
                "after M0 projection"
            ),
            "decoding query/heldout target fields or heldout text",
            (
                "fitting without reviewer and explicit root authorization after "
                "paired comparable decision selects M0"
            ),
            "candidate validation/test predictions or metrics",
        ],
    }
    protocol_path.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    snapshot_dir = root / snapshot_rel_dir
    files = []
    for relative, expected in source_pins.items():
        source = root / relative
        copy = snapshot_dir / Path(relative)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, copy)
        files.append(
            {
                "path": relative,
                "sha256": expected,
                "snapshot_path": str(copy.relative_to(root)).replace("\\", "/"),
            }
        )
    receipt = {
        "schema_version": "avm.round2-extension.source-snapshot.v1",
        "status": "PASS",
        "protocol_sha256": _sha256(protocol_path),
        "files": files,
    }
    receipt_path = snapshot_dir / "source_snapshot_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "protocol_path": str(protocol_path.relative_to(root)),
        "protocol_sha256": _sha256(protocol_path),
        "snapshot_receipt_path": str(receipt_path.relative_to(root)),
        "snapshot_receipt_sha256": _sha256(receipt_path),
        "source_pin_count": len(source_pins),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(root=args.root, output_dir=args.output_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
