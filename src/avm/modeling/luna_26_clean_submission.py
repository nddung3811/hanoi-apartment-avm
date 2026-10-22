# ruff: noqa: E501

"""TASK26: build a curated, reproducible clean submission v2 index.

The builder is read-only with respect to all source artifacts.  It verifies
explicit pins, copies only small pipeline/config/contract/evidence artifacts
into a new run, and never retrains a model or reads test targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TASK_ID = "TASK26_clean_submission_v2"
RUN_ID = "run_20261010T233000Z_luna"
ROOT = Path(__file__).resolve().parents[3]
FOLD_SHA256 = "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"

V1_FILES = {
    "mentor_submission/avm_research_v1/config/baseline.json": "f08e36e84261a643339356c5ff7821cff4821b1975c785099ae353efeabdd8d7",
    "mentor_submission/avm_research_v1/data/contracts/historical_feature_contract.json": "f0821999348e62c626139080ae6c2177c181e30ebaf12a75cee14d6601683886",
    "mentor_submission/avm_research_v1/data/contracts/outer_folds.json": FOLD_SHA256,
    "mentor_submission/avm_research_v1/data/contracts/partitions.json": "88faca9dee6af36d5e0e9b1f0be7e3a25c4103096a5ac07dd70d1c9af89ffd8c",
    "mentor_submission/avm_research_v1/reproduce_baseline.py": "691408f2c49f4eca6d46a410fa08abafdf4b0f56a9574aff25ee41c680b331c0",
    "mentor_submission/avm_research_v1/docs/pipeline.txt": "6fcbec628fef217677e4e5c162ae779a3193634b9d0fc2b2ab4b6064a2e51612",
}

PIPELINE_FILES = {
    "src/avm/data/luna_20_dataset_version.py": "f9bca6e82541fb43958cb25a87b791bd793586213bc0dc0d7061ede98248d5c6",
    "src/avm/modeling/luna_21_recovered_f2.py": "1e4f9bafe7f6a52f8ee37b6fc84c5ac4bca21916f767e21ec51f36ef6f4f1b69",
    "src/avm/modeling/luna_21_reference_plane.py": "c0e6e38fb7b69e22f869130db5fcf3fb40563d3456be7d4ab921510b9e753b83",
    "src/avm/modeling/luna_22_error_pattern_analysis.py": "fb5a9671e214231f3eb7426c51438f2e277087ccfb88c186e4e36022be580404",
    "src/avm/modeling/feature_f1.py": "948a3619206c205877e8149a0e415c6956f442433d27e713d416125a6002bb93",
    "src/avm/modeling/feature_f1_adapter.py": "2b7bc4b88415bc785ecf57c5eeb4829df4237af5c6c8d2239de0e919472b07c8",
    "src/avm/modeling/feature_f1_modeling.py": "6677aab55de40354533d6e7562b5a12b5c1552d7a42f35b3af90394c1ef1e3c8",
    "scripts/run_luna_20_dataset_version.py": "1a0d73393abcf5d003dc7bc8da57b6b8ae3f35080c6a58c1c349c750d665faf9",
    "scripts/run_luna_21_recovered_f2.py": "8ec0f29d05ad780f6c7d727bab7c6785e93bc25b84cc3df50df6beb824f90a6f",
    "scripts/run_luna_21_reference_plane.py": "271bebdced8df8268f28d54fb1503d7cadba7142bee4c7bab4211e0ff8f2b875",
    "scripts/run_luna_15_limited_tuning.py": "35545c7547102bf4971187a075f792bcd7eae7f557a82496ae348b9cd7bad7c9",
}

DRIFTED_PIPELINE_CODE = {
    "scripts/run_luna_22_error_pattern_analysis.py": "1a7f48e1c9876e7b2ff91a1fd8d91249217d7efec0ee24642520bfea76b072d3",
}

RUN_PINS = {
    "TASK_05b_contract": {
        "path": "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z",
        "manifest_sha256": "509c8556a102bbdfa7f36850f6da251d6ea6cbc9958f37d71377cf6b085a0e05",
        "outputs": [
            "checks.json",
            "feature_contract.json",
            "fold_manifest.json",
            "input_validation.json",
            "model_contract.json",
            "preprocessing_contract.json",
            "strategy_registry.json",
            "summary.json",
        ],
    },
    "06c_full_F2": {
        "path": "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5",
        "manifest_sha256": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
        "outputs": [
            "adoption_decisions.json",
            "baseline_reproduction.json",
            "checks.json",
            "feature_contract.json",
            "fold_manifest.json",
            "leaderboard.csv",
            "summary.json",
            "validation_leaderboard.csv",
        ],
    },
    "16b_district_reconciliation": {
        "path": "reports/avm/coordination_v115/luna_delivery/16b_district_reconciliation/run_20261009T211500Z_reconcile",
        "manifest_sha256": "a24ee5758d7861862bfd5bf807a19cbd94a00e06438779ebe8f920b8b5a59b8d",
        "handoff_sha256": "868d311cda2f8e4aab30a84937b82f60efdb51eabac400f27caa823d86b5f1ec",
        "outputs": [],
    },
    "18_source_linked": {
        "path": "reports/avm/coordination_v115/luna_delivery/18_source_linked_project_identity/run_20261009T203000Z_luna",
        "manifest_sha256": "3c43d1c2b074b809d153a9e3c01d9a3d38aae93620dfa1841e4622ec80df70dc",
        "handoff_sha256": "03f8996dc6088a1fcad78da93fec7007850482d455a64367e646189db2859cfc",
        "outputs": [
            "candidate_project_overlay_train.json",
            "decisions_118.json",
            "summary.json",
        ],
    },
    "19_remaining_project": {
        "path": "reports/avm/coordination_v115/luna_delivery/TASK19_remaining_project_recovery/run_20261010T001500Z_luna",
        "manifest_sha256": "14d1f2094c8864d1db30c9399b4599fcf4697ac44df3f747116671b0f354034b",
        "handoff_sha256": "b25a0ef74b21492ab7eb2d0073c2ac6ac8ef3acd60c279754e115a66800f7e4a",
        "outputs": [
            "coverage.json",
            "decisions_126.json",
            "search_log.json",
            "summary.json",
        ],
    },
    "20_recovered_dataset": {
        "path": "reports/avm/coordination_v115/luna_delivery/20_recovered_dataset_version/run_task20_task19_merge_v3",
        "manifest_sha256": "dd0da5e70c57f202ccc43596240b56f6fd0d23f5ff52a3ca14a79e9fbace9c87",
        "handoff_sha256": "18d2670f3ba27477d2b90a564955e78d38026afbb618f0a63170084a3cd8630d",
        "outputs": [
            "changelog.json",
            "corrections.json",
            "counts.json",
            "feature_dictionary.json",
            "field_lineage.json",
            "parent_contract.json",
            "policy_change.json",
            "project_identity_review.json",
            "summary.json",
            "unresolved_queue.json",
        ],
    },
    "21_project_plus_district": {
        "path": "reports/avm/coordination_v115/luna_delivery/TASK21_recovered_F2_evaluation/run_20261010T_project_plus_district_v20_r3",
        "manifest_sha256": "8cd499fca310f3dbd93b4bc06c7971d200851964adda46826d747fa37f3f929c",
        "handoff_sha256": "2a6c7e4414560e545dd2e54f8eefbd8d22f5442ba554a0b3844bf48de7a8c65e",
        "outputs": [
            "counts.json",
            "feature_consumption.json",
            "metrics.json",
            "paired_cluster_bootstrap.json",
            "parity.json",
            "reference_isolation_audit.json",
            "slices.json",
            "summary.json",
        ],
    },
    "22_error_pattern": {
        "path": "reports/avm/coordination_v115/luna_delivery/22_error_pattern_analysis/run_20261010T220000Z_recovery_gap_retry4",
        "manifest_sha256": "d15d64f700494eefbbbcd012c8762f8d48e23908514753e26ec12981bb5c2bd0",
        "outputs": [
            "checks.json",
            "input_lock.json",
            "metrics/oof_metrics.json",
            "metrics/validation_metrics.json",
            "summary.json",
        ],
    },
    "15_metrics_refresh": {
        "path": "reports/avm/coordination_v115/luna_delivery/15_full_F2_limited_tuning/run_20261009Tmetrics_refresh_equal_cluster_v2",
        "manifest_sha256": "c0846d40a13c7753449cea826d121824fd5431e56a5ce749d15042bbb9de9464",
        "handoff_sha256": "f218e36fb26a20bb5d000e52444db1dc57ec9cf5dec9ffb0c97bae0abb79fa07",
        "outputs": [
            "metrics_comparison.json",
            "paired_cluster_bootstrap.json",
            "slices.json",
            "summary.json",
        ],
    },
}

EDA_MANIFEST = (
    "reports/avm/coordination_v115/eda_core_v4/run_20261006T085744Z/manifest.json"
)
EDA_MANIFEST_SHA256 = "0005ab27081d49f2c857676090bc8726bb389e700323b867e85da32dc4bebff3"
EDA_SUMMARY = (
    "reports/avm/coordination_v115/eda_core_v4/run_20261006T085744Z/eda_summary.json"
)
EDA_SUMMARY_SHA256 = "ec551a37579f581b0439358083894f8dab2b1cbca7f5fce2d74412764a5d3b84"
EDA_CHARTS = [
    (
        "01_train_b_price_by_city.png",
        "d90a57c3a09b730a32e30642fdd2be15080ed152219ee23bfc2320602e094b92",
    ),
    (
        "02_train_b_price_per_sqm_by_city.png",
        "eaec1edd388bcfa96a883d5dd454ea0417a17185d4802ac40051693ecda0583c",
    ),
    (
        "03_train_b_price_by_city_district.png",
        "b9827928e3a186b68d5c05cc7877ad7764022fa02193cad8b51d23e47595ed20",
    ),
    (
        "04_train_b_covariates.png",
        "6c78d7b9a233990dc145cd80615cf5fdd6698761e40bb4f8a88288a46b651d1f",
    ),
    (
        "05_b_city_share_by_partition.png",
        "5e74d01c059414ae8dca0834cee01c242a381c5579c25137bfec84da0a82b3bc",
    ),
    (
        "06_missingness_city_partition.png",
        "561e20757f19a22b748b063365b7a10dd49f132dcacc0c2e5fae3b713d3fa638",
    ),
    (
        "07_covariate_drift_by_partition.png",
        "8aeef7fd8ed66b5aa80400bb9a7ecf93c597aa3541b306f38cb48c017fe0a0cf",
    ),
    (
        "08_project_support_and_candidate_quality.png",
        "738e7bb25b9dd8d58c4aaf18719c5500f827d768df6e1669230dfd5f4fcef561",
    ),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_load(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        object_pairs_hook=_unique_object,
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def normalize(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, dict):
        return {normalize(key): normalize(item) for key, item in value.items()}
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(
            normalize(value),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def pin(path: Path, expected: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA256 mismatch: {path}: expected {expected}, observed {actual}"
        )
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": actual,
        "bytes": path.stat().st_size,
    }


def resolve_ref(path_value: str, run_dir: Path) -> Path:
    candidate = Path(path_value.replace("\\", "/"))
    if candidate.is_absolute():
        return candidate
    if candidate.parts and candidate.parts[0] in {
        "reports",
        "data",
        "src",
        "scripts",
        "mentor_submission",
        "docs",
    }:
        return ROOT / candidate
    return run_dir / candidate


def output_entries(
    manifest: dict[str, Any], run_dir: Path
) -> dict[str, tuple[Path, str]]:
    outputs = manifest.get("outputs", {})
    entries: dict[str, tuple[Path, str]] = {}
    if isinstance(outputs, dict):
        for key, value in outputs.items():
            if isinstance(value, str):
                entries[key.replace("\\", "/")] = (run_dir / key, value)
            elif isinstance(value, dict) and value.get("sha256"):
                path_value = value.get("path", key)
                entries[key.replace("\\", "/")] = (
                    resolve_ref(str(path_value), run_dir),
                    value["sha256"],
                )
    elif isinstance(outputs, list):
        for item in outputs:
            if not isinstance(item, dict) or not item.get("path"):
                continue
            key = str(item["path"]).replace("\\", "/")
            entries[key] = (resolve_ref(key, run_dir), item["sha256"])
            entries[Path(key).name] = entries[key]
    return entries


def verify_run(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    run_dir = ROOT / spec["path"]
    manifest_path = run_dir / "manifest.json"
    manifest_pin = pin(manifest_path, spec["manifest_sha256"])
    manifest = strict_load(manifest_path)
    entries = output_entries(manifest, run_dir)
    verified_outputs: dict[str, dict[str, Any]] = {}
    for output_name in spec["outputs"]:
        key = output_name.replace("\\", "/")
        entry = entries.get(key) or entries.get(Path(key).name)
        if entry is None:
            raise RuntimeError(f"{name} manifest lacks output {output_name}")
        path, expected = entry
        item = pin(path, expected)
        if path.suffix.lower() == ".pyc" or "__pycache__" in path.parts:
            raise RuntimeError(f"cache artifact selected: {path}")
        verified_outputs[key] = item
    handoff_pin = None
    handoff_path = run_dir / "handoff.json"
    if spec.get("handoff_sha256"):
        handoff_pin = pin(handoff_path, spec["handoff_sha256"])
        strict_load(handoff_path)
    return {
        "task_id": manifest.get("task_id"),
        "run_id": manifest.get("run_id"),
        "status": manifest.get("status"),
        "manifest": manifest_pin,
        "handoff": handoff_pin,
        "outputs": verified_outputs,
    }


def copy_pinned(source: Path, expected: str, destination: Path) -> dict[str, Any]:
    source_pin = pin(source, expected)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    output_pin = pin(destination, expected)
    return {"source": source_pin, "bundle": output_pin}


def main(root: Path = ROOT) -> Path:
    global ROOT
    ROOT = root.resolve()
    run_dir = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {run_dir}")

    docs = {
        "docs/CURRENT_STATUS.md": "74c12ae9790d2cbb908a5b31d1d1ec8fc3b78b3e950d7d016a040fdd7e587ae7",
        "docs/PLAN.md": "123b6188cbfc187d4d7ce2cf1676fb51783775ebc78a1da6a597d877bf2051a1",
        "docs/architecture/model_feature_contract.md": "c1d6a3f9c1620bd40a70efae5f54f9af729b1646af2421c161ae784305ed97e6",
    }
    pinned_inputs: dict[str, Any] = {
        "docs": [pin(ROOT / p, h) for p, h in docs.items()]
    }
    v1_submission = ROOT / "mentor_submission/avm_research_v1/submission_manifest.json"
    pinned_inputs["sealed_v1"] = {
        "submission_manifest": pin(
            v1_submission,
            "aa907b6e3a504c8fec277bba5b7c0fbc88c16f5cee1dccb47d1cdf1f4d084adc",
        ),
        "baseline_manifest": pin(
            ROOT / "mentor_submission/avm_research_v1/baseline_manifest.json",
            "6be34bbc8c9c88516c618937048fb2397d8f3881af2061a4b3660c9c85447bac",
        ),
        "sealed_unchanged": True,
    }
    pipeline_code = {p: pin(ROOT / p, h) for p, h in PIPELINE_FILES.items()}
    pinned_inputs["pipeline_code"] = pipeline_code
    drift_snapshots = {}
    for source_str, historical_sha in DRIFTED_PIPELINE_CODE.items():
        source = ROOT / source_str
        current_sha = sha256_file(source)
        if current_sha == historical_sha:
            raise RuntimeError(f"Expected explicit code drift was not observed: {source}")
        drift_snapshots[source_str] = {
            "historical_run_code_sha256": historical_sha,
            "current_source_sha256": current_sha,
            "status": "DRIFTED_CURRENT_SOURCE_SNAPSHOTTED_NOT_USED_TO_REVALIDATE_HISTORICAL_METRICS",
        }
    pinned_inputs["code_drift_snapshots"] = drift_snapshots
    run_records = {name: verify_run(name, spec) for name, spec in RUN_PINS.items()}
    pinned_inputs["completed_runs"] = run_records
    eda_manifest_pin = pin(ROOT / EDA_MANIFEST, EDA_MANIFEST_SHA256)
    eda_summary_pin = pin(ROOT / EDA_SUMMARY, EDA_SUMMARY_SHA256)
    eda_summary = strict_load(ROOT / EDA_SUMMARY)
    chart_pins = [
        pin(
            ROOT
            / "reports/avm/coordination_v115/eda_core_v4/run_20261006T085744Z"
            / name,
            digest,
        )
        for name, digest in EDA_CHARTS
    ]
    pinned_inputs["eda_core_v4"] = {
        "manifest": eda_manifest_pin,
        "summary": eda_summary_pin,
        "charts": chart_pins,
    }

    run_dir.mkdir(parents=True)
    bundle_dir = run_dir / "clean_submission_v2"
    bundle_dir.mkdir()
    copied: list[dict[str, Any]] = []
    for source_str, expected in V1_FILES.items():
        source = ROOT / source_str
        destination = (
            bundle_dir
            / "sealed_v1_contracts"
            / Path(source_str).relative_to("mentor_submission/avm_research_v1")
        )
        copied.append(copy_pinned(source, expected, destination))
    for source_str, expected in PIPELINE_FILES.items():
        source = ROOT / source_str
        destination = bundle_dir / "pipeline" / source_str
        copied.append(copy_pinned(source, expected, destination))
    for source_str, drift in drift_snapshots.items():
        source = ROOT / source_str
        copied.append(
            copy_pinned(
                source,
                drift["current_source_sha256"],
                bundle_dir / "pipeline_drift_snapshot" / source_str,
            )
        )
    copied.append(
        copy_pinned(
            ROOT / EDA_SUMMARY,
            EDA_SUMMARY_SHA256,
            bundle_dir / "evidence/eda_core_v4/eda_summary.json",
        )
    )
    for source_pin in chart_pins:
        source = ROOT / source_pin["path"]
        copied.append(
            copy_pinned(
                source,
                source_pin["sha256"],
                bundle_dir / "evidence/eda_core_v4/charts" / source.name,
            )
        )

    evidence_sources = {
        "task20_summary": "20_recovered_dataset",
        "task21_metrics": "21_project_plus_district",
        "task22_oof_metrics": "22_error_pattern",
        "task22_validation_metrics": "22_error_pattern",
        "task15_metrics": "15_metrics_refresh",
        "task06c_summary": "06c_full_F2",
        "task05b_summary": "TASK_05b_contract",
    }
    evidence_paths = {
        "task20_summary": "summary.json",
        "task21_metrics": "metrics.json",
        "task22_oof_metrics": "metrics/oof_metrics.json",
        "task22_validation_metrics": "metrics/validation_metrics.json",
        "task15_metrics": "metrics_comparison.json",
        "task06c_summary": "summary.json",
        "task05b_summary": "summary.json",
    }
    evidence_payloads: dict[str, Any] = {}
    for label, run_name in evidence_sources.items():
        run_spec = RUN_PINS[run_name]
        source = ROOT / run_spec["path"] / evidence_paths[label]
        expected = run_records[run_name]["outputs"][evidence_paths[label]]["sha256"]
        copied.append(
            copy_pinned(
                source, expected, bundle_dir / "evidence/experiments" / f"{label}.json"
            )
        )
        evidence_payloads[label] = strict_load(source)

    experiment_registry = {
        "schema_version": "task26.experiment_registry.v1",
        "selection_policy": "explicit_named_completed_runs_only_no_mtime_selection",
        "runs": [
            {
                "name": name,
                "task_id": rec["task_id"],
                "run_id": rec["run_id"],
                "status": rec["status"],
                "manifest": rec["manifest"],
                "handoff": rec["handoff"],
                "verified_outputs": rec["outputs"],
            }
            for name, rec in run_records.items()
        ],
        "metrics25": {
            "status": "pending",
            "reason": "No TASK25 metrics handoff was read or supplied; no placeholder values created.",
        },
        "test_policy": {
            "test_targets_read_by_task26": False,
            "test_predictions_created_by_task26": False,
            "test_role": "historical diagnostic only after separate TASK25 freeze",
        },
    }
    write_json(bundle_dir / "experiment_registry.json", experiment_registry)

    pipeline_spec = {
        "schema_version": "task26.pipeline_spec.v2",
        "version": "clean_submission_v2",
        "stages": [
            {
                "stage": "source",
                "status": "pinned_reference",
                "artifacts": [
                    "sealed_v1_contracts/docs/pipeline.txt",
                    "sealed_v1_contracts/config/baseline.json",
                    "sealed_v1_contracts/data/contracts/partitions.json",
                ],
            },
            {
                "stage": "cleaning",
                "status": "completed_candidate_lineage",
                "artifacts": [
                    "TASK20 manifest/summary/corrections/field_lineage",
                    "no raw or frozen overwrite",
                ],
            },
            {
                "stage": "corrections",
                "status": "candidate_not_official",
                "artifacts": [
                    "TASK18 source-linked identity",
                    "TASK19 remaining-project search/audit",
                    "TASK16b district reconciliation",
                ],
            },
            {
                "stage": "clustering",
                "status": "preserved",
                "contract": "property_cluster_id unchanged; 3921 train clusters",
            },
            {
                "stage": "cohort_folds",
                "status": "pinned",
                "train_rows": 4072,
                "validation_rows": 949,
                "validation_clusters": 905,
                "fold_manifest_sha256": FOLD_SHA256,
                "outer_fold_ids_rebuilt": False,
            },
            {
                "stage": "fold_safe_features_preprocess",
                "status": "contracted",
                "rules": [
                    "fit pool only",
                    "inner OOF reference",
                    "query cluster and same-listing revisions excluded",
                    "support/rare/encoding fit inside fold",
                ],
            },
            {
                "stage": "model",
                "status": "diagnostic_artifacts_reused",
                "anchor": "U0 full-F2",
                "official_model_changed": False,
            },
            {
                "stage": "evaluation",
                "status": "train_validation_only_for_task26",
                "metrics25": "pending",
                "test_target_read": False,
            },
        ],
    }
    write_json(bundle_dir / "pipeline_spec.json", pipeline_spec)

    negative_results = {
        "schema_version": "task26.negative_results.v1",
        "data_quality_and_accuracy_separate": True,
        "quality_changes": {
            "task20": {
                "train": 4072,
                "validation": 949,
                "project_identity_changes": 130,
                "district_legacy_candidate_changes": 130,
                "test_rows_loaded": 0,
                "official_adoption": False,
            },
            "task18": {"source_linked_train_rows": 118, "official_adoption": False},
            "task19": {"audited_lane_b126": 126, "official_adoption": False},
            "task16b": {
                "accepted_for_candidate_review_train": 108,
                "accepted_for_candidate_review_validation": 22,
                "official_adoption": False,
            },
        },
        "accuracy_diagnostics": {
            "task06c": evidence_payloads["task06c_summary"].get(
                "adoption_decisions", []
            ),
            "task21_vs_u0_gate": evidence_payloads["task21_metrics"]
            .get("vs_u0", {})
            .get("gate"),
            "task21_vs_project_only_gate": evidence_payloads["task21_metrics"]
            .get("vs_project_only", {})
            .get("gate"),
            "task22_conclusion": evidence_payloads["task22_oof_metrics"].get(
                "contrasts", {}
            ),
            "task22_reference_plane": "unavailable_in_pinned_input_lock; no causal historical explanation",
            "task15_interpretation": evidence_payloads["task15_metrics"].get(
                "metric_definitions"
            ),
        },
        "conclusion": "No accuracy gain is adopted. Candidate corrections and district/project changes remain data-quality/research artifacts until a separately frozen evaluation and explicit review.",
    }
    write_json(bundle_dir / "negative_results.json", negative_results)

    eda_status = {
        "schema_version": "task26.eda_registry.v1",
        "eda24": {
            "status": "pending_input",
            "reason": "No explicit TASK24 handoff.json/manifest.json exists at the pinned coordination paths inspected; no EDA24 metrics or claims fabricated.",
        },
        "prior_completed": {
            "task04_core": {
                "status": "completed_diagnostic",
                "manifest": eda_manifest_pin,
                "summary": eda_summary_pin,
                "target_scope": eda_summary.get("target_scope"),
                "findings_count": len(eda_summary.get("findings", [])),
                "charts": chart_pins,
            }
        },
    }
    write_json(bundle_dir / "eda_registry.json", eda_status)

    commands = (
        "\n".join(
            [
                "# TASK26 clean submission v2: commands are recorded, not executed by the packager.",
                "cd mentor_submission/avm_research_v1",
                "python reproduce_baseline.py --output runs/task26_u0_reproduction",
                "cd ../..",
                "python -B scripts/run_luna_20_dataset_version.py --run-id <new_run_id> --handoff18 <pinned> --handoff18-sha256 03f8996dc6088a1fcad78da93fec7007850482d455a64367e646189db2859cfc --handoff19 <pinned> --handoff19-sha256 b25a0ef74b21492ab7eb2d0073c2ac6ac8ef3acd60c279754e115a66800f7e4a --handoff16b <pinned> --handoff16b-sha256 868d311cda2f8e4aab30a84937b82f60efdb51eabac400f27caa823d86b5f1ec --parent-dataset <pinned_u0_observations> --parent-sha256 f8e9475fdaffa865590df5105e4e46b30e6d1296697407fe9594163622b38a04",
                "python -B scripts/run_luna_21_recovered_f2.py --run-id <new_run_id> --dataset-version20-path <pinned> --dataset-version20-sha256 a47216d074f29879003a1042072f239df6f366e2d643cd980d85e2181f7ae5a1 --dataset-version20-manifest <pinned> --dataset-version20-manifest-sha256 dd0da5e70c57f202ccc43596240b56f6fd0d23f5ff52a3ca14a79e9fbace9c87 --dataset-version20-handoff <pinned> --dataset-version20-handoff-sha256 18d2670f3ba27477d2b90a564955e78d38026afbb618f0a63170084a3cd8630d",
                "python -B scripts/run_luna_21_reference_plane.py --run-id <new_reference_run_id>",
                "python -B scripts/run_luna_22_error_pattern_analysis.py  # requires a new explicit output run; not executed by TASK26",
                "python -B scripts/run_luna_26_clean_submission.py",
            ]
        )
        + "\n"
    )
    (bundle_dir / "reproduction_commands.txt").write_text(
        commands, encoding="utf-8", newline="\n"
    )

    bundle_files = []
    for path in sorted(bundle_dir.rglob("*")):
        if (
            not path.is_file()
            or path.suffix.lower() == ".pyc"
            or "__pycache__" in path.parts
        ):
            continue
        bundle_files.append(
            {
                "path": path.relative_to(run_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    submission_manifest = {
        "schema_version": "clean_submission_v2.manifest.v1",
        "name": "clean_submission_v2",
        "status": "CURATED_REPRODUCTION_BUNDLE_NOT_OFFICIAL_MODEL",
        "sealed_v1_preserved": True,
        "contains_raw": False,
        "contains_frozen_u0_copy": False,
        "contains_test_targets": False,
        "contains_test_predictions": False,
        "files": bundle_files,
        "source_pins": pinned_inputs,
        "eda24_status": "pending_input",
        "metrics25_status": "pending",
    }
    write_json(bundle_dir / "submission_manifest_v2.json", submission_manifest)
    bundle_files.append(
        {
            "path": (bundle_dir / "submission_manifest_v2.json")
            .relative_to(run_dir)
            .as_posix(),
            "bytes": (bundle_dir / "submission_manifest_v2.json").stat().st_size,
            "sha256": sha256_file(bundle_dir / "submission_manifest_v2.json"),
        }
    )

    checks = {
        "schema_version": "task26.checks.v1",
        "status": "pass",
        "input_manifest_hashes_verified": True,
        "input_selected_output_hashes_verified": True,
        "pipeline_code_hashes_verified": True,
        "v1_sealed_unchanged": True,
        "fold_manifest_sha256": FOLD_SHA256,
        "partition_contract": {
            "train": 4072,
            "validation": 949,
            "validation_clusters": 905,
            "exact_outer_fold_ids_preserved": True,
        },
        "task24_eda": "pending_input_no_placeholder",
        "task25_metrics": "pending_no_test_target_read",
        "bundle_manifest_created": True,
        "bundle_manifest_pycache_excluded": all(
            "__pycache__" not in x["path"] and not x["path"].endswith(".pyc")
            for x in bundle_files
        ),
        "official_model_changed": False,
        "model_retrained": False,
        "test_targets_read": False,
        "test_predictions_created": False,
        "not_run": [
            "full_test_suite",
            "task25_test_evaluation",
            "model_retraining",
            "deployment",
        ],
    }
    write_json(run_dir / "checks.json", checks)
    summary = {
        "schema_version": "task26.summary.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "CURATED_SUBMISSION_V2_READY_FOR_REVIEW",
        "official_model_changed": False,
        "model_retrained": False,
        "counts": {
            "train": 4072,
            "train_clusters": 3921,
            "validation": 949,
            "validation_clusters": 905,
        },
        "bundle": {
            "path": (bundle_dir.relative_to(ROOT)).as_posix(),
            "files": len(bundle_files),
        },
        "eda24": "pending_input",
        "metrics25": "pending",
        "test_policy": "Task26 did not read test targets or create test predictions; historical test artifacts are not copied.",
        "quality_vs_accuracy": "separated; no candidate accuracy gain adopted",
        "execution": {
            "command": "python -B scripts/run_luna_26_clean_submission.py",
            "python": sys.version,
            "platform": platform.platform(),
        },
    }
    write_json(run_dir / "summary.json", summary)
    limitations = (
        "TASK26 tạo bundle tham chiếu có chọn lọc, không phải release/model official và không train lại. "
        "EDA24 và metrics25 chưa có handoff/metrics hợp lệ nên giữ pending; không tạo placeholder. "
        "Test targets/predictions không được đọc hoặc sao chép.\n"
    )
    (run_dir / "limitations.txt").write_text(
        limitations, encoding="utf-8", newline="\n"
    )

    output_items = []
    for path in sorted(run_dir.rglob("*")):
        if (
            not path.is_file()
            or path.name in {"manifest.json", "handoff.json"}
            or path.suffix.lower() == ".pyc"
            or "__pycache__" in path.parts
        ):
            continue
        output_items.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": "task26.manifest.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "CURATED_SUBMISSION_V2_READY_FOR_REVIEW",
        "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "code_hashes": {
            "module": pin(
                ROOT / "src/avm/modeling/luna_26_clean_submission.py",
                sha256_file(ROOT / "src/avm/modeling/luna_26_clean_submission.py"),
            ),
            "runner": pin(
                ROOT / "scripts/run_luna_26_clean_submission.py",
                sha256_file(ROOT / "scripts/run_luna_26_clean_submission.py"),
            ),
        },
        "input_hashes": pinned_inputs,
        "outputs": output_items,
        "execution": {
            "command": "python -B scripts/run_luna_26_clean_submission.py",
            "python": sys.version,
            "platform": platform.platform(),
        },
        "policies": {
            "test_targets_loaded": False,
            "test_predictions_created": False,
            "official_model_changed": False,
            "v1_modified": False,
            "latest_mtime_selection": False,
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    manifest_sha = sha256_file(run_dir / "manifest.json")
    handoff = {
        "schema_version": "task26.handoff.v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "CURATED_SUBMISSION_V2_READY_FOR_REVIEW",
        "manifest_path": (run_dir / "manifest.json").relative_to(ROOT).as_posix(),
        "manifest_sha256": manifest_sha,
        "bundle_manifest_path": (bundle_dir / "submission_manifest_v2.json")
        .relative_to(ROOT)
        .as_posix(),
        "official_model_changed": False,
        "metrics25": "pending",
        "eda24": "pending_input",
    }
    write_json(run_dir / "handoff.json", handoff)
    return run_dir


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = main(args.root)
    print(
        json.dumps({"run_dir": result.as_posix(), "status": "ok"}, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
