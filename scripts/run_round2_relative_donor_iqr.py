"""R2 C1 preflight and gated train-only OOF run for relative donor IQR."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.data.lineage import load_anchor, verify_anchor
from avm.diagnostics.phase2d_data import TARGET_FIELD_ALIASES, load_training_labels
from avm.experiments.round2_relative_donor_iqr import (
    FEATURE_NAME,
    RelativeIQRScope,
    build_relative_iqr_scope,
)
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import historical_matrix_hash
from avm.modeling.models import build_historical_pipeline
from avm.modeling.preprocessing import (
    build_historical_preprocessor,
    fit_transform_scope,
)
from avm.modeling.splits import load_split_manifest

RUN_REL = Path(
    "reports/avm/autonomous_research_round2/run_20261012/branch_C/c1_relative_donor_iqr"
)
PROTOCOL_REL = Path("configs/protocols/round2_c1_relative_donor_iqr_v2.toml")
R1_PREFLIGHT = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/house_orientation/"
    "preflight_attempt_004/preflight_evidence.json"
)
R1_SNAPSHOT = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/recovery/house_recovery_v5/"
    "source_snapshot_v6/snapshot_manifest.json"
)
R1_RELEASE = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/release/release_manifest_v2.json"
)
PHASE2B = Path("reports/avm/phase2_research_basis/run_20261011/oof")
PHASE2B_REFERENCE = Path("reports/avm/phase2_research_basis/run_20261011/2b_reference")
R2_PLANNING = Path("reports/avm/autonomous_research_round2/run_20261012/planning")
T00_CONTROL_CACHE = Path(
    "reports/avm/autonomous_research_round2/run_20261012/branch_C/"
    "c1_relative_donor_iqr/source_cache_v2/t00_control_train_covariates.jsonl"
)
T00_CONTROL_CACHE_MANIFEST = T00_CONTROL_CACHE.with_name("cache_manifest.json")
CONTAMINATED_R1_CACHE = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/house_orientation/"
    "preflight_attempt_004/candidate_train_covariates.jsonl"
)
ABORTED_PREFLIGHT_003 = RUN_REL / "preflight_attempt_003/failure_record.json"
R2_0_EVIDENCE = Path(
    "reports/avm/autonomous_research_round2/run_20261012/r2_0/r2_0_evidence.json"
)
R2_0_SOURCE_VALIDATION = Path(
    "reports/avm/autonomous_research_round2/run_20261012/r2_0/"
    "r2_0_current_source_validation_v4.json"
)
R1_REGISTRY_SHA256 = "91a2f402f868bf625464ae74401f0427537cc3d70382f83d27068484f4c92e38"
R1_RELEASE_SHA256 = "9e0d5251508f2748440d245f4cfe18f347515bc0ac6aeaa03c7d3c1bfecef929"
R2_0_SHA256 = "e6e710f17d72b72c0096dbe9599199d9f0f1ee62a55bb99fc74d105318fb1742"
CONTROL_OOF_SHA256 = "b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58"
CONTROL_AUDIT_SHA256 = (
    "82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e"
)
CONTROL_MANIFEST_SHA256 = (
    "bbf87e9a9644290e0d68dc90f0ef547413a0a11c41e328e3bf41d4cfd98b829e"
)
TRAIN_IDS_SHA256 = "ef5d6ac912c3f6d51d57bfd72c9fd94a712859404efbdcf734373131250fd7a3"
FOLD_MANIFEST_SHA256 = (
    "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
)

R2_OWNED_FILES = (
    PROTOCOL_REL.as_posix(),
    R2_0_EVIDENCE.as_posix(),
    "reports/avm/autonomous_research_round2/run_20261012/branch_A/"
    "c1_relative_donor_iqr/research_rationale_record_v2.json",
    "reports/avm/autonomous_research_round2/run_20261012/planning/"
    "c1_relative_donor_iqr_rationale_v3.json",
    "reports/avm/autonomous_research_round2/run_20261012/planning/"
    "relative_donor_iqr_correlation_v1.json",
    "src/avm/experiments/round2_relative_donor_iqr.py",
    "src/avm/diagnostics/phase3b_relative_iqr_analysis.py",
    "scripts/run_round2_relative_donor_iqr.py",
    "scripts/analyze_round2_relative_donor_iqr.py",
    "tests/test_round2_relative_donor_iqr.py",
    "tests/test_round2_runner_gates.py",
    "tests/test_phase3b_relative_iqr_analysis.py",
    "scripts/build_round2_t00_covariate_cache.py",
    R2_0_SOURCE_VALIDATION.as_posix(),
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_ids_sha256(values: set[str] | list[str]) -> str:
    payload = json.dumps(sorted(map(str, values)), separators=(",", ":"))
    return _sha256_bytes(payload.encode("utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> Any:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"r2_duplicate_json_key:{key}")
            result[key] = value
        return result

    return json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def _runtime_environment(root: Path) -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    packages = {
        name: importlib.metadata.version(name)
        for name in (
            "numpy",
            "joblib",
            "scipy",
            "scikit-learn",
            "lightgbm",
            "pandas",
            "pytest",
            "ruff",
        )
    }
    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "git_revision": revision,
        "working_tree_dirty": dirty,
    }


def _source_paths(root: Path) -> list[str]:
    snapshot = _read_json(root / R1_SNAPSHOT)
    paths = set(snapshot["runtime_code_paths"]) | set(snapshot["test_paths"])
    paths.update(R2_OWNED_FILES)
    return sorted(paths)


def capture_source_snapshot(root: Path) -> dict[str, Any]:
    destination = root / RUN_REL / "source_snapshot_v2"
    if destination.exists():
        raise FileExistsError("r2_source_snapshot_already_exists")
    r1_snapshot = _read_json(root / R1_SNAPSHOT)
    files = []
    for relative in _source_paths(root):
        source = (root / Path(relative)).resolve()
        if not source.is_relative_to(root.resolve()) or not source.is_file():
            raise ValueError(f"r2_snapshot_source_invalid:{relative}")
        expected_r1 = {
            item["source_path"]: item["sha256"] for item in r1_snapshot["files"]
        }.get(relative)
        if expected_r1 is not None and _sha256_file(source) != expected_r1:
            raise ValueError(f"r2_r1_snapshot_source_changed:{relative}")
        snapshot_path = destination / "files" / Path(relative)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, snapshot_path)
        digest = _sha256_file(source)
        if _sha256_file(snapshot_path) != digest:
            raise ValueError(f"r2_snapshot_copy_hash_mismatch:{relative}")
        files.append(
            {
                "source_path": relative,
                "sha256": digest,
                "size_bytes": source.stat().st_size,
                "snapshot_path": snapshot_path.relative_to(root).as_posix(),
                "snapshot_sha256": _sha256_file(snapshot_path),
            }
        )
    manifest = {
        "schema_version": "avm.autonomous-research.round2-source-snapshot.v1",
        "captured_at_local": "2026-10-12 Asia/Saigon",
        "status": "IMMUTABLE_PREFIT_SOURCE_SNAPSHOT",
        "source_revision": r1_snapshot["source_revision"],
        "working_tree_dirty": True,
        "r1_snapshot_path": R1_SNAPSHOT.as_posix(),
        "r1_snapshot_sha256": _sha256_file(root / R1_SNAPSHOT),
        "file_count": len(files),
        "runtime_code_paths": [
            path
            for path in _source_paths(root)
            if path.startswith("src/") or path.startswith("scripts/")
        ],
        "test_paths": [
            path for path in _source_paths(root) if path.startswith("tests/")
        ],
        "files": files,
        "runtime_environment": _runtime_environment(root),
        "warning": (
            "This is a new R2 snapshot; it does not restore or claim the "
            "unavailable historical executed source bytes."
        ),
    }
    _write_json(destination / "snapshot_manifest.json", manifest)
    manifest["manifest_sha256"] = _sha256_file(destination / "snapshot_manifest.json")
    _write_json(destination / "snapshot_receipt.json", manifest)
    return manifest


def _verify_snapshot(root: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = _read_json(manifest_path)
    for item in manifest["files"]:
        live = root / Path(item["source_path"])
        saved = root / Path(item["snapshot_path"])
        if (
            _sha256_file(live) != item["sha256"]
            or _sha256_file(saved) != item["snapshot_sha256"]
            or item["sha256"] != item["snapshot_sha256"]
        ):
            raise ValueError(f"r2_source_snapshot_pin_mismatch:{item['source_path']}")
    if _runtime_environment(root) != manifest["runtime_environment"]:
        raise ValueError("r2_runtime_environment_changed_since_snapshot")
    return manifest


def _assert_anchor_metadata_verified(anchor: Any, verification: Any) -> None:
    if (
        verification.anchor_id != anchor.anchor_id
        or not verification.checked
        or verification.verification_status in {"failed", "unverified"}
    ):
        raise ValueError("r2_corrected_anchor_metadata_verification_failed")


def _base_pins(root: Path) -> dict[str, str]:
    r1_evidence_path = root / R1_PREFLIGHT
    r1_evidence = _read_json(r1_evidence_path)
    if r1_evidence.get("status") != "PASS" or r1_evidence.get("fit_count") != 0:
        raise ValueError("r1_control_prefit_evidence_not_passed")
    if _sha256_file(root / R1_RELEASE) != R1_RELEASE_SHA256:
        raise ValueError("r1_release_manifest_hash_mismatch")
    release = _read_json(root / R1_RELEASE)
    if release["experiment_registry"]["sha256"] != R1_REGISTRY_SHA256:
        raise ValueError("r1_registry_pin_mismatch")
    if _sha256_file(root / R2_0_EVIDENCE) != R2_0_SHA256:
        raise ValueError("r2_0_evidence_hash_mismatch")

    pins = dict(r1_evidence["complete_input_pins"])
    summary_path = PHASE2B_REFERENCE / "donor_reliability_summary.json"
    audit_path = PHASE2B_REFERENCE / "oof_reference_audit.jsonl"
    donor_rows_path = PHASE2B_REFERENCE / "oof_donor_reliability.jsonl"
    rationale_path = R2_PLANNING / "c1_relative_donor_iqr_rationale_v3.json"
    correlation_path = R2_PLANNING / "relative_donor_iqr_correlation_v1.json"
    protocol = tomllib.loads((root / PROTOCOL_REL).read_text(encoding="utf-8"))
    _validate_cache_lineage(root, protocol)
    pins.update(
        {
            R1_PREFLIGHT.as_posix(): _sha256_file(r1_evidence_path),
            R1_SNAPSHOT.as_posix(): _sha256_file(root / R1_SNAPSHOT),
            R1_RELEASE.as_posix(): R1_RELEASE_SHA256,
            R2_0_EVIDENCE.as_posix(): R2_0_SHA256,
            (
                "reports/avm/phase3a_field_recovery/run_20261012/release/"
                "experiment_registry_v2.json"
            ): R1_REGISTRY_SHA256,
            (
                "reports/avm/phase3a_field_recovery/run_20261012/release/"
                "provisional_model_contract_v2.json"
            ): release["provisional_contract"]["sha256"],
            PROTOCOL_REL.as_posix(): _sha256_file(root / PROTOCOL_REL),
            T00_CONTROL_CACHE.as_posix(): _sha256_file(root / T00_CONTROL_CACHE),
            T00_CONTROL_CACHE_MANIFEST.as_posix(): _sha256_file(
                root / T00_CONTROL_CACHE_MANIFEST
            ),
            CONTAMINATED_R1_CACHE.as_posix(): (
                "e0c7c56a87492e674b8d0839585f7d4f100fdcfc2503e4186b46f578928ca4e7"
            ),
            ABORTED_PREFLIGHT_003.as_posix(): _sha256_file(
                root / ABORTED_PREFLIGHT_003
            ),
            summary_path.as_posix(): _sha256_file(root / summary_path),
            audit_path.as_posix(): _sha256_file(root / audit_path),
            donor_rows_path.as_posix(): (
                "85afe3e09486da20e26fa6b2aed5f17accc1de7e5f64087bf4e1c6521297e1dd"
            ),
            (PHASE2B / "oof_predictions.jsonl").as_posix(): CONTROL_OOF_SHA256,
            (PHASE2B / "fold_audit.json").as_posix(): CONTROL_AUDIT_SHA256,
            (PHASE2B / "manifest.json").as_posix(): CONTROL_MANIFEST_SHA256,
            (PHASE2B / "fold_states.joblib").as_posix(): (
                "4c1ddd89d492aa2f31f831f800b73f9e8e1d27e3da0a159e58c5d2eb261091ee"
            ),
            rationale_path.as_posix(): (
                "e5facfd673117940ac45e27b2d6316c74ed442453323bbc595805ee4f3392f85"
            ),
            correlation_path.as_posix(): (
                "2bb19b9bb6d46f4b057be72b15ab4efc0edba61990290a64bfbdd5fa863e4ee0"
            ),
        }
    )
    for relative in R2_OWNED_FILES:
        path = root / Path(relative)
        pins[relative] = _sha256_file(path)
    for relative, expected in pins.items():
        path = (root / Path(relative)).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"r2_input_pin_path_invalid:{relative}")
        if _sha256_file(path) != expected:
            raise ValueError(f"r2_input_pin_changed:{relative}")
    return pins


def _validate_cache_lineage(root: Path, protocol: dict[str, Any]) -> None:
    source_cache = protocol.get("source_cache", {})
    if (
        source_cache.get("path") != T00_CONTROL_CACHE.as_posix()
        or source_cache.get("sha256") != _sha256_file(root / T00_CONTROL_CACHE)
        or source_cache.get("manifest_path")
        != T00_CONTROL_CACHE_MANIFEST.as_posix()
        or source_cache.get("manifest_sha256")
        != _sha256_file(root / T00_CONTROL_CACHE_MANIFEST)
        or source_cache.get("train_ids_sha256") != TRAIN_IDS_SHA256
    ):
        raise ValueError("r2_t00_control_cache_protocol_pin_mismatch")
    superseded = protocol.get("superseded_attempt", {})
    if (
        superseded.get("failure_record_path") != ABORTED_PREFLIGHT_003.as_posix()
        or superseded.get("failure_record_sha256")
        != _sha256_file(root / ABORTED_PREFLIGHT_003)
    ):
        raise ValueError("r2_contaminated_cache_attempt_lineage_mismatch")
    validation = protocol.get("r2_0_validation", {})
    if (
        validation.get("path") != R2_0_SOURCE_VALIDATION.as_posix()
        or validation.get("sha256")
        != _sha256_file(root / R2_0_SOURCE_VALIDATION)
    ):
        raise ValueError("r2_current_source_validation_pin_mismatch")


def _load_control(
    root: Path,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    oof_path = root / PHASE2B / "oof_predictions.jsonl"
    audit_path = root / PHASE2B / "fold_audit.json"
    oof_rows = _read_jsonl(oof_path)
    audit = _read_json(audit_path)
    control_by_id = {str(row["observation_id"]): row for row in oof_rows}
    if len(control_by_id) != 4072:
        raise ValueError("r2_control_oof_row_count_mismatch")
    return audit, {int(item["fold"]): item for item in audit["folds"]}, control_by_id


def _load_train_cache(root: Path) -> dict[str, dict[str, Any]]:
    rows = _read_jsonl(root / T00_CONTROL_CACHE)
    by_id = {str(row.get("observation_id")): row for row in rows}
    if len(by_id) != 4072 or any(
        any(key in row for key in TARGET_FIELD_ALIASES) for row in rows
    ):
        raise ValueError("r2_train_cache_invalid_or_targeted")
    if any(row.get("partition") != "train" for row in rows):
        raise ValueError("r2_train_cache_partition_invalid")
    return by_id


def _scope_for_fold(
    root: Path,
    fit_ids: list[str],
    query_ids: list[str],
    rows_by_id: dict[str, dict[str, Any]],
    labels: dict[str, float],
    base_contract: Any,
) -> RelativeIQRScope:
    fit_rows = []
    for observation_id in fit_ids:
        row = dict(rows_by_id[observation_id])
        row["asking_price_vnd"] = float(labels[observation_id])
        fit_rows.append(row)
    query_rows = [
        _without_targets(rows_by_id[observation_id]) for observation_id in query_ids
    ]
    return build_relative_iqr_scope(fit_rows, query_rows, base_contract)


def _without_targets(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for key in TARGET_FIELD_ALIASES:
        result.pop(key, None)
    return result


def _base_projection(matrix: Any, base_width: int, feature_index: int) -> np.ndarray:
    if matrix.shape[1] != base_width + 1:
        raise ValueError("r2_candidate_matrix_width_not_base_plus_one")
    if feature_index < 0 or feature_index >= matrix.shape[1]:
        raise ValueError("r2_candidate_feature_index_out_of_bounds")
    return np.concatenate(
        [matrix[:, :feature_index], matrix[:, feature_index + 1 :]], axis=1
    )


def _assert_base_encoded_parity(
    candidate_matrix: Any,
    candidate_names: list[str],
    base_matrix: Any,
    base_names: list[str],
    *,
    numeric_index: int,
) -> dict[str, Any]:
    """Prove candidate preprocessing changes only the inserted numeric value/flag."""
    value_name = f"numeric__x{numeric_index}"
    missing_name = f"numeric_missing__missingindicator_x{numeric_index}"
    removed = {value_name, missing_name}
    if len(candidate_names) != len(set(candidate_names)) or len(base_names) != len(
        set(base_names)
    ):
        raise ValueError("r2_encoded_feature_names_not_unique")
    if not removed.issubset(candidate_names):
        raise ValueError("r2_candidate_encoded_feature_set_changed")
    if len(candidate_names) != len(base_names) + 2:
        raise ValueError("r2_candidate_encoded_width_not_base_plus_two")
    candidate_by_name: dict[str, int] = {}
    for index, name in enumerate(candidate_names):
        if name in removed:
            continue
        semantic_name = name
        if name.startswith("district_missing__x"):
            prefix, raw_index = name.rsplit("x", 1)
            semantic_name = f"{prefix}x{int(raw_index) - 1}"
        elif name.startswith("categorical__x"):
            prefix, suffix = name.split("__x", 1)
            raw_index, category = suffix.split("_", 1)
            semantic_name = f"{prefix}__x{int(raw_index) - 1}_{category}"
        if semantic_name in candidate_by_name:
            raise ValueError("r2_candidate_encoded_semantic_name_collision")
        candidate_by_name[semantic_name] = index
    projected_names = [
        semantic_name
        for semantic_name, _ in sorted(
            candidate_by_name.items(), key=lambda item: item[1]
        )
    ]
    if projected_names != base_names:
        raise ValueError("r2_candidate_encoded_base_order_changed")
    candidate_array = np.asarray(candidate_matrix)
    base_array = np.asarray(base_matrix)
    if (
        candidate_array.ndim != 2
        or base_array.ndim != 2
        or candidate_array.shape[0] != base_array.shape[0]
        or candidate_array.shape[1] != len(candidate_names)
        or base_array.shape[1] != len(base_names)
    ):
        raise ValueError("r2_candidate_encoded_projection_shape_mismatch")
    projection = candidate_array[:, [candidate_by_name[name] for name in base_names]]
    if historical_matrix_hash(projection) != historical_matrix_hash(base_array):
        raise ValueError("r2_candidate_encoded_base_values_changed")
    return {
        "base_encoded_projection_sha256": historical_matrix_hash(projection),
        "candidate_encoded_projection_sha256": historical_matrix_hash(base_array),
        "base_encoded_names_sha256": _sha256_bytes(
            json.dumps(base_names, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ),
        "candidate_encoded_width": len(candidate_names),
        "base_encoded_width": len(base_names),
        "removed_candidate_encoded_names": sorted(removed),
    }


def _feature_usage_record(
    feature_names: list[str],
    *,
    numeric_index: int,
    split_importance: Any,
    gain_importance: Any,
) -> dict[str, Any]:
    encoded_name = f"numeric__x{numeric_index}"
    if feature_names.count(encoded_name) != 1:
        raise ValueError("r2_candidate_encoded_feature_name_mismatch")
    index = feature_names.index(encoded_name)
    if len(split_importance) != len(feature_names) or len(gain_importance) != len(
        feature_names
    ):
        raise ValueError("r2_feature_importance_width_mismatch")
    gain = float(gain_importance[index])
    if not math.isfinite(gain):
        raise ValueError("r2_candidate_gain_importance_nonfinite")
    return {
        "candidate_encoded_feature_name": encoded_name,
        "candidate_encoded_feature_index": index,
        "candidate_split_count": int(split_importance[index]),
        "candidate_gain_importance": gain,
    }


def preflight(root: Path, snapshot_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError("r2_prefit_attempt_already_exists")
    snapshot = _verify_snapshot(root, snapshot_path)
    pins = _base_pins(root)
    anchor_path = root / "configs/anchors/corrected_t00_20261010.toml"
    anchor = load_anchor(anchor_path, repo_root=root)
    verification = verify_anchor(anchor, required_scope="metadata")
    _assert_anchor_metadata_verified(anchor, verification)
    labels = load_training_labels(root)
    if (
        labels.decoded_target_count != 4072
        or labels.observation_ids_sha256 != TRAIN_IDS_SHA256
        or labels.query_source_opened
    ):
        raise ValueError("r2_train_label_gate_failed")
    rows_by_id = _load_train_cache(root)
    if set(rows_by_id) != set(labels.labels):
        raise ValueError("r2_train_cache_label_id_mismatch")
    if set(rows_by_id) != set(_load_control(root)[2]):
        raise ValueError("r2_train_cache_control_id_mismatch")
    control_audit, control_folds, control_by_id = _load_control(root)
    split_path = anchor.path_for("splits", "fold_path")
    split = load_split_manifest(split_path, expected_sha256=FOLD_MANIFEST_SHA256)
    if len(split.payload["folds"]) != 5:
        raise ValueError("r2_outer_fold_count_mismatch")
    base_contract = feature_contract(anchor.payload)
    if len(base_contract.logical_order) != 34:
        raise ValueError("r2_base_logical_width_not_34")

    state_path = root / PHASE2B / "fold_states.joblib"
    states = joblib.load(state_path)
    fold_results = []
    query_feature_rows = []
    donor_audit_rows = []
    for spec in split.payload["folds"]:
        fold = int(spec["fold"])
        fit_ids = list(map(str, spec["fit_ids"]))
        query_ids = list(map(str, spec["oof_ids"]))
        locked = control_folds[fold]
        if (
            len(fit_ids) != int(locked["fit_observation_count"])
            or len(query_ids) != int(locked["query_observation_count"])
            or _canonical_ids_sha256(fit_ids) != locked["fit_observation_ids_sha256"]
            or _canonical_ids_sha256(query_ids)
            != locked["query_observation_ids_sha256"]
        ):
            raise ValueError(f"r2_outer_fold_ids_mismatch:{fold}")
        scope = _scope_for_fold(
            root, fit_ids, query_ids, rows_by_id, labels.labels, base_contract
        )
        candidate_fit_hash = historical_matrix_hash(scope.fit_bundle.matrix)
        candidate_query_hash = historical_matrix_hash(scope.query_bundle.matrix)
        fit_projection = _base_projection(
            scope.fit_bundle.matrix,
            len(base_contract.logical_order),
            len(base_contract.numeric_columns),
        )
        query_projection = _base_projection(
            scope.query_bundle.matrix,
            len(base_contract.logical_order),
            len(base_contract.numeric_columns),
        )
        if (
            historical_matrix_hash(fit_projection) != locked["fit_raw_matrix_sha256"]
            or historical_matrix_hash(query_projection)
            != locked["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"r2_34_base_slot_matrix_parity_failed:{fold}")
        state = states[str(fold)]
        if list(map(str, state["query_ids"])) != query_ids:
            raise ValueError(f"r2_saved_state_query_order_mismatch:{fold}")
        if (
            historical_matrix_hash(state["query_raw_matrix"])
            != locked["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"r2_saved_control_query_matrix_mismatch:{fold}")
        control_preprocessor = state["pipeline"].named_steps["preprocess"]
        encoded_fit = control_preprocessor.transform(fit_projection)
        encoded_query = control_preprocessor.transform(query_projection)
        encoded_names = list(map(str, control_preprocessor.get_feature_names_out()))
        encoded_names_sha256 = _sha256_bytes(
            json.dumps(
                encoded_names, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        )
        if (
            historical_matrix_hash(encoded_fit)
            != locked["fit_encoded_matrix_sha256"]
            or historical_matrix_hash(encoded_query)
            != locked["query_encoded_matrix_sha256"]
            or encoded_names_sha256 != locked["encoded_feature_names_sha256"]
        ):
            raise ValueError(f"r2_saved_control_encoded_matrix_mismatch:{fold}")
        candidate_preprocessor = build_historical_preprocessor(scope.contract)
        candidate_encoded_fit, candidate_encoded_query = fit_transform_scope(
            candidate_preprocessor,
            scope.fit_bundle.matrix,
            scope.query_bundle.matrix,
        )
        candidate_names = list(map(str, candidate_preprocessor.get_feature_names_out()))
        numeric_index = scope.contract.numeric_columns.index(FEATURE_NAME)
        candidate_fit_encoded_parity = _assert_base_encoded_parity(
            candidate_encoded_fit,
            candidate_names,
            encoded_fit,
            encoded_names,
            numeric_index=numeric_index,
        )
        candidate_query_encoded_parity = _assert_base_encoded_parity(
            candidate_encoded_query,
            candidate_names,
            encoded_query,
            encoded_names,
            numeric_index=numeric_index,
        )
        if (
            not np.isfinite(np.asarray(candidate_encoded_fit).astype(float)).all()
            or not np.isfinite(np.asarray(candidate_encoded_query).astype(float)).all()
        ):
            raise ValueError(f"r2_candidate_encoded_matrix_nonfinite:{fold}")
        replay = np.exp(state["pipeline"].predict(state["query_raw_matrix"]))
        replay_by_id = dict(zip(query_ids, map(float, replay), strict=True))
        max_replay_error = 0.0
        fit_audit_by_id = {str(row["observation_id"]): row for row in scope.fit_rows}
        query_audit_by_id = {
            str(row["observation_id"]): row for row in scope.query_rows
        }
        for observation_id in query_ids:
            control = control_by_id[observation_id]
            replay_error = abs(
                replay_by_id[observation_id] - float(control["prediction_vnd"])
            )
            max_replay_error = max(max_replay_error, replay_error)
            feature = query_audit_by_id[observation_id]
            if (
                feature["iqr_donor_cluster_ids_sha256"]
                != control["reference_donor_cluster_ids_sha256"]
                or feature["iqr_donor_count"] != control["allowed_donor_cluster_count"]
                or feature["iqr_selected_fallback_level"] != control["fallback_level"]
                or feature["iqr_reference_support_cluster_count"]
                != control["support_cluster_count"]
                or not math.isclose(
                    feature["iqr_median_ppsqm"],
                    control["reference_ppsqm"],
                    rel_tol=1e-12,
                    abs_tol=1e-8,
                )
            ):
                raise ValueError(
                    f"r2_query_selected_donor_parity_failed:{observation_id}"
                )
            common = {
                key: control[key]
                for key in (
                    "observation_id",
                    "property_cluster_id",
                    "fold",
                    "city",
                    "district",
                    "project_id",
                    "area_m2",
                    "bedrooms",
                    "reference_ppsqm",
                    "R_vnd",
                    "fallback_level",
                    "support_cluster_count",
                    "allowed_donor_cluster_count",
                    "reference_donor_cluster_ids_sha256",
                )
            }
            query_feature_rows.append(
                {
                    **common,
                    FEATURE_NAME: feature[FEATURE_NAME],
                    "candidate_feature_value_status": "preflight_query_covariate_only",
                }
            )
        for scope_name, rows in (
            ("outer_fit", fit_audit_by_id),
            ("outer_query", query_audit_by_id),
        ):
            for observation_id, row in rows.items():
                base = control_by_id.get(observation_id, {})
                donor_record = {
                    "observation_id": observation_id,
                    "property_cluster_id": row["property_cluster_id"],
                    "outer_fold": fold,
                    "scope": scope_name,
                    **{
                        key: row[key]
                        for key in (
                            FEATURE_NAME,
                            "iqr_donor_count",
                            "iqr_donor_observation_ids_sha256",
                            "iqr_donor_cluster_ids_sha256",
                            "iqr_selected_fallback_level",
                            "iqr_q25_ppsqm",
                            "iqr_q75_ppsqm",
                            "iqr_median_ppsqm",
                            "iqr_reference_ppsqm",
                            "iqr_reference_support_cluster_count",
                            "iqr_query_cluster_excluded",
                            "iqr_donor_overlap_count",
                        )
                    },
                    "outer_control_donor_cluster_hash": base.get(
                        "reference_donor_cluster_ids_sha256"
                    )
                    if scope_name == "outer_query"
                    else None,
                }
                donor_audit_rows.append(donor_record)
        fold_results.append(
            {
                "fold": fold,
                "fit_observation_count": len(fit_ids),
                "query_observation_count": len(query_ids),
                "fit_observation_ids_sha256": locked["fit_observation_ids_sha256"],
                "query_observation_ids_sha256": locked["query_observation_ids_sha256"],
                "fit_cluster_ids_sha256": locked["fit_cluster_ids_sha256"],
                "query_cluster_ids_sha256": locked["query_cluster_ids_sha256"],
                "fit_query_cluster_overlap_count": locked[
                    "fit_query_cluster_overlap_count"
                ],
                "max_reference_donor_overlap_count": locked[
                    "max_reference_donor_overlap_count"
                ],
                "query_clusters_excluded_from_model_preprocessor_reference": locked[
                    "query_clusters_excluded_from_model_preprocessor_reference"
                ],
                "control_fit_raw_matrix_sha256": locked["fit_raw_matrix_sha256"],
                "control_query_raw_matrix_sha256": locked["query_raw_matrix_sha256"],
                "candidate_fit_raw_matrix_sha256": candidate_fit_hash,
                "candidate_query_raw_matrix_sha256": candidate_query_hash,
                "fit_non_iqr_raw_projection_sha256": historical_matrix_hash(
                    fit_projection
                ),
                "query_non_iqr_raw_projection_sha256": historical_matrix_hash(
                    query_projection
                ),
                "fit_non_iqr_encoded_projection_sha256": historical_matrix_hash(
                    encoded_fit
                ),
                "query_non_iqr_encoded_projection_sha256": historical_matrix_hash(
                    encoded_query
                ),
                "encoded_feature_names_sha256": encoded_names_sha256,
                "encoded_width": int(encoded_fit.shape[1]),
                "candidate_fit_encoded_matrix_sha256": historical_matrix_hash(
                    candidate_encoded_fit
                ),
                "candidate_query_encoded_matrix_sha256": historical_matrix_hash(
                    candidate_encoded_query
                ),
                "candidate_encoded_feature_names_sha256": _sha256_bytes(
                    json.dumps(
                        candidate_names,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ),
                "candidate_fit_encoded_base_parity": candidate_fit_encoded_parity,
                "candidate_query_encoded_base_parity": candidate_query_encoded_parity,
                "candidate_encoded_width": int(candidate_encoded_fit.shape[1]),
                "inner_folds": scope.audit["inner_folds"],
                "inner_fit_query_cluster_overlap_count": sum(
                    item["fit_query_cluster_overlap_count"]
                    for item in scope.audit["inner_folds"]
                ),
                "query_donor_overlap_count": 0,
                "max_saved_control_replay_abs_error_vnd": max_replay_error,
                "candidate_raw_width": scope.fit_bundle.matrix.shape[1],
                "base_raw_width": 34,
                "candidate_preprocessor_fit": True,
                "candidate_estimator_fit": False,
            }
        )
    if len(query_feature_rows) != 4072 or len(donor_audit_rows) != 20360:
        raise ValueError("r2_relative_iqr_preflight_coverage_mismatch")

    output_dir.mkdir(parents=True, exist_ok=False)
    _write_jsonl(output_dir / "candidate_query_features.jsonl", query_feature_rows)
    _write_jsonl(output_dir / "nested_donor_iqr_audit.jsonl", donor_audit_rows)
    evidence = {
        "schema_version": "avm.autonomous-research.round2-c1-prefit-evidence.v1",
        "status": "PASS_PREFIT_ONLY_REVIEW_REQUIRED",
        "experiment_id": "R2-C1-relative-donor-iqr-v1",
        "candidate_estimator_fit_count": 0,
        "candidate_preprocessor_fit_count": len(fold_results),
        "r2_0_evidence_sha256": R2_0_SHA256,
        "source_snapshot_path": snapshot_path.relative_to(root).as_posix(),
        "source_snapshot_sha256": _sha256_file(snapshot_path),
        "protocol_path": PROTOCOL_REL.as_posix(),
        "protocol_sha256": _sha256_file(root / PROTOCOL_REL),
        "input_pins": pins,
        "runtime_environment": snapshot["runtime_environment"],
        "anchor_id": anchor.anchor_id,
        "anchor_verification_status": verification.verification_status,
        "anchor_claim_status": verification.claim_status,
        "anchor_metadata_checked_pin_count": len(verification.checked),
        "train_rows": labels.decoded_target_count,
        "train_ids_sha256": labels.observation_ids_sha256,
        "train_label_source_path": labels.source_path,
        "train_label_source_sha256": labels.source_sha256,
        "train_label_pointer_path": labels.pointer_path,
        "train_label_pointer_sha256": labels.pointer_sha256,
        "train_label_protocol_path": labels.protocol_path,
        "train_label_protocol_sha256": labels.protocol_sha256,
        "query_source_opened": labels.query_source_opened,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "query_target_keys_removed_before_reference": True,
        "phase2b_oof_path": (PHASE2B / "oof_predictions.jsonl").as_posix(),
        "phase2b_oof_sha256": CONTROL_OOF_SHA256,
        "phase2b_fold_audit_path": (PHASE2B / "fold_audit.json").as_posix(),
        "phase2b_fold_audit_sha256": CONTROL_AUDIT_SHA256,
        "phase2b_manifest_sha256": CONTROL_MANIFEST_SHA256,
        "query_features_path": (output_dir / "candidate_query_features.jsonl")
        .relative_to(root)
        .as_posix(),
        "query_features_sha256": _sha256_file(
            output_dir / "candidate_query_features.jsonl"
        ),
        "donor_audit_path": (output_dir / "nested_donor_iqr_audit.jsonl")
        .relative_to(root)
        .as_posix(),
        "donor_audit_sha256": _sha256_file(output_dir / "nested_donor_iqr_audit.jsonl"),
        "donor_audit_rows": len(donor_audit_rows),
        "query_feature_rows": len(query_feature_rows),
        "base_logical_slots": 34,
        "candidate_logical_slots": 35,
        "folds": fold_results,
        "all_candidate_control_replay_errors_zero": all(
            item["max_saved_control_replay_abs_error_vnd"] == 0.0
            for item in fold_results
        ),
        "all_34_base_raw_slots_equal": all(
            item["fit_non_iqr_raw_projection_sha256"]
            == item["control_fit_raw_matrix_sha256"]
            and item["query_non_iqr_raw_projection_sha256"]
            == item["control_query_raw_matrix_sha256"]
            for item in fold_results
        ),
        "fit_count": 0,
        "heldout_target_scope": (
            "validation/test unopened; outer train OOF query targets are absent "
            "from preflight feature rows"
        ),
    }
    if not evidence["all_candidate_control_replay_errors_zero"]:
        raise ValueError("r2_saved_control_replay_failed")
    if not evidence["all_34_base_raw_slots_equal"]:
        raise ValueError("r2_base_feature_projection_failed")
    _write_json(output_dir / "prefit_evidence.json", evidence)
    return evidence


def _verify_gate(path: Path, expected: dict[str, str]) -> None:
    gate = _read_json(path)
    if gate.get("status") != "PASS":
        raise ValueError("r2_reviewer_or_root_gate_not_pass")
    for key, value in expected.items():
        if gate.get(key) != value:
            raise ValueError(f"r2_gate_pin_mismatch:{key}")


def fit_candidate(
    root: Path,
    *,
    snapshot_path: Path,
    evidence_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError("r2_candidate_attempt_already_exists")
    snapshot = _verify_snapshot(root, snapshot_path)
    evidence = _read_json(evidence_path)
    if (
        evidence.get("status") != "PASS_PREFIT_ONLY_REVIEW_REQUIRED"
        or evidence.get("fit_count") != 0
        or evidence.get("candidate_estimator_fit_count") != 0
        or evidence.get("candidate_preprocessor_fit_count") != 5
        or len(evidence.get("folds", [])) != 5
    ):
        raise ValueError("r2_prefit_evidence_not_pass")
    evidence_sha = _sha256_file(evidence_path)
    expected_gate = {
        "prefit_evidence_sha256": evidence_sha,
        "source_snapshot_sha256": _sha256_file(snapshot_path),
        "protocol_sha256": _sha256_file(root / PROTOCOL_REL),
    }
    _verify_gate(reviewer_gate_path, expected_gate)
    _verify_gate(root_gate_path, expected_gate)
    pins = _base_pins(root)
    if pins != evidence["input_pins"]:
        raise ValueError("r2_inputs_changed_after_prefit")

    anchor = load_anchor(
        root / "configs/anchors/corrected_t00_20261010.toml", repo_root=root
    )
    labels = load_training_labels(root)
    if labels.observation_ids_sha256 != TRAIN_IDS_SHA256:
        raise ValueError("r2_train_ids_changed_before_fit")
    rows_by_id = _load_train_cache(root)
    control_audit, control_folds, control_by_id = _load_control(root)
    control_states = joblib.load(root / PHASE2B / "fold_states.joblib")
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"), expected_sha256=FOLD_MANIFEST_SHA256
    )
    base_contract = feature_contract(anchor.payload)
    preflight_folds = {int(item["fold"]): item for item in evidence["folds"]}
    output_dir.mkdir(parents=True, exist_ok=False)
    prediction_rows: list[dict[str, Any]] = []
    donor_audit_rows: list[dict[str, Any]] = []
    fold_records = []
    fitted_states: dict[str, Any] = {}
    fit_count = 0
    fit_seconds_total = 0.0
    for spec in split.payload["folds"]:
        fold = int(spec["fold"])
        # Enforce exact immutable inputs/runtime again immediately before each
        # estimator fit; no training starts if any pin moved.
        _verify_snapshot(root, snapshot_path)
        if _base_pins(root) != pins or _sha256_file(evidence_path) != evidence_sha:
            raise ValueError(f"r2_pins_changed_before_fold_fit:{fold}")
        _verify_gate(reviewer_gate_path, expected_gate)
        _verify_gate(root_gate_path, expected_gate)
        fit_ids, query_ids = (
            list(map(str, spec["fit_ids"])),
            list(map(str, spec["oof_ids"])),
        )
        scope = _scope_for_fold(
            root, fit_ids, query_ids, rows_by_id, labels.labels, base_contract
        )
        expected = preflight_folds[fold]
        if (
            historical_matrix_hash(scope.fit_bundle.matrix)
            != expected["candidate_fit_raw_matrix_sha256"]
            or historical_matrix_hash(scope.query_bundle.matrix)
            != expected["candidate_query_raw_matrix_sha256"]
        ):
            raise ValueError(f"r2_candidate_matrices_changed_after_prefit:{fold}")
        pipeline = build_historical_pipeline(scope.contract, anchor.payload)
        control_state = control_states[str(fold)]
        control_preprocessor = control_state["pipeline"].named_steps["preprocess"]
        fit_projection = _base_projection(
            scope.fit_bundle.matrix,
            len(base_contract.logical_order),
            len(base_contract.numeric_columns),
        )
        query_projection = _base_projection(
            scope.query_bundle.matrix,
            len(base_contract.logical_order),
            len(base_contract.numeric_columns),
        )
        if (
            historical_matrix_hash(fit_projection)
            != control_folds[fold]["fit_raw_matrix_sha256"]
            or historical_matrix_hash(query_projection)
            != control_folds[fold]["query_raw_matrix_sha256"]
            or historical_matrix_hash(control_state["query_raw_matrix"])
            != control_folds[fold]["query_raw_matrix_sha256"]
        ):
            raise ValueError(f"r2_base_raw_projection_changed_before_fit:{fold}")
        baseline_encoded_fit = control_preprocessor.transform(fit_projection)
        baseline_encoded_query = control_preprocessor.transform(query_projection)
        baseline_names = list(
            map(str, control_preprocessor.get_feature_names_out())
        )
        baseline_names_sha256 = _sha256_bytes(
            json.dumps(baseline_names, ensure_ascii=False, separators=(",", ":"))
            .encode("utf-8")
        )
        if (
            historical_matrix_hash(baseline_encoded_fit)
            != control_folds[fold]["fit_encoded_matrix_sha256"]
            or historical_matrix_hash(baseline_encoded_query)
            != control_folds[fold]["query_encoded_matrix_sha256"]
            or baseline_names_sha256
            != control_folds[fold]["encoded_feature_names_sha256"]
        ):
            raise ValueError(f"r2_saved_control_encoded_replay_changed:{fold}")
        encoded_fit, encoded_query = fit_transform_scope(
            pipeline.named_steps["preprocess"],
            scope.fit_bundle.matrix,
            scope.query_bundle.matrix,
        )
        candidate_names = list(
            map(
                str,
                pipeline.named_steps["preprocess"].get_feature_names_out(),
            )
        )
        numeric_index = scope.contract.numeric_columns.index(FEATURE_NAME)
        encoded_fit_projection = _assert_base_encoded_parity(
            encoded_fit,
            candidate_names,
            baseline_encoded_fit,
            baseline_names,
            numeric_index=numeric_index,
        )
        encoded_query_projection = _assert_base_encoded_parity(
            encoded_query,
            candidate_names,
            baseline_encoded_query,
            baseline_names,
            numeric_index=numeric_index,
        )
        if (
            not np.isfinite(np.asarray(encoded_fit).astype(float)).all()
            or not np.isfinite(np.asarray(encoded_query).astype(float)).all()
        ):
            raise ValueError(f"r2_encoded_matrix_nonfinite:{fold}")
        candidate_names_sha256 = _sha256_bytes(
            json.dumps(
                candidate_names, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
        )
        if (
            historical_matrix_hash(encoded_fit)
            != expected["candidate_fit_encoded_matrix_sha256"]
            or historical_matrix_hash(encoded_query)
            != expected["candidate_query_encoded_matrix_sha256"]
            or candidate_names_sha256
            != expected["candidate_encoded_feature_names_sha256"]
            or len(candidate_names) != expected["candidate_encoded_width"]
        ):
            raise ValueError(
                f"r2_candidate_encoded_matrices_changed_after_prefit:{fold}"
            )
        checkpoint = output_dir / "checkpoints" / f"fold_{fold}_fit_started.json"
        _write_json(
            checkpoint,
            {
                "fold": fold,
                "event": "R2_CANDIDATE_ESTIMATOR_FIT_STARTED",
                "attempted_fit_count": fit_count + 1,
                "completed_fit_count": fit_count,
                "prefit_evidence_sha256": evidence_sha,
            },
        )
        started = time.perf_counter()
        y_fit = np.log([float(row["asking_price_vnd"]) for row in scope.fit_rows])
        pipeline.named_steps["model"].fit(encoded_fit, y_fit)
        fit_seconds = time.perf_counter() - started
        fit_seconds_total += fit_seconds
        fit_count += 1
        prediction = np.exp(pipeline.named_steps["model"].predict(encoded_query))
        if not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError(f"r2_prediction_invalid:{fold}")
        names = [
            str(name)
            for name in pipeline.named_steps["preprocess"].get_feature_names_out()
        ]
        numeric_index = scope.contract.numeric_columns.index(FEATURE_NAME)
        booster = pipeline.named_steps["model"].booster_
        split_importance = booster.feature_importance(importance_type="split")
        gain_importance = booster.feature_importance(importance_type="gain")
        feature_usage = _feature_usage_record(
            names,
            numeric_index=numeric_index,
            split_importance=split_importance,
            gain_importance=gain_importance,
        )
        query_feature_by_id = {
            str(row["observation_id"]): row for row in scope.query_rows
        }
        fold_predictions = []
        for index, observation_id in enumerate(query_ids):
            control = control_by_id[observation_id]
            feature = query_feature_by_id[observation_id]
            if float(labels.labels[observation_id]) != float(control["target_vnd"]):
                raise ValueError(
                    f"r2_query_train_target_differs_from_control:{observation_id}"
                )
            if (
                feature["iqr_donor_cluster_ids_sha256"]
                != control["reference_donor_cluster_ids_sha256"]
            ):
                raise ValueError(
                    f"r2_query_donor_set_differs_from_control:{observation_id}"
                )
            row = {
                key: control[key]
                for key in (
                    "observation_id",
                    "property_cluster_id",
                    "fold",
                    "target_vnd",
                    "city",
                    "district",
                    "project_id",
                    "area_m2",
                    "bedrooms",
                    "reference_ppsqm",
                    "R_vnd",
                    "fallback_level",
                    "support_cluster_count",
                    "allowed_donor_cluster_count",
                    "reference_donor_cluster_ids_sha256",
                )
            }
            row["prediction_vnd"] = float(prediction[index])
            row["query_cluster_excluded"] = True
            row["donor_overlap_count"] = 0
            row[FEATURE_NAME] = float(feature[FEATURE_NAME])
            row["iqr_donor_count"] = int(feature["iqr_donor_count"])
            row["iqr_donor_cluster_ids_sha256"] = feature[
                "iqr_donor_cluster_ids_sha256"
            ]
            row["iqr_donor_observation_ids_sha256"] = feature[
                "iqr_donor_observation_ids_sha256"
            ]
            row["iqr_selected_fallback_level"] = feature["iqr_selected_fallback_level"]
            row["iqr_q25_ppsqm"] = feature["iqr_q25_ppsqm"]
            row["iqr_q75_ppsqm"] = feature["iqr_q75_ppsqm"]
            row["iqr_median_ppsqm"] = feature["iqr_median_ppsqm"]
            row["iqr_reference_ppsqm"] = feature["iqr_reference_ppsqm"]
            row["iqr_reference_support_cluster_count"] = feature[
                "iqr_reference_support_cluster_count"
            ]
            row["iqr_query_cluster_excluded"] = True
            row["iqr_donor_overlap_count"] = 0
            fold_predictions.append(row)
            prediction_rows.append(row)
        for row in (*scope.fit_rows, *scope.query_rows):
            donor_audit_rows.append(
                {
                    "observation_id": str(row["observation_id"]),
                    "property_cluster_id": str(row["property_cluster_id"]),
                    "outer_fold": fold,
                    "scope": "outer_fit" if row in scope.fit_rows else "outer_query",
                    **{
                        key: row[key]
                        for key in (
                            FEATURE_NAME,
                            "iqr_donor_count",
                            "iqr_donor_observation_ids_sha256",
                            "iqr_donor_cluster_ids_sha256",
                            "iqr_selected_fallback_level",
                            "iqr_q25_ppsqm",
                            "iqr_q75_ppsqm",
                            "iqr_median_ppsqm",
                            "iqr_reference_ppsqm",
                            "iqr_reference_support_cluster_count",
                            "iqr_query_cluster_excluded",
                            "iqr_donor_overlap_count",
                        )
                    },
                }
            )
        state_key = str(fold)
        fitted_states[state_key] = {
            "pipeline": pipeline,
            "query_raw_matrix": scope.query_bundle.matrix,
            "query_ids": query_ids,
            "encoded_feature_names": names,
            "encoded_feature_names_sha256": _sha256_bytes(
                json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode()
            ),
            "fit_raw_matrix_sha256": historical_matrix_hash(scope.fit_bundle.matrix),
            "query_raw_matrix_sha256": historical_matrix_hash(
                scope.query_bundle.matrix
            ),
            "fit_encoded_matrix_sha256": historical_matrix_hash(encoded_fit),
            "query_encoded_matrix_sha256": historical_matrix_hash(encoded_query),
        }
        _write_json(
            checkpoint,
            {
                "fold": fold,
                "event": "R2_CANDIDATE_ESTIMATOR_FIT_COMPLETED",
                "attempted_fit_count": fit_count,
                "completed_fit_count": fit_count,
                "fit_seconds": fit_seconds,
            },
        )
        fold_records.append(
            {
                "fold": fold,
                "fit_observation_count": len(fit_ids),
                "query_observation_count": len(query_ids),
                "fit_query_cluster_overlap_count": 0,
                "max_query_donor_overlap_count": 0,
                "fit_raw_matrix_sha256": historical_matrix_hash(
                    scope.fit_bundle.matrix
                ),
                "query_raw_matrix_sha256": historical_matrix_hash(
                    scope.query_bundle.matrix
                ),
                "fit_encoded_matrix_sha256": historical_matrix_hash(encoded_fit),
                "query_encoded_matrix_sha256": historical_matrix_hash(encoded_query),
                "candidate_fit_encoded_matrix_sha256": historical_matrix_hash(
                    encoded_fit
                ),
                "candidate_query_encoded_matrix_sha256": historical_matrix_hash(
                    encoded_query
                ),
                "encoded_feature_names_sha256": fitted_states[state_key][
                    "encoded_feature_names_sha256"
                ],
                "encoded_feature_count": len(names),
                "candidate_encoded_feature_names_sha256": candidate_names_sha256,
                "candidate_encoded_width": len(candidate_names),
                "base_encoded_projection_fit_sha256": encoded_fit_projection[
                    "base_encoded_projection_sha256"
                ],
                "base_encoded_projection_query_sha256": encoded_query_projection[
                    "base_encoded_projection_sha256"
                ],
                **feature_usage,
                "relative_iqr_encoded_feature_name": feature_usage[
                    "candidate_encoded_feature_name"
                ],
                "relative_iqr_encoded_feature_index": feature_usage[
                    "candidate_encoded_feature_index"
                ],
                "relative_iqr_split_count": feature_usage["candidate_split_count"],
                "relative_iqr_gain": feature_usage["candidate_gain_importance"],
                "fit_seconds": fit_seconds,
                "estimator_fit_completed": True,
                "saved_control_fit_matrix_sha256": control_folds[fold][
                    "fit_raw_matrix_sha256"
                ],
                "saved_control_query_matrix_sha256": control_folds[fold][
                    "query_raw_matrix_sha256"
                ],
            }
        )
    if fit_count != 5 or len(prediction_rows) != 4072:
        raise ValueError("r2_candidate_fit_or_prediction_coverage_mismatch")
    prediction_rows.sort(key=lambda row: row["observation_id"])
    donor_audit_rows.sort(
        key=lambda row: (row["outer_fold"], row["scope"], row["observation_id"])
    )
    _write_jsonl(output_dir / "candidate_oof_predictions.jsonl", prediction_rows)
    _write_jsonl(output_dir / "nested_donor_iqr_audit.jsonl", donor_audit_rows)
    joblib.dump(fitted_states, output_dir / "candidate_fold_states.joblib")
    audit = {
        "schema_version": "avm.r2-relative-donor-iqr-fold-audit.v1",
        "experiment_id": "R2-C1-relative-donor-iqr-v1",
        "fold_manifest_sha256": FOLD_MANIFEST_SHA256,
        "fit_count": fit_count,
        "train_rows": 4072,
        "train_ids_sha256": TRAIN_IDS_SHA256,
        "validation_targets_opened": False,
        "test_targets_opened": False,
        "query_source_opened": False,
        "folds": fold_records,
    }
    _write_json(output_dir / "fold_audit.json", audit)
    manifest = {
        "schema_version": "avm.r2-relative-donor-iqr-run-manifest.v1",
        "status": "CANDIDATE_TRAIN_OOF_COMPLETE_METRICS_PENDING_INDEPENDENT_ANALYSIS",
        "experiment_id": "R2-C1-relative-donor-iqr-v1",
        "prefit_evidence_path": evidence_path.relative_to(root).as_posix(),
        "prefit_evidence_sha256": evidence_sha,
        "reviewer_gate_path": reviewer_gate_path.relative_to(root).as_posix(),
        "reviewer_gate_sha256": _sha256_file(reviewer_gate_path),
        "root_gate_path": root_gate_path.relative_to(root).as_posix(),
        "root_gate_sha256": _sha256_file(root_gate_path),
        "source_snapshot_path": snapshot_path.relative_to(root).as_posix(),
        "source_snapshot_sha256": _sha256_file(snapshot_path),
        "protocol_path": PROTOCOL_REL.as_posix(),
        "protocol_sha256": _sha256_file(root / PROTOCOL_REL),
        "control_oof_path": (PHASE2B / "oof_predictions.jsonl").as_posix(),
        "control_oof_sha256": CONTROL_OOF_SHA256,
        "control_fold_audit_path": (PHASE2B / "fold_audit.json").as_posix(),
        "control_fold_audit_sha256": CONTROL_AUDIT_SHA256,
        "control_manifest_path": (PHASE2B / "manifest.json").as_posix(),
        "control_manifest_sha256": CONTROL_MANIFEST_SHA256,
        "candidate_oof_path": (output_dir / "candidate_oof_predictions.jsonl")
        .relative_to(root)
        .as_posix(),
        "candidate_oof_sha256": _sha256_file(
            output_dir / "candidate_oof_predictions.jsonl"
        ),
        "fold_audit_path": (output_dir / "fold_audit.json")
        .relative_to(root)
        .as_posix(),
        "fold_audit_sha256": _sha256_file(output_dir / "fold_audit.json"),
        "donor_audit_path": (output_dir / "nested_donor_iqr_audit.jsonl")
        .relative_to(root)
        .as_posix(),
        "donor_audit_sha256": _sha256_file(output_dir / "nested_donor_iqr_audit.jsonl"),
        "fold_states_path": (output_dir / "candidate_fold_states.joblib")
        .relative_to(root)
        .as_posix(),
        "fold_states_sha256": _sha256_file(output_dir / "candidate_fold_states.joblib"),
        "fit_count": fit_count,
        "train_rows": 4072,
        "prediction_rows": len(prediction_rows),
        "candidate_feature": FEATURE_NAME,
        "base_logical_slots": 34,
        "candidate_logical_slots": 35,
        "runtime_environment": snapshot["runtime_environment"],
        "total_estimator_fit_seconds": fit_seconds_total,
        "limitations": [
            "Only frozen train Group-OOF was evaluated; validation/test labels "
            "were not opened.",
            "No external future holdout was evaluated.",
        ],
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("snapshot", "preflight", "fit"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--reviewer-gate", type=Path)
    parser.add_argument("--root-gate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "snapshot":
        result = capture_source_snapshot(root)
    elif args.mode == "preflight":
        if args.snapshot is None or args.output is None:
            parser.error("preflight requires --snapshot and --output")
        result = preflight(root, args.snapshot, args.output)
    else:
        required = (
            args.snapshot,
            args.evidence,
            args.reviewer_gate,
            args.root_gate,
            args.output,
        )
        if any(value is None for value in required):
            parser.error(
                "fit requires snapshot/evidence/reviewer-gate/root-gate/output"
            )
        result = fit_candidate(
            root,
            snapshot_path=args.snapshot,
            evidence_path=args.evidence,
            reviewer_gate_path=args.reviewer_gate,
            root_gate_path=args.root_gate,
            output_dir=args.output,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
