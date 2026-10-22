"""TASK10 full-F2 reference-only and reference ablation diagnostics.

This research module reuses the pinned U0 predictions and the inherited 05b
outer folds. It never loads a test partition or changes the shared protocol.
"""

from __future__ import annotations

import csv
import hashlib
import html
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import shlex
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling import geo_features_v3, reference_features, snapshot_features_v3
from avm.modeling.snapshot_features_v3 import SnapshotFeatureStateV3, _feature_columns

TASK_ID = "TASK_10_reference_diagnostics"
BASELINE_REL = Path(
    "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/"
    "run_20261008T235959Z_retry5"
)
TASK_PACKAGE_REL = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261009_reference_wave"
)
PROTOCOL_REL = Path("reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z")
FOLD_REL = Path("reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z")
ADAPTED_REL = Path(
    "reports/avm/coordination_v115/feature_f1_integration/"
    "run_20261006T120231Z/adapted_modeling_view.json"
)
EXPORT_MAP_REL = Path(
    "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"
)
OUTPUT_ROOT = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID

PINNED = {
    "reference_wave_manifest": "bb4ca448301a86588e9623474d79903ecd2c2c1b9a32702024245b01c55756d4",
    "reference_wave_handoff": "60527ca1144712eddd462cc3807218a4af8ff14e0d38f0a56dea78bde1e0bc b3".replace(" ", ""),
    "results_available": "8425daf8053566229a8f5369988b5298bc66eb0c0011e0039d755c95e0345469",
    "task_prompt": "bd424efd05eb967030ebcd8a78208227de5baabebfd70f9756c9e39842805643",
    "baseline_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "train_oof_predictions": "9dac35d5e6340dc8df6146115ac2e02e6f6ddd81a2d91e5527bea652a73f223f",
    "validation_predictions": "9447e6a3ef7edec9f3c34408389ce0cbe1fb67460c7d39b782689d6066d4a80e",
    "protocol_manifest": "57e1adcee8c4c1e06e1097bf86aec0daab0e9b5b8be8f05f36d216ff9364e58a",
    "validation_leaderboard": "623cdd42e0cc53b5452978386067d0cfb95978b0785f5cade349cd31f42527e7",
    "adapted_modeling_view": "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    "geo_overlay": "e780410857226cb09e2f6919efd27b6c42a4e93cd55ee89571e1d132fb0b195f",
    "baseline_feature_contract": "f0821999348e62c626139080ae6c2177c181e30ebaf12a75cee14d6601683886",
    "mentor_manifest": None,
    "mentor_research_addendum": "3cb818d1363c605f54fd6276a0a2a0fe174da60f0af08706da482ab1c38aeb79",
    "mentor_oof_decomposition": "871e9f2ef49a7183304beb0f558c4c1ee28ab7ae3145ec9cf60820179ceffcb4",
    "task14_runner_helper": "639ef0ab922cc6e77c181410f7ae333d9b98e81c734b489d4607da6b0659a5e3",
    "task14_reference_helper": "1a671458ae52fab7be2fb6b30a7f41eadbf4a90325f7edeefb2d96437280e7e6",
    "export_map": "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
}

EXPECTED_COUNTS = {"train": 4072, "train_clusters": 3921, "validation": 949, "validation_clusters": 905}
EXPECTED_U0_MAPE = {"train_oof": 11.804843363940046, "validation": 10.585980416939343}
EXPECTED_REFERENCE_ONLY_VALIDATION_MAPE = 11.544300616482744
F2_FEATURE_SET = "F2-GEO-location-poi"
REFERENCE_SMOOTHING = 0.0
REFERENCE_INNER_FOLDS = 5
REFERENCE_SEED = 42
MODEL_SEED = 42
MODEL_CONFIG = {
    "n_estimators": 500,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 10,
    "reg_lambda": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
}
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42
REFERENCE_NUMERIC_REMOVALS = (
    "reference_ppsqm_log",
    "reference_support_clusters_log1p",
    "area_times_reference_price_log",
)
REFERENCE_CATEGORICAL_REMOVALS = ("reference_fallback_level",)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_text(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ids_sha256(values: Any) -> str:
    return hashlib.sha256("\n".join(sorted(str(value) for value in values)).encode("utf-8")).hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _normal_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _pin(path: Path, expected: str, label: str) -> tuple[Path, dict[str, Any]]:
    """Hash a pinned file; on EPERM only, consult the explicitly pinned export map."""
    try:
        observed = sha256_file(path)
    except PermissionError as exc:
        map_path = ROOT / EXPORT_MAP_REL
        if not map_path.exists():
            raise PermissionError(f"EPERM for {label}; pinned export map unavailable") from exc
        map_sha = sha256_file(map_path)
        if map_sha != PINNED["export_map"]:
            raise ValueError("Pinned input_export_map.json SHA mismatch") from exc
        payload = read_json(map_path)
        entries = payload.get("exports")
        if not isinstance(entries, dict):
            raise ValueError("Pinned export map has no exports dictionary") from exc
        wanted = _normal_path(str(path.relative_to(ROOT)))
        found = []
        for key, item in entries.items():
            sources = [key, item.get("source"), item.get("source_path")]
            if wanted in {_normal_path(str(source)) for source in sources if source}:
                found.append(item)
        if len(found) != 1 or str(found[0].get("sha256")) != expected:
            raise ValueError(f"Pinned export map does not uniquely resolve {label}") from exc
        exported = ROOT / str(found[0]["export_path"])
        observed = sha256_file(exported)
        if observed != expected:
            raise ValueError(f"Pinned export hash mismatch for {label}") from exc
        return exported, {
            "path": str(path.relative_to(ROOT)),
            "resolved_path": str(exported.relative_to(ROOT)),
            "expected_sha256": expected,
            "observed_sha256": observed,
            "source": "pinned_export_after_EPERM",
            "export_map_path": str(map_path.relative_to(ROOT)),
            "export_map_sha256": map_sha,
            "match": True,
        }
    if observed != expected:
        raise ValueError(f"Pinned hash mismatch for {label}: expected {expected}, observed {observed}")
    return path, {
        "path": str(path.relative_to(ROOT)),
        "expected_sha256": expected,
        "observed_sha256": observed,
        "source": "direct",
        "match": True,
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _load_pinned_task14_helpers(code_pins: dict[str, Any]) -> tuple[Any, Any]:
    runner_path = ROOT / "scripts/run_luna_14_market_scope.py"
    reference_path = ROOT / "src/avm/modeling/luna_14_market_scope.py"
    for label, path, expected in (
        ("task14_runner_helper", runner_path, PINNED["task14_runner_helper"]),
        ("task14_reference_helper", reference_path, PINNED["task14_reference_helper"]),
    ):
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"Pinned TASK14 helper changed: {label}")
        code_pins[label] = {
            "path": str(path.relative_to(ROOT)),
            "expected_sha256": expected,
            "observed_sha256": observed,
            "match": True,
        }
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    runner_spec = importlib.util.spec_from_file_location("luna14_runner_pinned", runner_path)
    reference_spec = importlib.util.spec_from_file_location("luna14_reference_pinned", reference_path)
    if runner_spec is None or runner_spec.loader is None or reference_spec is None or reference_spec.loader is None:
        raise ImportError("Could not load pinned TASK14 helper code")
    runner = importlib.util.module_from_spec(runner_spec)
    reference = importlib.util.module_from_spec(reference_spec)
    runner_spec.loader.exec_module(runner)
    reference_spec.loader.exec_module(reference)
    # The runner imports the regular module path; verify that import is the same bytes.
    from avm.modeling import luna_14_market_scope as imported_reference

    if sha256_file(Path(imported_reference.__file__).resolve()) != PINNED["task14_reference_helper"]:
        raise ValueError("TASK14 reference helper import resolved to different bytes")
    return runner, reference


def verify_inputs() -> tuple[dict[str, Any], dict[str, Path], dict[str, Any], Any, Any]:
    input_hashes: dict[str, Any] = {}
    verified: dict[str, Path] = {}

    wave_manifest_path = ROOT / TASK_PACKAGE_REL / "manifest.json"
    wave_manifest_actual = sha256_file(wave_manifest_path)
    if wave_manifest_actual != PINNED["reference_wave_manifest"]:
        raise ValueError("Reference-wave package manifest SHA mismatch")
    wave_manifest = read_json(wave_manifest_path)
    input_hashes["reference_wave_manifest"] = {
        "path": str(wave_manifest_path.relative_to(ROOT)),
        "expected_sha256": PINNED["reference_wave_manifest"],
        "observed_sha256": wave_manifest_actual,
        "match": True,
    }
    for name, key in (
        ("handoff.json", "reference_wave_handoff"),
        ("results_available.json", "results_available"),
        ("10_reference_diagnostics_prompt.txt", "task_prompt"),
    ):
        path = ROOT / TASK_PACKAGE_REL / name
        expected = PINNED[key]
        output_meta = wave_manifest.get("outputs", {}).get(name, {})
        observed = sha256_file(path)
        if observed != expected or observed != output_meta.get("sha256") or path.stat().st_size != output_meta.get("bytes"):
            raise ValueError(f"Reference-wave package artifact pin mismatch: {name}")
        input_hashes[key] = {
            "path": str(path.relative_to(ROOT)),
            "expected_sha256": expected,
            "observed_sha256": observed,
            "bytes": path.stat().st_size,
            "match": True,
        }
    handoff = read_json(ROOT / TASK_PACKAGE_REL / "handoff.json")
    results_available = read_json(ROOT / TASK_PACKAGE_REL / "results_available.json")
    if handoff.get("baseline", {}).get("fold_manifest_sha256") != PINNED["fold_manifest"]:
        raise ValueError("Reference-wave handoff baseline fold pin changed")
    historical_ref = next(
        (item for item in results_available.get("metrics", []) if item.get("feature_set") == "F2-reference-only"),
        None,
    )
    if not historical_ref or historical_ref.get("validation_MAPE_pct") != EXPECTED_REFERENCE_ONLY_VALIDATION_MAPE:
        raise ValueError("Pinned historical reference-only validation anchor changed")
    source_pin_map = {
        _normal_path(str(item.get("path"))): str(item.get("sha256"))
        for item in handoff.get("source_pins", [])
        if isinstance(item, dict) and item.get("path") and item.get("sha256")
    }
    for rel, key in (
        ("reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/final_run_manifest.json", "protocol_manifest"),
        (str(BASELINE_REL / "manifest.json"), "baseline_manifest"),
    ):
        if source_pin_map.get(_normal_path(rel)) != PINNED[key]:
            raise ValueError(f"Reference-wave handoff source pin changed: {rel}")

    baseline_dir = ROOT / BASELINE_REL
    baseline_manifest_path = baseline_dir / "manifest.json"
    baseline_manifest_path, pin = _pin(baseline_manifest_path, PINNED["baseline_manifest"], "06c baseline manifest")
    input_hashes["baseline_manifest"] = pin
    baseline = read_json(baseline_manifest_path)
    if baseline.get("run_id") != "run_20261008T235959Z_retry5" or baseline.get("task_id") != "06c_full_F2_upgrade":
        raise ValueError("Pinned 06c baseline identity changed")

    locked_files = baseline.get("code_fingerprint", {}).get("locked_files", {})
    new_modules = baseline.get("code_fingerprint", {}).get("new_module", {})
    code_pins: dict[str, Any] = {}
    code_mismatches = []
    for relative, meta in sorted(locked_files.items()):
        path = ROOT / relative
        observed = sha256_file(path)
        expected = str(meta.get("expected"))
        match = observed == expected
        code_pins[relative] = {"expected_sha256": expected, "observed_sha256": observed, "match": match}
        if not match:
            code_mismatches.append(relative)
    for relative, expected in sorted(new_modules.items()):
        path = ROOT / relative
        observed = sha256_file(path)
        match = observed == str(expected)
        code_pins[relative] = {"expected_sha256": str(expected), "observed_sha256": observed, "match": match}
        if not match:
            code_mismatches.append(relative)
    if code_mismatches or baseline.get("code_fingerprint", {}).get("locked_code_mismatches"):
        raise ValueError(f"Inherited baseline helper hash drift: {code_mismatches}")

    def source(name: str, rel: Path) -> Path:
        metadata = baseline.get("input_hashes", {}).get(name)
        if not isinstance(metadata, dict) or not metadata.get("expected") or _normal_path(str(metadata.get("path"))) != _normal_path(str(rel)):
            raise ValueError(f"Baseline source pin changed: {name}")
        path, detail = _pin(ROOT / rel, str(metadata["expected"]), name)
        input_hashes[name] = detail
        return path

    verified["adapted_modeling_view"] = source("adapted_modeling_view", ADAPTED_REL)
    verified["geo_overlay"] = source("geo_overlay", PROTOCOL_REL / "geo_overlay.json")
    verified["fold_manifest"] = source("fold_manifest", FOLD_REL / "fold_manifest.json")

    output_pins = baseline.get("outputs", {})
    for name, key in (
        ("train_oof_predictions.json", "train_oof_predictions"),
        ("validation_predictions.json", "validation_predictions"),
        ("feature_contract.json", "baseline_feature_contract"),
    ):
        path = baseline_dir / name
        expected = PINNED[key]
        meta = output_pins.get(name, {})
        if meta.get("sha256") != expected or int(meta.get("bytes", -1)) != path.stat().st_size:
            raise ValueError(f"Baseline output manifest pin disagreement: {name}")
        verified_path, detail = _pin(path, expected, name)
        verified[key] = verified_path
        input_hashes[key] = detail

    protocol_dir = ROOT / PROTOCOL_REL
    for name, key in (("final_run_manifest.json", "protocol_manifest"),):
        path = protocol_dir / name
        verified_path, detail = _pin(path, PINNED[key], name)
        verified[key] = verified_path
        input_hashes[key] = detail

    mentor_dir = ROOT / "reports/avm/coordination_v115/mentor_brief/research_followup_20261008T124920Z"
    mentor_manifest = read_json(mentor_dir / "manifest.json")
    for name, key in (("research_addendum.txt", "mentor_research_addendum"), ("oof_error_decomposition.json", "mentor_oof_decomposition")):
        path = mentor_dir / name
        meta = mentor_manifest.get("outputs", {}).get(name, {})
        expected = PINNED[key]
        observed = sha256_file(path)
        if observed != expected or observed != meta.get("sha256") or path.stat().st_size != meta.get("bytes"):
            raise ValueError(f"Pinned mentor research artifact mismatch: {name}")
        input_hashes[key] = {
            "path": str(path.relative_to(ROOT)),
            "expected_sha256": expected,
            "observed_sha256": observed,
            "bytes": path.stat().st_size,
            "match": True,
        }
    input_hashes["mentor_manifest"] = {
        "path": str((mentor_dir / "manifest.json").relative_to(ROOT)),
        "observed_sha256": sha256_file(mentor_dir / "manifest.json"),
        "match": True,
    }
    _load_pinned_task14_helpers(code_pins)
    return input_hashes, verified, {"baseline": baseline, "historical_reference": historical_ref, "code_pins": code_pins}, handoff, results_available


def _records_by_id(records: list[dict[str, Any]], *, variant: str | None = None) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in records:
        if variant is not None and row.get("variant") != variant:
            continue
        observation_id = str(row.get("observation_id") or "")
        if not observation_id or observation_id in output:
            raise ValueError(f"Missing or duplicate prediction observation ID: {observation_id}")
        output[observation_id] = row
    return output


def _rows_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return _records_by_id(rows)


def load_train_validation(
    verified: dict[str, Path],
    preflight: dict[str, Any],
    handoff: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    from avm.modeling import geo_features_v3 as geo_module

    baseline_dir = ROOT / BASELINE_REL
    oof_payload = read_json(verified["train_oof_predictions"])
    val_payload = read_json(verified["validation_predictions"])
    if oof_payload.get("partition_scope") != ["train"] or val_payload.get("partition_scope") != ["validation"]:
        raise ValueError("Pinned U0 prediction artifacts do not have train/validation-only scope")
    if oof_payload.get("target_included") is not True or val_payload.get("target_included") is not True:
        raise ValueError("Pinned U0 train/validation predictions lost their ground truth")
    base_oof = _records_by_id(oof_payload["records"], variant="U0")
    base_val = _records_by_id(val_payload["records"], variant="U0")
    if len(base_oof) != EXPECTED_COUNTS["train"] or len(base_val) != EXPECTED_COUNTS["validation"]:
        raise ValueError("Pinned U0 row count differs from the requested baseline cohort")
    if any(row.get("partition") != "train" for row in base_oof.values()) or any(row.get("partition") != "validation" for row in base_val.values()):
        raise ValueError("Pinned U0 prediction records include a non-train/non-validation row")

    fold_manifest = read_json(verified["fold_manifest"])
    if fold_manifest.get("n_splits") != 5 or len(fold_manifest.get("folds", [])) != 5:
        raise ValueError("Pinned 05b contract no longer has five outer folds")
    train_ids = {str(value) for fold in fold_manifest["folds"] for value in [*fold["fit_ids"], *fold["oof_ids"]]}
    oof_fold_by_id: dict[str, int] = {}
    fold_contracts: list[dict[str, Any]] = []
    for fold in fold_manifest["folds"]:
        fold_id = int(fold["fold"])
        fit_ids = {str(value) for value in fold["fit_ids"]}
        oof_ids = {str(value) for value in fold["oof_ids"]}
        if fit_ids & oof_ids or fit_ids | oof_ids != train_ids:
            raise ValueError(f"Pinned outer fold {fold_id} is not the original train partition")
        for observation_id in oof_ids:
            if observation_id in oof_fold_by_id:
                raise ValueError(f"Outer OOF ID appears in multiple folds: {observation_id}")
            oof_fold_by_id[observation_id] = fold_id
        fold_contracts.append({"fold": fold_id, "fit_ids": sorted(fit_ids), "oof_ids": sorted(oof_ids)})
    if set(base_oof) != train_ids or set(base_oof) != set(oof_fold_by_id):
        raise ValueError("Baseline U0 OOF IDs differ from the exact pinned 05b IDs")
    if set(base_val) & train_ids:
        raise ValueError("Pinned train and validation IDs overlap")
    for observation_id, row in base_oof.items():
        if int(row.get("fold")) != oof_fold_by_id[observation_id]:
            raise ValueError(f"U0 fold label changed from 05b for {observation_id}")
    if len(train_ids) != EXPECTED_COUNTS["train"]:
        raise ValueError("Pinned 05b train count changed")

    # The selected-record scanner decodes only these frozen train/validation IDs.
    helper_path = ROOT / "scripts/run_luna_14_market_scope.py"
    if sha256_file(helper_path) != PINNED["task14_runner_helper"]:
        raise ValueError("Target-scrubbing record-loader hash changed")
    runner_spec = importlib.util.spec_from_file_location("luna14_runner_loader", helper_path)
    if runner_spec is None or runner_spec.loader is None:
        raise ImportError("Could not load pinned target-scrubbing record loader")
    loader_module = importlib.util.module_from_spec(runner_spec)
    runner_spec.loader.exec_module(loader_module)
    requested_ids = train_ids | set(base_val)
    adapted_records, adapted_scan = loader_module.selected_records(verified["adapted_modeling_view"], requested_ids)
    adapted = _rows_by_id(adapted_records)
    if set(adapted) != requested_ids:
        raise ValueError("Target-scrubbed input IDs do not match pinned train/validation IDs")
    train_rows = {key: value for key, value in adapted.items() if str(value.get("partition")) == "train"}
    val_rows = {key: value for key, value in adapted.items() if str(value.get("partition")) == "validation"}
    if set(train_rows) != train_ids or set(val_rows) != set(base_val):
        raise ValueError("Adapted input partitions differ from pinned train/validation IDs")

    for observation_id, row in adapted.items():
        prediction = base_oof.get(observation_id) or base_val.get(observation_id)
        if prediction is None:
            raise ValueError(f"No pinned U0 ground truth for requested row {observation_id}")
        for field in ("city", "property_cluster_id", "source_listing_id", "partition"):
            if str(row.get(field) or "") != str(prediction.get(field) or ""):
                raise ValueError(f"Frozen row label/identity changed in {field}: {observation_id}")
        if not row.get("source_listing_id") or not row.get("property_cluster_id"):
            raise ValueError(f"Missing frozen cluster/listing identifier: {observation_id}")
        price = row.get("asking_price_vnd")
        if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(float(price)) or float(price) <= 0:
            raise ValueError(f"Invalid allowed train/validation asking_price_vnd: {observation_id}")
        if float(price) != float(prediction["asking_price_vnd"]):
            raise ValueError(f"Train/validation target changed from pinned U0: {observation_id}")

    geo_records, geo_scan = loader_module.selected_records(verified["geo_overlay"], requested_ids)
    geo_overlay = {
        "schema_version": geo_module.GEO_OVERLAY_SCHEMA,
        "target_included": False,
        "records": geo_records,
    }
    rows, geo_audit = geo_module.join_geo_overlay(
        [adapted[item] for item in sorted(requested_ids)],
        geo_overlay,
        overlay_sha256=sha256_file(verified["geo_overlay"]),
    )
    combined = _rows_by_id(rows)
    if set(combined) != requested_ids or not geo_audit.get("base_ids_preserved") or not geo_audit.get("target_preserved"):
        raise ValueError("Target-preserving GEO join did not retain the frozen train/validation IDs")
    if any(str(row.get("partition")) == "test" for row in rows):
        raise ValueError("Test partition unexpectedly entered the modeling view")

    # Exact source listing and cluster isolation is checked without changing the inherited folds.
    split_checks = []
    for fold in fold_contracts:
        fit = [combined[item] for item in fold["fit_ids"]]
        query = [combined[item] for item in fold["oof_ids"]]
        fit_clusters = {str(row["property_cluster_id"]) for row in fit}
        query_clusters = {str(row["property_cluster_id"]) for row in query}
        fit_listings = {str(row["source_listing_id"]) for row in fit}
        query_listings = {str(row["source_listing_id"]) for row in query}
        if fit_clusters & query_clusters or fit_listings & query_listings:
            raise ValueError(f"Inherited outer fold {fold['fold']} violates cluster/listing isolation")
        split_checks.append({
            "fold": fold["fold"],
            "fit_rows": len(fit),
            "oof_rows": len(query),
            "cluster_overlap_count": 0,
            "listing_overlap_count": 0,
            "fit_cluster_ids_sha256": ids_sha256(fit_clusters),
            "oof_cluster_ids_sha256": ids_sha256(query_clusters),
            "fit_listing_ids_sha256": ids_sha256(fit_listings),
            "oof_listing_ids_sha256": ids_sha256(query_listings),
        })
    train_clusters = {str(row["property_cluster_id"]) for row in train_rows.values()}
    val_clusters = {str(row["property_cluster_id"]) for row in val_rows.values()}
    train_listings = {str(row["source_listing_id"]) for row in train_rows.values()}
    val_listings = {str(row["source_listing_id"]) for row in val_rows.values()}
    if train_clusters & val_clusters or train_listings & val_listings:
        raise ValueError("Inherited train/validation partition violates cluster/listing isolation")
    if len(train_clusters) != EXPECTED_COUNTS["train_clusters"] or len(val_clusters) != EXPECTED_COUNTS["validation_clusters"]:
        raise ValueError("Pinned full-F2 cluster counts changed")
    return combined, base_oof, base_val, fold_manifest, {
        "requested_ids": len(requested_ids),
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "test_rows_loaded": 0,
        "test_targets_decoded": False,
        "adapted_view_scan": adapted_scan,
        "geo_overlay_scan": geo_scan,
        "geo_join": geo_audit,
        "outer_fold_isolation": split_checks,
        "train_validation_cluster_overlap_count": 0,
        "train_validation_listing_overlap_count": 0,
    }


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, probability: float) -> float:
    if len(values) == 0:
        raise ValueError("Cannot calculate a quantile for an empty sample")
    order = np.argsort(values, kind="mergesort")
    ordered_values = values[order]
    ordered_weights = weights[order]
    threshold = probability * float(ordered_weights.sum())
    index = min(int(np.searchsorted(np.cumsum(ordered_weights), threshold, side="left")), len(values) - 1)
    return float(ordered_values[index])


def metric_dict(actuals: list[float], predictions: list[float], clusters: list[str]) -> dict[str, Any]:
    y = np.asarray(actuals, dtype=float)
    pred = np.asarray(predictions, dtype=float)
    cluster = np.asarray(clusters, dtype=object)
    if len(y) == 0 or len(y) != len(pred) or len(y) != len(cluster):
        raise ValueError("Metric arrays are empty or have different lengths")
    if not np.isfinite(y).all() or not np.isfinite(pred).all() or (y <= 0).any() or (pred <= 0).any():
        raise ValueError("Metric rows need finite positive actual and predicted prices")
    absolute = np.abs(pred - y)
    ape = absolute / y * 100.0
    unique, inverse, counts = np.unique(cluster, return_inverse=True, return_counts=True)
    equal_cluster_weights = 1.0 / counts[inverse]
    equal_cluster_weights /= equal_cluster_weights.sum()

    def one(weights: np.ndarray, *, linear_quantiles: bool = False) -> dict[str, Any]:
        weights = weights / weights.sum()
        mean_y = float(np.sum(weights * y))
        sse = float(np.sum(weights * (pred - y) ** 2))
        sst = float(np.sum(weights * (y - mean_y) ** 2))
        r2 = 1.0 - sse / sst if len(y) > 1 and sst > 0 else None
        quantile = (
            (lambda values, probability: float(np.quantile(values, probability, method="linear")))
            if linear_quantiles
            else (lambda values, probability: _weighted_quantile(values, weights, probability))
        )
        return {
            "MAPE_pct": float(np.sum(weights * ape)),
            "MdAPE_pct": quantile(ape, 0.5),
            "MAE_vnd": float(np.sum(weights * absolute)),
            "MdAE_vnd": quantile(absolute, 0.5),
            "R2": r2,
            "p90_APE_pct": quantile(ape, 0.90),
            "p95_APE_pct": quantile(ape, 0.95),
            "p99_APE_pct": quantile(ape, 0.99),
            "max_APE_pct": float(np.max(ape)),
            "within_10_pct": float(np.sum(weights * (ape <= 10)) * 100),
            "within_20_pct": float(np.sum(weights * (ape <= 20)) * 100),
            "within_30_pct": float(np.sum(weights * (ape <= 30)) * 100),
        }

    return {
        "N": len(y),
        "clusters": len(unique),
        "row_weighted": one(np.full(len(y), 1.0 / len(y)), linear_quantiles=True),
        "equal_cluster_weighted": one(equal_cluster_weights),
    }


def _paired_cluster_bootstrap(
    actuals: np.ndarray,
    clusters: np.ndarray,
    predictions: dict[str, np.ndarray],
    *,
    population: str,
) -> dict[str, Any]:
    unique_clusters = np.unique(clusters)
    cluster_rows = [np.flatnonzero(clusters == cluster_id) for cluster_id in unique_clusters]
    pair_names = [("D1_REFERENCE_ONLY", "U0"), ("D2_MINUS_REFERENCE", "U0"), ("D2_MINUS_REFERENCE", "D1_REFERENCE_ONLY")]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    results = {}
    for candidate, baseline in pair_names:
        baseline_ape_sum = np.asarray([
            np.sum(np.abs(predictions[baseline][idx] - actuals[idx]) / actuals[idx] * 100.0)
            for idx in cluster_rows
        ])
        candidate_ape_sum = np.asarray([
            np.sum(np.abs(predictions[candidate][idx] - actuals[idx]) / actuals[idx] * 100.0)
            for idx in cluster_rows
        ])
        row_counts = np.asarray([len(idx) for idx in cluster_rows], dtype=float)
        deltas = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
        for replicate in range(BOOTSTRAP_REPLICATES):
            sample = rng.integers(0, len(unique_clusters), size=len(unique_clusters))
            denominator = float(row_counts[sample].sum())
            deltas[replicate] = float((candidate_ape_sum[sample].sum() - baseline_ape_sum[sample].sum()) / denominator)
        point = float(
            (candidate_ape_sum.sum() - baseline_ape_sum.sum()) / row_counts.sum()
        )
        lower, upper = np.percentile(deltas, [2.5, 97.5])
        results[f"{candidate}_minus_{baseline}"] = {
            "candidate": candidate,
            "baseline": baseline,
            "population": population,
            "delta_MAPE_pp": point,
            "ci95_delta_MAPE_pp": [float(lower), float(upper)],
            "ci_status": "upper_below_zero" if upper < 0 else "lower_above_zero" if lower > 0 else "contains_zero_inconclusive",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "resampling_unit": "property_cluster; all observations within each sampled cluster retained",
        }
    return results


def _source_exclusions(pool: list[dict[str, Any]], query: dict[str, Any]) -> dict[str, Any]:
    cluster = str(query.get("property_cluster_id") or "")
    listing = str(query.get("source_listing_id") or "")
    same_cluster = sorted(str(row["observation_id"]) for row in pool if str(row.get("property_cluster_id") or "") == cluster)
    same_listing = sorted(str(row["observation_id"]) for row in pool if listing and str(row.get("source_listing_id") or "") == listing)
    return {
        "same_cluster_reference_observation_ids": same_cluster,
        "same_listing_reference_observation_ids": same_listing,
        "same_cluster_reference_ids_sha256": ids_sha256(same_cluster),
        "same_listing_reference_ids_sha256": ids_sha256(same_listing),
    }


def _id_membership_record(fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]], fold: int, *, kind: str) -> dict[str, Any]:
    fit_ids = sorted(str(row["observation_id"]) for row in fit_rows)
    query_ids = sorted(str(row["observation_id"]) for row in query_rows)
    fit_clusters = sorted({str(row["property_cluster_id"]) for row in fit_rows})
    query_clusters = sorted({str(row["property_cluster_id"]) for row in query_rows})
    fit_listings = sorted({str(row["source_listing_id"]) for row in fit_rows})
    query_listings = sorted({str(row["source_listing_id"]) for row in query_rows})
    cluster_overlap = sorted(set(fit_clusters) & set(query_clusters))
    listing_overlap = sorted(set(fit_listings) & set(query_listings))
    return {
        "fold": fold,
        "kind": kind,
        "fit_observation_ids": fit_ids,
        "query_observation_ids": query_ids,
        "fit_observation_ids_sha256": ids_sha256(fit_ids),
        "query_observation_ids_sha256": ids_sha256(query_ids),
        "fit_cluster_ids": fit_clusters,
        "query_cluster_ids": query_clusters,
        "fit_cluster_ids_sha256": ids_sha256(fit_clusters),
        "query_cluster_ids_sha256": ids_sha256(query_clusters),
        "fit_listing_ids": fit_listings,
        "query_listing_ids": query_listings,
        "fit_listing_ids_sha256": ids_sha256(fit_listings),
        "query_listing_ids_sha256": ids_sha256(query_listings),
        "cluster_overlap_ids": cluster_overlap,
        "listing_overlap_ids": listing_overlap,
        "cluster_overlap_count": len(cluster_overlap),
        "listing_overlap_count": len(listing_overlap),
    }


def _reference_record(row: dict[str, Any], reference: dict[str, Any], *, variant: str, population: str, fold: int | None, inner_fold: int | None = None, reference_role: str) -> dict[str, Any]:
    reference_total = reference.get("baseline_total_price_vnd")
    if reference_total is None or not math.isfinite(float(reference_total)) or float(reference_total) <= 0:
        raise ValueError(f"Reference pool returned no positive price for {row['observation_id']}")
    record = {
        "variant": variant,
        "population": population,
        "outer_fold": fold,
        "inner_fold": inner_fold,
        "observation_id": str(row["observation_id"]),
        "property_cluster_id": str(row["property_cluster_id"]),
        "source_listing_id": str(row["source_listing_id"]),
        "area_m2": float(row["area_m2"]),
        "reference_role": reference_role,
        "reference_ppsqm": float(reference["reference_ppsqm"]),
        "reference_total_price_vnd": float(reference_total),
        "reference_fallback_level": str(reference.get("fallback_level") or "unavailable"),
        "reference_support_clusters": int(reference.get("support_cluster_count") or 0),
        "training_ref_log": math.log(float(reference_total)) if reference_role == "training_crossfit" else None,
        "query_ref_log": math.log(float(reference_total)) if reference_role != "training_crossfit" else None,
        "smoothing_strength": REFERENCE_SMOOTHING,
        "query_target_in_reference_inputs": False,
    }
    return record


def build_reference_diagnostics(
    rows_by_id: dict[str, dict[str, Any]],
    fold_manifest: dict[str, Any],
    train_ids: set[str],
    val_ids: set[str],
    reference_helpers: Any,
) -> tuple[dict[str, float], dict[str, float], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    d1_oof: dict[str, float] = {}
    d1_val: dict[str, float] = {}
    train_crossfit_refs: list[dict[str, Any]] = []
    outer_query_refs: list[dict[str, Any]] = []
    validation_query_refs: list[dict[str, Any]] = []
    outer_contracts = []
    for fold in fold_manifest["folds"]:
        fold_id = int(fold["fold"])
        fit_ids = [str(value) for value in fold["fit_ids"]]
        query_ids = [str(value) for value in fold["oof_ids"]]
        fit_rows = [rows_by_id[item] for item in fit_ids]
        query_rows = [rows_by_id[item] for item in query_ids]
        outer_member = _id_membership_record(fit_rows, query_rows, fold_id, kind="outer_query")
        if outer_member["cluster_overlap_count"] or outer_member["listing_overlap_count"]:
            raise ValueError(f"Outer fold {fold_id} fails the pinned fit/holdout isolation contract")

        crossfit, nested_audit = reference_helpers.inner_oof_reference_features(fit_rows)
        crossfit_by_id = {str(item["observation_id"]): item for item in crossfit}
        if set(crossfit_by_id) != set(fit_ids):
            raise ValueError(f"Inner references do not cover outer-fit IDs in fold {fold_id}")
        cluster_ids = {str(row["property_cluster_id"]) for row in fit_rows}
        inner_fold_by_cluster = reference_features._fold_by_cluster(
            cluster_ids, n_splits=REFERENCE_INNER_FOLDS, seed=REFERENCE_SEED
        )
        inner_contracts = []
        for inner_fold in sorted(set(inner_fold_by_cluster.values())):
            held_clusters = {cluster for cluster, number in inner_fold_by_cluster.items() if number == inner_fold}
            inner_query_rows = [row for row in fit_rows if str(row["property_cluster_id"]) in held_clusters]
            inner_fit_rows = [row for row in fit_rows if str(row["property_cluster_id"]) not in held_clusters]
            member = _id_membership_record(inner_fit_rows, inner_query_rows, inner_fold, kind="inner_training_reference")
            if member["cluster_overlap_count"]:
                raise ValueError(f"Nested reference fold {fold_id}/{inner_fold} leaks property clusters")
            helper_fold = nested_audit["folds"][inner_fold]
            if helper_fold.get("query_cluster_overlap_before_transform") != 0 or helper_fold.get("post_exclusion_cluster_overlap_count") != 0 or helper_fold.get("post_exclusion_same_listing_overlap_count") != 0:
                raise ValueError(f"Pinned inner reference helper audit failed in fold {fold_id}/{inner_fold}")
            if member["listing_overlap_count"] and helper_fold.get("same_listing_conflict_queries", 0) == 0:
                raise ValueError(f"Nested same-listing revisions were not removed in fold {fold_id}/{inner_fold}")
            member["effective_inner_folds"] = nested_audit["effective_folds"]
            member["helper_audit"] = helper_fold
            member["same_listing_split_overlaps_removed_from_each_query_pool"] = True
            inner_contracts.append(member)
            for row in inner_query_rows:
                ref = crossfit_by_id[str(row["observation_id"])]
                if int(ref.get("oof_fold", -1)) != inner_fold:
                    raise ValueError(f"Nested reference fold label changed for {row['observation_id']}")
                out = _reference_record(row, ref, variant="D1_REFERENCE_ONLY", population="train", fold=fold_id, inner_fold=inner_fold, reference_role="training_crossfit")
                out.update(_source_exclusions(inner_fit_rows, row))
                train_crossfit_refs.append(out)

        outer_refs, outer_audit = reference_helpers.safe_reference_features(fit_rows, query_rows)
        if outer_audit.get("query_cluster_overlap_before_transform") != 0 or outer_audit.get("post_exclusion_cluster_overlap_count") != 0 or outer_audit.get("post_exclusion_same_listing_overlap_count") != 0:
            raise ValueError(f"Outer query reference isolation failed in fold {fold_id}")
        if outer_audit.get("query_targets_in_reference_inputs") is not False:
            raise ValueError(f"Outer query targets entered reference inputs in fold {fold_id}")
        outer_by_id = {str(item["observation_id"]): item for item in outer_refs}
        if set(outer_by_id) != set(query_ids):
            raise ValueError(f"Outer query references do not cover the original OOF fold {fold_id}")
        for row in query_rows:
            observation_id = str(row["observation_id"])
            record = _reference_record(row, outer_by_id[observation_id], variant="D1_REFERENCE_ONLY", population="train_oof", fold=fold_id, reference_role="outer_query")
            record.update(_source_exclusions(fit_rows, row))
            outer_query_refs.append(record)
            d1_oof[observation_id] = float(record["reference_total_price_vnd"])
        outer_contracts.append({
            "outer_fold": fold_id,
            "outer_fit": outer_member,
            "outer_query_reference_pool_is_outer_fit_only": True,
            "outer_query_reference_audit": outer_audit,
            "inner_folds": inner_contracts,
        })

    train_rows = [rows_by_id[item] for item in sorted(train_ids)]
    validation_rows = [rows_by_id[item] for item in sorted(val_ids)]
    val_member = _id_membership_record(train_rows, validation_rows, -1, kind="validation_query")
    if val_member["cluster_overlap_count"] or val_member["listing_overlap_count"]:
        raise ValueError("Validation and train are not isolated by cluster/listing")
    validation_refs, validation_audit = reference_helpers.safe_reference_features(train_rows, validation_rows)
    if validation_audit.get("query_cluster_overlap_before_transform") != 0 or validation_audit.get("post_exclusion_cluster_overlap_count") != 0 or validation_audit.get("post_exclusion_same_listing_overlap_count") != 0:
        raise ValueError("Validation reference isolation audit failed")
    if validation_audit.get("query_targets_in_reference_inputs") is not False:
        raise ValueError("Validation targets entered the reference inputs")
    val_ref_by_id = {str(item["observation_id"]): item for item in validation_refs}
    if set(val_ref_by_id) != val_ids:
        raise ValueError("Validation references do not cover the pinned validation IDs")
    for row in validation_rows:
        observation_id = str(row["observation_id"])
        record = _reference_record(row, val_ref_by_id[observation_id], variant="D1_REFERENCE_ONLY", population="validation", fold=None, reference_role="validation_query")
        record.update(_source_exclusions(train_rows, row))
        validation_query_refs.append(record)
        d1_val[observation_id] = float(record["reference_total_price_vnd"])

    if set(d1_oof) != train_ids or set(d1_val) != val_ids:
        raise ValueError("D1 reference predictions do not have complete train OOF/validation coverage")
    return d1_oof, d1_val, train_crossfit_refs, outer_query_refs, validation_query_refs, {
        "outer_folds": outer_contracts,
        "validation_fit_pool": val_member,
        "validation_reference_audit": validation_audit,
        "inner_reference_fold_count": sum(len(item["inner_folds"]) for item in outer_contracts),
        "train_crossfit_reference_rows": len(train_crossfit_refs),
        "outer_query_reference_rows": len(outer_query_refs),
        "validation_query_reference_rows": len(validation_query_refs),
    }


def _fit_support(rows: list[dict[str, Any]]) -> dict[str, int]:
    project_clusters: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        project = snapshot_features_v3._trusted_project_id(row)
        cluster = row.get("property_cluster_id")
        if project and cluster:
            project_clusters[project].add(str(cluster))
    return {project: len(clusters) for project, clusters in project_clusters.items()}


def no_reference_feature_schema() -> dict[str, Any]:
    numeric, categorical = _feature_columns(F2_FEATURE_SET)
    kept_numeric = [name for name in numeric if name not in REFERENCE_NUMERIC_REMOVALS]
    kept_categorical = [name for name in categorical if name not in REFERENCE_CATEGORICAL_REMOVALS]
    removed = [name for name in numeric + categorical if name not in kept_numeric + kept_categorical]
    if len(numeric) != 22 or len(categorical) != 11 or len(kept_numeric) != 19 or len(kept_categorical) != 10:
        raise ValueError("Pinned raw F2 22/11 feature contract changed")
    if set(removed) != set(REFERENCE_NUMERIC_REMOVALS + REFERENCE_CATEGORICAL_REMOVALS):
        raise ValueError("D2 reference removal dictionary does not match the full F2 schema")
    return {
        "feature_set": F2_FEATURE_SET,
        "full_numeric_fields": list(numeric),
        "full_categorical_fields": list(categorical),
        "raw_feature_count": len(numeric) + len(categorical),
        "raw_numeric_count": len(numeric),
        "raw_categorical_count": len(categorical),
        "retained_numeric_fields": kept_numeric,
        "retained_categorical_fields": kept_categorical,
        "retained_raw_feature_count": len(kept_numeric) + len(kept_categorical),
        "removed_reference_numeric_fields": list(REFERENCE_NUMERIC_REMOVALS),
        "removed_reference_categorical_fields": list(REFERENCE_CATEGORICAL_REMOVALS),
        "removed_reference_missing_indicators": list(REFERENCE_NUMERIC_REMOVALS),
        "derived_reference_representations_removed": [*REFERENCE_NUMERIC_REMOVALS, *REFERENCE_CATEGORICAL_REMOVALS],
        "retained_project_cluster_count": True,
        "retained_project_category": True,
        "retained_geo_fields": list(geo_features_v3.ALL_FIELDS),
        "district_missing_indicator_retained": True,
    }


def no_reference_matrix(rows: list[dict[str, Any]], project_support: dict[str, int], schema: dict[str, Any]) -> np.ndarray:
    numeric_names = schema["retained_numeric_fields"]
    categorical_names = schema["retained_categorical_fields"]
    matrix = []
    for row in rows:
        area = float(row["area_m2"])
        if not math.isfinite(area) or area <= 0:
            raise ValueError("D2 area must be finite and positive")
        city = snapshot_features_v3._category(row.get("city"))
        if city == "UNKNOWN":
            raise ValueError("D2 city must be present")
        district = snapshot_features_v3._category(row.get("district"))
        values: dict[str, Any] = {
            "area_log": math.log(area),
            "bedrooms": snapshot_features_v3._optional_number(row.get("bedrooms")),
            "bathrooms": snapshot_features_v3._optional_number(row.get("bathrooms")),
            "district": district,
            "city": city,
        }
        for name in (
            "listing_floor",
            "listing_furniture",
            "listing_legal_status_claim",
            "listing_house_orientation",
            "listing_balcony_orientation",
            "area_basis",
        ):
            values[name] = snapshot_features_v3._category(snapshot_features_v3._trusted_value(row, name))
        project = snapshot_features_v3._trusted_project_id(row)
        support = project_support.get(project or "", 0)
        values["project_cluster_count_log1p"] = math.log1p(support)
        if project and support >= snapshot_features_v3.PROJECT_RARE_MIN_CLUSTERS:
            values["project_id"] = project
        elif project:
            values["project_id"] = "RARE_PROJECT"
        else:
            values["project_id"] = "UNKNOWN"
        values["listing_building_tower"] = snapshot_features_v3._category(snapshot_features_v3._trusted_value(row, "listing_building_tower"))
        geo = row.get("_geo_values") or {}
        for name in geo_features_v3.ALL_FIELDS:
            values[name] = snapshot_features_v3._optional_number(geo.get(name))
        matrix.append(
            [values.get(name, math.nan) for name in numeric_names]
            + [float(district == "UNKNOWN")]
            + [values.get(name, "UNKNOWN") for name in categorical_names]
        )
    return np.asarray(matrix, dtype=object)


def no_reference_pipeline(seed: int = MODEL_SEED) -> Pipeline:
    numeric_names, categorical_names = no_reference_feature_schema()["retained_numeric_fields"], no_reference_feature_schema()["retained_categorical_fields"]
    numeric_indices = list(range(len(numeric_names)))
    categorical_start = len(numeric_names) + 1
    categorical_indices = list(range(categorical_start, categorical_start + len(categorical_names)))
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, numeric_indices),
        ("numeric_missing", MissingIndicator(features="all"), numeric_indices),
        ("district_missing", "passthrough", [len(numeric_names)]),
        ("categorical", categorical, categorical_indices),
    ], sparse_threshold=0)
    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:
        raise RuntimeError("Pinned full-F2 LightGBM is unavailable") from exc
    model = LGBMRegressor(
        **MODEL_CONFIG,
        objective="regression",
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def fit_predict_no_reference(
    fit_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    *,
    schema: dict[str, Any],
) -> tuple[dict[str, float], dict[str, Any]]:
    support = _fit_support(fit_rows)
    train_matrix = no_reference_matrix(fit_rows, support, schema)
    query_matrix = no_reference_matrix(query_rows, support, schema)
    targets = np.asarray([float(row["asking_price_vnd"]) for row in fit_rows], dtype=float)
    if not np.isfinite(targets).all() or (targets <= 0).any():
        raise ValueError("D2 targets must be finite positive asking prices")
    pipeline = no_reference_pipeline()
    pipeline.fit(train_matrix, np.log(targets))
    log_predictions = np.asarray(pipeline.predict(query_matrix), dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.exp(log_predictions)
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("D2 produced a non-finite or non-positive prediction")
    output = {str(row["observation_id"]): float(value) for row, value in zip(query_rows, predictions, strict=True)}
    feature_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    return output, {
        "fit_rows": len(fit_rows),
        "query_rows": len(query_rows),
        "fit_project_keys": len(support),
        "fit_matrix_shape": list(train_matrix.shape),
        "query_matrix_shape": list(query_matrix.shape),
        "matrix_dtype": str(train_matrix.dtype),
        "transformed_feature_count": len(feature_names),
        "transformed_feature_names": feature_names,
        "preprocessing": "fit-fold median imputer + standard scaler + missing indicators for retained numeric fields + district_missing pass-through + fit-fold UNKNOWN one-hot categorical vocabulary",
        "lightgbm_config": {**MODEL_CONFIG, "objective": "regression", "random_state": MODEL_SEED, "n_jobs": 1, "verbosity": -1, "deterministic": True, "force_col_wise": True},
        "target_transform": "natural_log asking_price_vnd; inverse exp to VND; target is not imputed",
    }


def _split_metrics(
    ids: list[str],
    rows: dict[str, dict[str, Any]],
    prediction_maps: dict[str, dict[str, float]],
) -> dict[str, Any]:
    result = {}
    actuals = [float(rows[item]["asking_price_vnd"]) for item in ids]
    clusters = [str(rows[item]["property_cluster_id"]) for item in ids]
    for variant, mapping in prediction_maps.items():
        missing = set(ids) - set(mapping)
        if missing:
            raise ValueError(f"{variant} missing {len(missing)} predictions; first={sorted(missing)[0]}")
        result[variant] = metric_dict(actuals, [float(mapping[item]) for item in ids], clusters)
    return result


def _support_bin(value: Any) -> str:
    try:
        support = int(value)
    except (TypeError, ValueError):
        return "unknown"
    if support <= 0:
        return "0"
    if support == 1:
        return "1"
    if support <= 4:
        return "2-4"
    if support <= 9:
        return "5-9"
    return "10+"


def _group_metrics(ids: list[str], rows: dict[str, dict[str, Any]], maps: dict[str, dict[str, float]]) -> dict[str, Any]:
    actual = [float(rows[item]["asking_price_vnd"]) for item in ids]
    clusters = [str(rows[item]["property_cluster_id"]) for item in ids]
    return {
        variant: metric_dict(actual, [float(maps[variant][item]) for item in ids], clusters)
        for variant in maps
    }


def build_slices(
    population: str,
    ids: list[str],
    rows: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    maps: dict[str, dict[str, float]],
    fold_by_id: dict[str, int],
    fit_ids_by_fold: dict[int, list[str]],
    train_rows: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    train_areas = np.asarray([float(row["area_m2"]) for row in train_rows.values()], dtype=float)
    area_p90 = float(np.quantile(train_areas, 0.90))
    fit_projects_by_fold = {
        fold: {snapshot_features_v3._trusted_project_id(train_rows[item]) for item in fit_ids}
        for fold, fit_ids in fit_ids_by_fold.items()
    }
    validation_fit_projects = {
        snapshot_features_v3._trusted_project_id(row) for row in train_rows.values()
    }
    group_fields: dict[str, dict[str, str]] = {}
    project_seen_by_id: dict[str, bool] = {}
    for observation_id in ids:
        row = rows[observation_id]
        original = baseline[observation_id]
        project = snapshot_features_v3._trusted_project_id(row)
        fit_projects = fit_projects_by_fold[fold_by_id[observation_id]] if population == "train_oof" else validation_fit_projects
        project_seen_by_id[observation_id] = bool(project and project in fit_projects)
        group_fields[observation_id] = {
            "city": str(row.get("city") or "UNKNOWN"),
            "original_reference_level": str(original.get("reference_fallback_level") or "unavailable"),
            "original_reference_support": _support_bin(original.get("reference_support_clusters")),
            "original_geo_scope": str(original.get("geo_scope") or "unknown"),
            "area_tail": "area_p90_plus" if float(row["area_m2"]) >= area_p90 else "below_area_p90",
            "project_seen": "seen_project" if project_seen_by_id[observation_id] else "unseen_or_unlinked_project",
        }
    slices = []
    field_names = ["city", "original_reference_level", "original_reference_support", "original_geo_scope", "area_tail", "project_seen"]
    for field in field_names:
        grouped: dict[str, list[str]] = defaultdict(list)
        for observation_id in ids:
            grouped[group_fields[observation_id][field]].append(observation_id)
        for value, members in sorted(grouped.items()):
            slices.append({
                "population": population,
                "slice": field,
                "value": value,
                "N": len(members),
                "small_n_caveat": len(members) < 30,
                "metrics": _group_metrics(members, rows, maps),
            })
    cross_tab: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for observation_id in ids:
        item = group_fields[observation_id]
        cross_tab[(item["original_reference_level"], item["original_reference_support"], item["city"])].append(observation_id)
    cross_rows = []
    for (level, support, city), members in sorted(cross_tab.items()):
        cross_rows.append({
            "population": population,
            "original_reference_level": level,
            "original_reference_support": support,
            "city": city,
            "N": len(members),
            "small_n_caveat": len(members) < 30,
            "metrics": _group_metrics(members, rows, maps),
        })
    return slices, cross_rows, {
        "area_tail_definition": "area_m2 at/above train-only p90; p90 computed from pinned train rows, no target or validation labels used",
        "train_area_p90_m2": area_p90,
        "project_seen_definition": "provenance-approved project key occurs in the current outer-fit (OOF) or full train (validation) pool",
        "reference_support_bins": ["0", "1", "2-4", "5-9", "10+", "unknown"],
        "small_n_threshold": 30,
    }


def _residual_patterns(
    population: str,
    ids: list[str],
    rows: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    ref_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for observation_id in ids:
        row = rows[observation_id]
        base = baseline[observation_id]
        ref = ref_by_id[observation_id]
        value = math.log(float(row["asking_price_vnd"])) - float(ref["query_ref_log"] or ref["training_ref_log"])
        key = (
            str(base.get("reference_fallback_level") or "unavailable"),
            _support_bin(base.get("reference_support_clusters")),
            str(row.get("city") or "UNKNOWN"),
        )
        groups[key].append(value)
    output = []
    for (level, support, city), residuals in sorted(groups.items()):
        values = np.asarray(residuals, dtype=float)
        output.append({
            "population": population,
            "original_u0_reference_level": level,
            "original_u0_reference_support": support,
            "city": city,
            "N": len(values),
            "small_n_caveat": len(values) < 30,
            "mean_signed_log_residual": float(np.mean(values)),
            "median_signed_log_residual": float(np.median(values)),
            "median_absolute_log_residual": float(np.median(np.abs(values))),
            "p90_absolute_log_residual": float(np.quantile(np.abs(values), 0.90)),
        })
    return output


def _leaderboard(metrics: dict[str, Any], bootstrap: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for population in ("train_oof", "validation"):
        for variant in ("U0", "D1_REFERENCE_ONLY", "D2_MINUS_REFERENCE"):
            item = metrics[population][variant]
            row = {"population": population, "variant": variant, "N": item["N"], "clusters": item["clusters"]}
            row.update(item["row_weighted"])
            row.update({f"cluster_weighted_{key}": value for key, value in item["equal_cluster_weighted"].items()})
            if variant != "U0":
                delta_key = f"{variant}_minus_U0"
                ci = bootstrap[population][delta_key]
                row["delta_MAPE_pp_vs_U0"] = ci["delta_MAPE_pp"]
                row["ci95_delta_MAPE_pp"] = f"{ci['ci95_delta_MAPE_pp'][0]:.9f},{ci['ci95_delta_MAPE_pp'][1]:.9f}"
                row["ci_status"] = ci["ci_status"]
            else:
                row["delta_MAPE_pp_vs_U0"] = 0.0
                row["ci95_delta_MAPE_pp"] = ""
                row["ci_status"] = "anchor"
            rows.append(row)
    return rows


def _gate(metrics: dict[str, Any], bootstrap: dict[str, Any], city_slices: list[dict[str, Any]], reference_anchor_parity: bool) -> dict[str, Any]:
    decisions = {}
    for candidate in ("D1_REFERENCE_ONLY", "D2_MINUS_REFERENCE"):
        oof = metrics["train_oof"][candidate]["row_weighted"]["MAPE_pct"] - metrics["train_oof"]["U0"]["row_weighted"]["MAPE_pct"]
        val = metrics["validation"][candidate]["row_weighted"]["MAPE_pct"] - metrics["validation"]["U0"]["row_weighted"]["MAPE_pct"]
        p95 = metrics["validation"][candidate]["row_weighted"]["p95_APE_pct"] - metrics["validation"]["U0"]["row_weighted"]["p95_APE_pct"]
        ci_upper = bootstrap["train_oof"][f"{candidate}_minus_U0"]["ci95_delta_MAPE_pp"][1]
        city_deltas = []
        for entry in city_slices:
            if entry["population"] != "validation" or entry["slice"] != "city" or entry["N"] < 100:
                continue
            variant_map = entry["metrics"]
            city_deltas.append({
                "city": entry["value"],
                "N": entry["N"],
                "delta_MAPE_pp": variant_map[candidate]["row_weighted"]["MAPE_pct"] - variant_map["U0"]["row_weighted"]["MAPE_pct"],
            })
        city_pass = all(item["delta_MAPE_pp"] <= 1.0 for item in city_deltas)
        checks = {
            "oof_delta_improves_at_least_0_10pp": oof <= -0.10,
            "oof_ci95_upper_below_zero": ci_upper < 0,
            "validation_mape_delta_nonpositive": val <= 0,
            "validation_p95_increase_at_most_1pp": p95 <= 1.0,
            "validation_city_n100_delta_increase_at_most_1pp": city_pass,
            "d1_historical_validation_anchor_parity": reference_anchor_parity if candidate == "D1_REFERENCE_ONLY" else True,
        }
        decisions[candidate] = {
            "status": "RESEARCH_CANDIDATE_GATE_PASS" if all(checks.values()) else "HOLD",
            "checks": checks,
            "oof_delta_MAPE_pp": oof,
            "oof_ci95_upper_MAPE_pp": ci_upper,
            "validation_delta_MAPE_pp": val,
            "validation_p95_delta_pp": p95,
            "validation_city_n100": city_deltas,
            "official_adoption": False,
        }
    return {
        "criteria": {
            "oof_mape_improvement_min_pp": 0.10,
            "oof_ci95_upper_delta_below_zero": True,
            "validation_mape_delta_at_most_pp": 0.0,
            "validation_p95_increase_at_most_pp": 1.0,
            "validation_city_n_min": 100,
            "validation_city_max_mape_increase_pp": 1.0,
            "scope": "new research gate; historical selection lock unchanged; not independent validation",
        },
        "variants": decisions,
        "official_model_changed": False,
        "fresh_deployment_relevant_holdout_required": True,
    }


def execute(run_id: str | None = None) -> Path:
    started = utc_now()
    start_clock = time.perf_counter()
    run_id = run_id or "run_" + started.strftime("%Y%m%dT%H%M%SZ")
    if not run_id.startswith("run_") or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in run_id):
        raise ValueError("run_id must start with run_ and use only letters/numbers/_/-")
    output_dir = OUTPUT_ROOT / run_id
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing TASK10 run: {output_dir}")
    input_hashes, verified, preflight, handoff, results_available = verify_inputs()
    code_pins = preflight["code_pins"]
    _, reference_helpers = _load_pinned_task14_helpers(code_pins)
    rows_by_id, base_oof, base_val, fold_manifest, load_audit = load_train_validation(verified, preflight, handoff)
    train_ids = set(base_oof)
    val_ids = set(base_val)
    fold_by_id = {str(row["observation_id"]): int(row["fold"]) for row in base_oof.values()}
    # U0 is reused exactly; no feature engine or estimator is built for this anchor.
    u0_oof = {item: float(row["prediction_vnd"]) for item, row in base_oof.items()}
    u0_val = {item: float(row["prediction_vnd"]) for item, row in base_val.items()}

    train_rows = {item: rows_by_id[item] for item in train_ids}
    val_rows = {item: rows_by_id[item] for item in val_ids}
    d1_oof, d1_val, training_refs, outer_refs, validation_refs, reference_audit = build_reference_diagnostics(
        rows_by_id, fold_manifest, train_ids, val_ids, reference_helpers
    )

    feature_schema = no_reference_feature_schema()
    d2_oof: dict[str, float] = {}
    d2_val: dict[str, float] = {}
    d2_fit_audits = []
    for fold in fold_manifest["folds"]:
        fold_id = int(fold["fold"])
        fit_ids = [str(item) for item in fold["fit_ids"]]
        query_ids = [str(item) for item in fold["oof_ids"]]
        preds, audit = fit_predict_no_reference(
            [rows_by_id[item] for item in fit_ids],
            [rows_by_id[item] for item in query_ids],
            schema=feature_schema,
        )
        if set(preds) != set(query_ids):
            raise ValueError(f"D2 OOF predictions do not match original fold {fold_id}")
        if set(d2_oof) & set(preds):
            raise ValueError("D2 OOF ID was predicted more than once")
        d2_oof.update(preds)
        d2_fit_audits.append({"outer_fold": fold_id, **audit})
    d2_val, d2_val_audit = fit_predict_no_reference(
        [rows_by_id[item] for item in sorted(train_ids)],
        [rows_by_id[item] for item in sorted(val_ids)],
        schema=feature_schema,
    )
    if set(d2_oof) != train_ids or set(d2_val) != val_ids:
        raise ValueError("D2 full-F2 outer OOF/validation coverage is incomplete")

    predictions = {
        "train_oof": {"U0": u0_oof, "D1_REFERENCE_ONLY": d1_oof, "D2_MINUS_REFERENCE": d2_oof},
        "validation": {"U0": u0_val, "D1_REFERENCE_ONLY": d1_val, "D2_MINUS_REFERENCE": d2_val},
    }
    ids_by_population = {"train_oof": sorted(train_ids), "validation": sorted(val_ids)}
    rowmap_by_population = {"train_oof": train_rows, "validation": val_rows}
    metrics = {
        population: _split_metrics(ids_by_population[population], rowmap_by_population[population], prediction_maps)
        for population, prediction_maps in predictions.items()
    }
    u0_oof_mape = metrics["train_oof"]["U0"]["row_weighted"]["MAPE_pct"]
    u0_val_mape = metrics["validation"]["U0"]["row_weighted"]["MAPE_pct"]
    if abs(u0_oof_mape - EXPECTED_U0_MAPE["train_oof"]) > 1e-8 or abs(u0_val_mape - EXPECTED_U0_MAPE["validation"]) > 1e-8:
        raise ValueError("Reused pinned U0 predictions do not reproduce the expected baseline MAPE")
    d1_val_mape = metrics["validation"]["D1_REFERENCE_ONLY"]["row_weighted"]["MAPE_pct"]
    historical_reference_anchor_parity = abs(d1_val_mape - EXPECTED_REFERENCE_ONLY_VALIDATION_MAPE) <= 1e-8

    bootstrap = {}
    for population in ("train_oof", "validation"):
        ids = ids_by_population[population]
        actual = np.asarray([float(rowmap_by_population[population][item]["asking_price_vnd"]) for item in ids])
        clusters = np.asarray([str(rowmap_by_population[population][item]["property_cluster_id"]) for item in ids], dtype=object)
        prediction_vectors = {name: np.asarray([mapping[item] for item in ids], dtype=float) for name, mapping in predictions[population].items()}
        bootstrap[population] = _paired_cluster_bootstrap(actual, clusters, prediction_vectors, population=population)

    fit_ids_by_fold = {
        int(fold["fold"]): [str(item) for item in fold["fit_ids"]]
        for fold in fold_manifest["folds"]
    }
    slices: list[dict[str, Any]] = []
    cross_tabs: list[dict[str, Any]] = []
    slice_definitions = None
    for population in ("train_oof", "validation"):
        rowmap = rowmap_by_population[population]
        original = base_oof if population == "train_oof" else base_val
        population_slices, population_cross, defs = build_slices(
            population,
            ids_by_population[population],
            rowmap,
            original,
            predictions[population],
            fold_by_id,
            fit_ids_by_fold,
            train_rows,
        )
        slices.extend(population_slices)
        cross_tabs.extend(population_cross)
        slice_definitions = defs

    # Re-index reference provenance for a fixed U0 level/support -> D1 transition table.
    reference_records_by_population = {
        "train_oof": {row["observation_id"]: row for row in outer_refs},
        "validation": {row["observation_id"]: row for row in validation_refs},
    }
    flow_rows = []
    for population in ("train_oof", "validation"):
        grouped: dict[tuple[str, str, str, str], int] = defaultdict(int)
        base = base_oof if population == "train_oof" else base_val
        refs = reference_records_by_population[population]
        for observation_id in ids_by_population[population]:
            grouped[(
                str(base[observation_id].get("reference_fallback_level") or "unavailable"),
                _support_bin(base[observation_id].get("reference_support_clusters")),
                str(refs[observation_id].get("reference_fallback_level") or "unavailable"),
                str(rowmap_by_population[population][observation_id].get("city") or "UNKNOWN"),
            )] += 1
        for (old, support, new, city), count in sorted(grouped.items()):
            flow_rows.append({
                "population": population,
                "original_u0_reference_level": old,
                "original_u0_support_bin": support,
                "d1_reference_level": new,
                "city": city,
                "N": count,
                "small_n_caveat": count < 30,
            })

    residual_patterns = []
    for population in ("train_oof", "validation"):
        residual_patterns.extend(_residual_patterns(
            population,
            ids_by_population[population],
            rowmap_by_population[population],
            base_oof if population == "train_oof" else base_val,
            reference_records_by_population[population],
        ))
    candidate_gate = _gate(metrics, bootstrap, slices, historical_reference_anchor_parity)
    leaderboard_rows = _leaderboard(metrics, bootstrap)

    # Per-row predictions join only pinned train/validation labels and reused U0 outputs.
    prediction_records = {"train_oof": [], "validation": []}
    for population in ("train_oof", "validation"):
        rowmap = rowmap_by_population[population]
        basemap = base_oof if population == "train_oof" else base_val
        refmap = reference_records_by_population[population]
        for observation_id in ids_by_population[population]:
            row = rowmap[observation_id]
            base = basemap[observation_id]
            ref = refmap[observation_id]
            for variant in ("U0", "D1_REFERENCE_ONLY", "D2_MINUS_REFERENCE"):
                record = {
                    "variant": variant,
                    "population": population,
                    "partition": str(row["partition"]),
                    "observation_id": observation_id,
                    "property_cluster_id": str(row["property_cluster_id"]),
                    "source_listing_id": str(row["source_listing_id"]),
                    "outer_fold": fold_by_id[observation_id] if population == "train_oof" else None,
                    "city": str(row["city"]),
                    "asking_price_vnd": float(row["asking_price_vnd"]),
                    "prediction_vnd": float(predictions["train_oof" if population == "train_oof" else "validation"][variant][observation_id]),
                    "area_m2": float(row["area_m2"]),
                    "original_u0_reference_level": str(base.get("reference_fallback_level") or "unavailable"),
                    "original_u0_reference_support_clusters": int(base.get("reference_support_clusters") or 0),
                    "original_u0_geo_scope": str(base.get("geo_scope") or "unknown"),
                    "d1_reference_level": str(ref.get("reference_fallback_level") or "unavailable"),
                    "d1_reference_support_clusters": int(ref.get("reference_support_clusters") or 0),
                    "d1_reference_price_vnd": float(ref.get("reference_total_price_vnd")),
                    "d1_query_ref_log": float(ref.get("query_ref_log") or ref.get("training_ref_log")),
                    "d2_no_target_reference_features": variant == "D2_MINUS_REFERENCE",
                    "prediction_source": "pinned_06c_U0_reused" if variant == "U0" else "TASK10_fit",
                }
                prediction_records[population].append(record)

    expected_ids = {"train_oof": train_ids, "validation": val_ids}
    expected_variants = {"U0", "D1_REFERENCE_ONLY", "D2_MINUS_REFERENCE"}
    for population, records in prediction_records.items():
        for variant in expected_variants:
            subset = [record for record in records if record["variant"] == variant]
            if len(subset) != len(expected_ids[population]) or {record["observation_id"] for record in subset} != expected_ids[population]:
                raise ValueError(f"Output prediction schema/IDs are incomplete for {population}/{variant}")
            for record in subset:
                source = (base_oof if population == "train_oof" else base_val)[record["observation_id"]]
                if float(record["asking_price_vnd"]) != float(source["asking_price_vnd"]):
                    raise ValueError(f"Output target changed for {population}/{variant}/{record['observation_id']}")
                if population == "train_oof" and int(record["outer_fold"]) != int(source["fold"]):
                    raise ValueError(f"Output outer fold changed for {record['observation_id']}")
    crossfit_keys = [(item["outer_fold"], item["inner_fold"], item["observation_id"]) for item in training_refs]
    outer_keys = [(item["outer_fold"], item["observation_id"]) for item in outer_refs]
    if len(crossfit_keys) != len(set(crossfit_keys)) or len(outer_keys) != len(set(outer_keys)):
        raise ValueError("Reference artifacts contain duplicate fold/observation keys")
    if {item["observation_id"] for item in outer_refs} != train_ids or {item["observation_id"] for item in validation_refs} != val_ids:
        raise ValueError("Outer/validation reference artifact IDs differ from the pinned populations")

    # Input-pinned historical anchor and baseline-reuse checks.
    historical_metric_value = float(preflight["historical_reference"]["validation_MAPE_pct"])
    if abs(historical_metric_value - EXPECTED_REFERENCE_ONLY_VALIDATION_MAPE) > 1e-8:
        raise ValueError("Pinned historical reference-only leaderboard anchor could not be verified")

    baseline_reuse_parity = {
        "status": "PASS",
        "D0": {
            "source_train_oof_sha256": PINNED["train_oof_predictions"],
            "source_validation_sha256": PINNED["validation_predictions"],
            "train_oof_N": len(u0_oof),
            "validation_N": len(u0_val),
            "train_oof_MAPE_pct": u0_oof_mape,
            "validation_MAPE_pct": u0_val_mape,
            "expected_train_oof_MAPE_pct": EXPECTED_U0_MAPE["train_oof"],
            "expected_validation_MAPE_pct": EXPECTED_U0_MAPE["validation"],
            "prediction_reused_without_refit": True,
            "prediction_rows_copied_from_pinned_source": True,
            "no_new_U0_feature_engine": True,
        },
        "baseline_id_fold_target_matches": True,
        "historical_reference_only_validation": {
            "observed_MAPE_pct": d1_val_mape,
            "historical_anchor_MAPE_pct": historical_metric_value,
            "tolerance_pp": 1e-8,
            "parity": historical_reference_anchor_parity,
            "contract_drift_note": None if historical_reference_anchor_parity else "Investigate same-listing exclusion/reference contract before interpreting D1; historical anchor was not changed.",
        },
    }

    fold_reference_contract = {
        "schema_version": "task10-fold-reference-contract-v1",
        "task_id": TASK_ID,
        "baseline_run": str(BASELINE_REL).replace("\\", "/"),
        "baseline_manifest_sha256": PINNED["baseline_manifest"],
        "fold_manifest_sha256": PINNED["fold_manifest"],
        "outer_fold_contract": "Exact fit_ids/oof_ids from pinned 05b; no new split",
        "reference_pool_contract": {
            "hierarchy": "project -> city_district -> city -> global",
            "representative_cluster_rule": reference_features.REPRESENTATIVE_CLUSTER_RULE,
            "smoothing_strength": REFERENCE_SMOOTHING,
            "training_reference_for_residuals": "inner OOF within each outer-fit; deterministic hash(seed:property_cluster_id), at most five cluster folds; excludes query property cluster and source_listing_id revisions",
            "outer_query_reference": "outer-fit rows only; excludes query property_cluster_id and all same source_listing_id revisions; query targets absent",
            "validation_query_reference": "pinned train rows only; excludes query property_cluster_id and all same source_listing_id revisions; validation targets absent",
            "support": "unique property_cluster_id counts within reference pool at selected hierarchy level",
        },
        "raw_f2_feature_schema": {
            "numeric_count": 22,
            "categorical_count": 11,
            "feature_set": F2_FEATURE_SET,
            "raw_fields": [*_feature_columns(F2_FEATURE_SET)[0], *_feature_columns(F2_FEATURE_SET)[1]],
        },
        "d2_removal_dictionary": feature_schema,
        "outer_and_inner_fold_audits": reference_audit,
        "training_ref_log_definition": "natural log of cross-fitted area_m2 * reference_ppsqm; available for future residual target construction, never a D2 input",
        "query_ref_log_definition": "natural log of outer-query or validation area_m2 * reference_ppsqm; queries have no target in reference inputs",
        "test_partition_loaded": False,
        "test_targets_used": False,
    }
    fold_reference_contract["contract_sha256"] = canonical_sha256(fold_reference_contract)

    metrics_output = {
        "schema_version": "task10-metrics-v1",
        "metric_definitions": {
            "MAPE": "mean(abs(prediction - actual) / actual) * 100",
            "MdAPE": "median absolute percentage error, percent",
            "MAE": "mean absolute error, VND",
            "MdAE": "median absolute error, VND",
            "R2": "coefficient of determination; null for constant actuals",
            "p90_p95_p99_max": "uncapped absolute percentage error quantiles/maximum, percent",
            "within10_20_30": "percentage with absolute percentage error at most 10/20/30",
            "equal_cluster_weighted": "each property_cluster_id has equal total weight; rows within cluster share weight",
        },
        "metrics": metrics,
        "slices": slices,
        "original_fallback_support_city_cross_tab": cross_tabs,
        "slice_definitions": slice_definitions,
        "paired_cluster_bootstrap": bootstrap,
        "residual_patterns": residual_patterns,
        "research_candidate_gate": candidate_gate,
    }
    experiment_registry = {
        "schema_version": "task10-preregistered-experiment-registry-v1",
        "status": "fixed_before_fit_in_task_prompt",
        "primary_population": {"train_oof": 4072, "validation": 949},
        "outer_folds": "exact pinned 05b fit_ids/oof_ids",
        "validation_role": "apply each train-fit model and report; do not use to tune or reselect",
        "variants": [
            {"id": "D0_U0", "method": "reuse exact pinned 06c U0 OOF/validation predictions", "fit_new_model": False, "feature_set": F2_FEATURE_SET},
            {"id": "D1_REFERENCE_ONLY", "method": "area_m2 * reference_ppsqm; no learned estimator; smoothing_strength=0", "fit_new_model": False, "reference_pools": "outer-fit for OOF queries; train only for validation; inner OOF references exported for future residual task"},
            {"id": "D2_MINUS_REFERENCE", "method": "full F2 LightGBM log-price after removing all four reference fields/representations and their missing flags", "fit_new_model": True, "feature_set": F2_FEATURE_SET, "lightgbm_config": MODEL_CONFIG, "seed": MODEL_SEED, "no_tuning": True},
        ],
        "primary_metrics": ["MAPE", "MdAPE", "MAE", "MdAE", "R2", "p90_APE", "p95_APE", "p99_APE", "max_APE", "within10", "within20", "within30"],
        "paired_cluster_bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED, "populations_separate": True},
        "forbidden_in_this_run": ["test targets", "test predictions", "calibration", "blend", "reference smoothing search", "feature tuning", "official adoption"],
    }

    reference_pool_delta = {
        "schema_version": "task10-reference-pool-delta-v1",
        "smoothing_strength": REFERENCE_SMOOTHING,
        "d1_validation_anchor_MAPE_pct": d1_val_mape,
        "historical_reference_only_anchor_MAPE_pct": EXPECTED_REFERENCE_ONLY_VALIDATION_MAPE,
        "reference_level_flow": flow_rows,
        "original_u0_reference_level_support_city_error_cross_tab": cross_tabs,
        "u0_vs_d1_vs_d2_metrics": metrics,
        "u0_to_d1_reference_flow_only": True,
        "causal_interpretation": "Reference fitting and estimator feature set are part of the experiment; slice differences do not identify a causal mechanism.",
    }

    started_at = utc_text(started)
    finished_at = utc_now()
    duration = time.perf_counter() - start_clock
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing TASK10 run: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    # Output payloads are finite JSON; all hashes refer to the exact bytes written below.
    write_json(output_dir / "train_oof_predictions.json", {"schema_version": "task10-predictions-v1", "partition_scope": ["train"], "target_included": True, "records": prediction_records["train_oof"]})
    write_json(output_dir / "validation_predictions.json", {"schema_version": "task10-predictions-v1", "partition_scope": ["validation"], "target_included": True, "records": prediction_records["validation"]})
    write_json(output_dir / "cross_fitted_training_reference_features.json", {"schema_version": "task10-crossfit-reference-features-v1", "key": ["outer_fold", "inner_fold", "observation_id"], "records": training_refs})
    write_json(output_dir / "outer_query_reference_features.json", {"schema_version": "task10-outer-query-reference-features-v1", "key": ["outer_fold", "observation_id"], "records": outer_refs})
    write_json(output_dir / "validation_query_reference_features.json", {"schema_version": "task10-validation-query-reference-features-v1", "key": ["observation_id"], "records": validation_refs})
    write_json(output_dir / "fold_reference_contract.json", fold_reference_contract)
    write_json(output_dir / "baseline_reuse_parity.json", baseline_reuse_parity)
    write_json(output_dir / "experiment_registry.json", experiment_registry)
    write_json(output_dir / "metrics_same_population.json", metrics_output)
    write_json(output_dir / "paired_cluster_bootstrap.json", bootstrap)
    write_json(output_dir / "reference_pool_delta.json", reference_pool_delta)
    write_json(output_dir / "checks.json", {
        "schema_version": "task10-checks-v1",
        "input_pins_match": True,
        "baseline_code_pins_match": True,
        "target_scrubbing_loader_pinned": True,
        "train_rows": len(train_ids),
        "validation_rows": len(val_ids),
        "test_rows_loaded": 0,
        "test_targets_decoded": False,
        "baseline_id_fold_target_matches": True,
        "outer_cluster_listing_isolation": True,
        "inner_cluster_listing_isolation": True,
        "query_target_absent_from_reference_inputs": True,
        "d0_reuse_parity": baseline_reuse_parity["status"],
        "d1_historical_reference_validation_anchor_parity": historical_reference_anchor_parity,
        "d2_reference_removed_from_raw_matrix": True,
        "d2_reference_missing_indicators_removed": True,
        "official_model_changed": False,
        "test_artifacts_read": False,
        "load_audit": load_audit,
        "reference_audit": reference_audit,
        "d2_fit_audits": d2_fit_audits,
        "d2_validation_fit_audit": d2_val_audit,
    })
    write_json(output_dir / "limitations.json", {
        "scope": "full-F2 reference diagnostics on existing train/validation only",
        "target": "asking price, not transaction price",
        "validation_status": "historically viewed across multiple rounds; not independent confirmation",
        "reference_only_anchor": "The 11.544300616482744% validation value is a historical anchor; the new nested train OOF fills a prior evidence gap.",
        "d2_interpretation": "D2 removes target-derived reference fields from X while retaining project identity/category and project cluster support; it is not an unseen-project model.",
        "causality": "This ablation does not prove reference features caused an observed accuracy difference; other fit-pool/model interactions remain possible.",
        "small_n": "City/reference-level cells with N below 30 are descriptive only; confidence intervals are not a ranking guarantee.",
        "no_test": "Test labels, test artifacts, and test predictions were not loaded or used.",
        "adoption": "Research candidate gate only. Official model adoption has not occurred; a fresh deployment-relevant holdout remains required.",
    })

    with (output_dir / "overall_leaderboard.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(leaderboard_rows[0]))
        writer.writeheader()
        writer.writerows(leaderboard_rows)
    city_rows = [row for row in slices if row["slice"] == "city"]
    with (output_dir / "city_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        columns = ["population", "city", "N", "clusters", "small_n_caveat", "variant", "MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "R2", "p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within_10_pct", "within_20_pct", "within_30_pct", "cluster_weighted_MAPE_pct", "cluster_weighted_MdAPE_pct", "cluster_weighted_MAE_vnd", "cluster_weighted_MdAE_vnd", "cluster_weighted_R2", "cluster_weighted_p90_APE_pct", "cluster_weighted_p95_APE_pct", "cluster_weighted_p99_APE_pct", "cluster_weighted_max_APE_pct", "cluster_weighted_within_10_pct", "cluster_weighted_within_20_pct", "cluster_weighted_within_30_pct"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for item in city_rows:
            for variant, by_weight in item["metrics"].items():
                writer.writerow({
                    "population": item["population"], "city": item["value"], "N": item["N"],
                    "clusters": by_weight["clusters"], "small_n_caveat": item["small_n_caveat"],
                    "variant": variant, **by_weight["row_weighted"],
                    **{f"cluster_weighted_{key}": value for key, value in by_weight["equal_cluster_weighted"].items()},
                })

    summary = {
        "schema_version": "task10-summary-v1",
        "status": "completed_diagnostic_research_only",
        "task_id": TASK_ID,
        "run_id": run_id,
        "output_dir": str(output_dir.relative_to(ROOT)),
        "baseline_run": str(BASELINE_REL).replace("\\", "/"),
        "baseline_manifest_sha256": PINNED["baseline_manifest"],
        "fold_manifest_sha256": PINNED["fold_manifest"],
        "train_oof_N": len(train_ids),
        "validation_N": len(val_ids),
        "D0_U0_train_oof_MAPE_pct": u0_oof_mape,
        "D0_U0_validation_MAPE_pct": u0_val_mape,
        "D1_reference_only_train_oof_MAPE_pct": metrics["train_oof"]["D1_REFERENCE_ONLY"]["row_weighted"]["MAPE_pct"],
        "D1_reference_only_validation_MAPE_pct": d1_val_mape,
        "D1_minus_U0_train_oof_MAPE_pp": metrics["train_oof"]["D1_REFERENCE_ONLY"]["row_weighted"]["MAPE_pct"] - u0_oof_mape,
        "D1_minus_U0_validation_MAPE_pp": d1_val_mape - u0_val_mape,
        "D2_minus_reference_train_oof_MAPE_pct": metrics["train_oof"]["D2_MINUS_REFERENCE"]["row_weighted"]["MAPE_pct"],
        "D2_minus_reference_validation_MAPE_pct": metrics["validation"]["D2_MINUS_REFERENCE"]["row_weighted"]["MAPE_pct"],
        "D1_historical_validation_anchor_parity": historical_reference_anchor_parity,
        "research_candidate_gate": candidate_gate,
        "official_model_changed": False,
        "test_targets_used": False,
        "started_at_utc": started_at,
        "finished_at_utc": utc_text(finished_at),
        "runtime_seconds": duration,
    }
    write_json(output_dir / "summary.json", summary)
    report_text = (
        f"TASK10 reference diagnostics — {run_id}\n"
        f"Baseline: U0 OOF {u0_oof_mape:.9f}% (N={len(train_ids)}), validation {u0_val_mape:.9f}% (N={len(val_ids)}).\n"
        f"D1 reference-only: OOF {metrics['train_oof']['D1_REFERENCE_ONLY']['row_weighted']['MAPE_pct']:.9f}%, validation {d1_val_mape:.9f}% (validation gap vs U0={d1_val_mape - u0_val_mape:+.9f} pp; historical anchor parity={historical_reference_anchor_parity}).\n"
        f"D2 full F2 minus reference: OOF {metrics['train_oof']['D2_MINUS_REFERENCE']['row_weighted']['MAPE_pct']:.9f}%, validation {metrics['validation']['D2_MINUS_REFERENCE']['row_weighted']['MAPE_pct']:.9f}%.\n"
        "D2 retains project identity/category and is not an unseen-project model. Validation is not independent confirmation. No test targets or test artifacts were used; the official model was not changed.\n"
    )
    (output_dir / "report.txt").write_text(report_text, encoding="utf-8")
    report_html = "<!doctype html><html lang=\"vi\"><meta charset=\"utf-8\"><title>TASK10 reference diagnostics</title><body><h1>TASK10 — Reference diagnostics</h1><pre>" + html.escape(report_text) + "</pre><p>Metric details, slices, fold isolation and limitations are in the accompanying JSON/CSV artifacts.</p></body></html>\n"
    (output_dir / "report.html").write_text(report_html, encoding="utf-8")

    # Handoff is immutable per run and pins its exact downstream contract.
    output_names = [
        "train_oof_predictions.json", "validation_predictions.json",
        "cross_fitted_training_reference_features.json", "outer_query_reference_features.json",
        "validation_query_reference_features.json", "fold_reference_contract.json",
        "baseline_reuse_parity.json", "experiment_registry.json", "metrics_same_population.json", "paired_cluster_bootstrap.json",
        "reference_pool_delta.json", "overall_leaderboard.csv", "city_metrics.csv",
        "summary.json", "checks.json", "limitations.json", "report.txt", "report.html",
    ]
    output_hashes = {name: {"sha256": sha256_file(output_dir / name), "bytes": (output_dir / name).stat().st_size} for name in output_names}
    handoff_output = {
        "schema_version": "task10-handoff-v1",
        "status": "ready_for_tasks_11_12_13",
        "task_id": TASK_ID,
        "run_id": run_id,
        "output_dir": str(output_dir.relative_to(ROOT)),
        "fold_reference_contract": {
            "path": "fold_reference_contract.json",
            **output_hashes["fold_reference_contract.json"],
        },
        "cross_fitted_training_reference_features": {
            "path": "cross_fitted_training_reference_features.json",
            **output_hashes["cross_fitted_training_reference_features.json"],
        },
        "outer_query_reference_features": {"path": "outer_query_reference_features.json", **output_hashes["outer_query_reference_features.json"]},
        "validation_query_reference_features": {"path": "validation_query_reference_features.json", **output_hashes["validation_query_reference_features.json"]},
        "baseline_reuse_parity": {"path": "baseline_reuse_parity.json", **output_hashes["baseline_reuse_parity.json"]},
        "experiment_registry": {"path": "experiment_registry.json", **output_hashes["experiment_registry.json"]},
        "train_oof_predictions": {"path": "train_oof_predictions.json", **output_hashes["train_oof_predictions.json"]},
        "validation_predictions": {"path": "validation_predictions.json", **output_hashes["validation_predictions.json"]},
        "input_baseline_manifest_sha256": PINNED["baseline_manifest"],
        "input_fold_manifest_sha256": PINNED["fold_manifest"],
        "train_rows": len(train_ids),
        "validation_rows": len(val_ids),
        "test_targets_used": False,
        "official_model_changed": False,
    }
    write_json(output_dir / "handoff.json", handoff_output)
    output_hashes["handoff.json"] = {"sha256": sha256_file(output_dir / "handoff.json"), "bytes": (output_dir / "handoff.json").stat().st_size}

    # Verify all produced payload hashes before emitting the final manifest.
    output_checks = []
    for name, meta in output_hashes.items():
        if name == "checks.json":
            continue  # Its final SHA is recorded in manifest.json to avoid a self-hash cycle.
        actual = sha256_file(output_dir / name)
        output_checks.append({"path": name, "expected_sha256": meta["sha256"], "observed_sha256": actual, "match": actual == meta["sha256"]})
    if not all(item["match"] for item in output_checks):
        raise ValueError("TASK10 output hash self-check failed")
    checks_payload = read_json(output_dir / "checks.json")
    checks_payload["output_hashes_match"] = True
    checks_payload["output_hash_checks"] = output_checks
    write_json(output_dir / "checks.json", checks_payload)
    output_hashes["checks.json"] = {"sha256": sha256_file(output_dir / "checks.json"), "bytes": (output_dir / "checks.json").stat().st_size}

    script_path = ROOT / "scripts/run_luna_10_reference_diagnostics.py"
    module_path = Path(__file__).resolve()
    task_code = {
        str(module_path.relative_to(ROOT)): {"sha256": sha256_file(module_path)},
        str(script_path.relative_to(ROOT)): {"sha256": sha256_file(script_path)},
    }
    output_hashes = {name: {"sha256": sha256_file(output_dir / name), "bytes": (output_dir / name).stat().st_size} for name in output_names + ["handoff.json", "checks.json"]}
    manifest = {
        "schema_version": "task10-reference-diagnostics-manifest-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "completed_diagnostic_research_only",
        "created_at_utc": utc_text(finished_at),
        "command": {"argv": list(sys.argv), "display": shlex.join(sys.argv)},
        "runtime_seconds": duration,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": _package_version("scikit-learn"),
            "lightgbm": _package_version("lightgbm"),
            "scipy": _package_version("scipy"),
        },
        "model_config": {
            "family": "lightgbm_log",
            **MODEL_CONFIG,
            "random_state": MODEL_SEED,
            "target_transform": "natural_log asking_price_vnd; inverse exp to VND",
            "smoothing_strength": REFERENCE_SMOOTHING,
        },
        "fold_manifest_sha256": PINNED["fold_manifest"],
        "outer_fold_ids": [{"fold": int(f["fold"]), "fit_ids_sha256": f["fit_ids_sha256"], "oof_ids_sha256": f["oof_ids_sha256"]} for f in fold_manifest["folds"]],
        "inputs": input_hashes,
        "code_fingerprint": {"inherited_baseline_code": code_pins, "task_code": task_code},
        "feature_contract": {
            "feature_set": F2_FEATURE_SET,
            "d0_feature_engine": "not invoked; U0 predictions reused",
            "d2_raw_numeric_fields": feature_schema["retained_numeric_fields"],
            "d2_raw_categorical_fields": feature_schema["retained_categorical_fields"],
            "d2_missing_indicators": feature_schema["retained_numeric_fields"],
            "d2_matrix_dtype": "object",
            "d2_removal_dictionary": feature_schema,
            "transformed_feature_order_by_fit": d2_fit_audits,
            "validation_transformed_feature_order": d2_val_audit["transformed_feature_names"],
        },
        "config_and_provenance": {
            "train_rows": len(train_ids),
            "train_clusters": EXPECTED_COUNTS["train_clusters"],
            "validation_rows": len(val_ids),
            "validation_clusters": EXPECTED_COUNTS["validation_clusters"],
            "test_partition_loaded": False,
            "test_targets_used": False,
            "target_type": "asking price, not transaction price",
        },
        "outputs": output_hashes,
        "checks": {
            "all_output_hashes_match": True,
            "baseline_reuse_parity": baseline_reuse_parity["status"],
            "d1_historical_reference_anchor_parity": historical_reference_anchor_parity,
            "cluster_listing_isolation": True,
            "test_targets_used": False,
            "official_model_changed": False,
        },
        "limitations": [
            "Validation has been viewed in multiple rounds and is not independent confirmation.",
            "D2 retains project identity/category, so it is not an unseen-project model.",
            "Reference-only/no-reference score differences do not by themselves establish a causal mechanism.",
        ],
    }
    write_json(output_dir / "manifest.json", manifest)
    return output_dir


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run TASK10 full-F2 reference diagnostics")
    parser.add_argument("--run-id", help="Optional unique output run identifier")
    args = parser.parse_args(argv)
    output_dir = execute(args.run_id)
    print(f"TASK10 completed: {output_dir.relative_to(ROOT)}")
    print(f"Manifest SHA256: {sha256_file(output_dir / 'manifest.json')}")
    summary = read_json(output_dir / "summary.json")
    print(f"U0 OOF/validation MAPE: {summary['D0_U0_train_oof_MAPE_pct']:.9f}% / {summary['D0_U0_validation_MAPE_pct']:.9f}%")
    print(f"D1 reference-only OOF/validation MAPE: {summary['D1_reference_only_train_oof_MAPE_pct']:.9f}% / {summary['D1_reference_only_validation_MAPE_pct']:.9f}%")
    print(f"D2 minus-reference OOF/validation MAPE: {summary['D2_minus_reference_train_oof_MAPE_pct']:.9f}% / {summary['D2_minus_reference_validation_MAPE_pct']:.9f}%")
    return 0


__all__ = ["execute", "main", "metric_dict", "no_reference_feature_schema"]
