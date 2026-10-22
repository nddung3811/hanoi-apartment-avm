"""Execute TASK14 ALL vs SUPPORTED on the pinned full-F2 cohort."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling import geo_features_v3, snapshot_features_v3, snapshot_protocol_v3
from avm.modeling import luna_14_market_scope as market_scope


TASK_PACKAGE = ROOT / "reports/avm/coordination_v115/luna_research_plan/run_20261009_market_scope"
BASELINE_DIR = ROOT / "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
FOLD_PATH = ROOT / "reports/avm/coordination_v115/luna_delivery/TASK_05b_contract/run_20261008T220000Z/fold_manifest.json"
ADAPTED_PATH = ROOT / "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"
GEO_OVERLAY_PATH = ROOT / "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/geo_overlay.json"
EXPORT_MAP_PATH = ROOT / "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"
OUTPUT_ROOT = ROOT / "reports/avm/coordination_v115/luna_delivery/14_market_scope_comparison"

EXPECTED_PACKAGE_HASHES = {
    "handoff.json": "b9b9c31fc8e2bc21adb176d8702662b092c25addaaf4e043a04e034117e65aeb",
    "market_scope_contract.json": "4da3ab56c8c0c59d55e5c91c33fcdaa95cac7c6926a3a2d5a1d675f158f6fb65",
    "manifest.json": "71b90ae9aa0e1fa4141663dcc3895cc459f79bde8ad9e004ee210a0cdd9de238",
}
EXPECTED_BASELINE_HASHES = {
    "manifest.json": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "fold_manifest.json": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "train_oof_predictions.json": "9dac35d5e6340dc8df6146115ac2e02e6f6ddd81a2d91e5527bea652a73f223f",
    "validation_predictions.json": "9447e6a3ef7edec9f3c34408389ce0cbe1fb67460c7d39b782689d6066d4a80e",
}
EXPECTED_U0_METRICS = {
    "train_oof": {"N": 4072, "MAPE_pct": 11.804843363940046},
    "validation": {"N": 949, "MAPE_pct": 10.585980416939343},
}
EXPECTED_COUNTS = {
    "ALL": {"train": 4072, "train_clusters": 3921, "validation": 949},
    "SUPPORTED": {
        "train": 3753,
        "train_clusters": 3603,
        "validation": 876,
        "validation_clusters": 833,
    },
    "SPARSE": {"train": 319, "train_clusters": 318, "validation": 73},
}
EXPECTED_THRESHOLD = 100
AREA_TAIL_QUANTILE = 0.90
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_text(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_json(path: Path, value: Any) -> None:
    safe = json_safe(value)
    path.write_text(
        json.dumps(safe, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


class JsonByteReader:
    """Small JSON scanner that decodes only records whose IDs are requested."""

    _STRUCTURAL = re.compile(rb'["{}\[\]\\]')

    def __init__(self, handle: Any) -> None:
        self.handle = handle
        self.buffer = b""
        self.position = 0

    def _fill(self) -> bool:
        self.buffer = self.handle.read(65536)
        self.position = 0
        return bool(self.buffer)

    def peek(self) -> int | None:
        while self.position >= len(self.buffer):
            if not self._fill():
                return None
        return self.buffer[self.position]

    def take(self) -> int | None:
        value = self.peek()
        if value is not None:
            self.position += 1
        return value

    def skip_ws(self) -> None:
        while self.peek() in (9, 10, 13, 32):
            self.position += 1

    def expect(self, byte: int) -> None:
        self.skip_ws()
        value = self.take()
        if value != byte:
            raise ValueError(f"Pinned JSON structure changed: expected byte {byte}, got {value}")

    def read_string(self) -> str:
        self.skip_ws()
        if self.take() != 34:
            raise ValueError("Pinned JSON string expected")
        raw = bytearray(b'"')
        escaped = False
        while True:
            value = self.take()
            if value is None:
                raise ValueError("Unexpected end of JSON string")
            raw.append(value)
            if escaped:
                escaped = False
            elif value == 92:
                escaped = True
            elif value == 34:
                return str(json.loads(raw.decode("utf-8")))

    def read_balanced(self, first: int) -> bytes:
        if first not in (123, 91):
            raise ValueError("JSON object or array expected")
        stack = [first]
        raw = bytearray([first])
        in_string = False
        escaped = False
        while stack:
            while self.position >= len(self.buffer):
                if not self._fill():
                    raise ValueError("Unexpected end of JSON object/array")
            chunk = self.buffer[self.position :]
            last = 0
            completed = False
            for match in self._STRUCTURAL.finditer(chunk):
                value = match.group(0)[0]
                if in_string:
                    if escaped:
                        escaped = False
                    elif value == 92:
                        escaped = True
                    elif value == 34:
                        in_string = False
                else:
                    if value == 34:
                        in_string = True
                    elif value in (123, 91):
                        stack.append(value)
                    elif value in (125, 93):
                        if not stack:
                            raise ValueError("Unexpected JSON closing delimiter")
                        expected = 123 if value == 125 else 91
                        if stack[-1] != expected:
                            raise ValueError("Mismatched JSON delimiter")
                        stack.pop()
                        if not stack:
                            last = match.end()
                            completed = True
                            break
                last = match.end()
            if completed:
                raw.extend(chunk[:last])
                self.position += last
                return bytes(raw)
            raw.extend(chunk)
            self.position = len(self.buffer)

    def read_raw_value(self) -> bytes:
        self.skip_ws()
        first = self.peek()
        if first is None:
            raise ValueError("Unexpected end of JSON value")
        if first in (123, 91):
            self.position += 1
            return self.read_balanced(first)
        if first == 34:
            self.position += 1
            raw = bytearray(b'"')
            escaped = False
            while True:
                value = self.take()
                if value is None:
                    raise ValueError("Unexpected end of JSON string")
                raw.append(value)
                if escaped:
                    escaped = False
                elif value == 92:
                    escaped = True
                elif value == 34:
                    return bytes(raw)
        raw = bytearray()
        while True:
            value = self.peek()
            if value is None or value in (9, 10, 13, 32, 44, 125, 93):
                return bytes(raw)
            raw.append(value)
            self.position += 1


def selected_records(path: Path, requested_ids: set[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read the records array while decoding only the contract-listed train/val IDs."""
    found: dict[str, dict[str, Any]] = {}
    total_records = 0
    in_records = False
    with path.open("rb") as handle:
        reader = JsonByteReader(handle)
        reader.expect(123)
        while True:
            reader.skip_ws()
            if reader.peek() == 125:
                reader.take()
                break
            key = reader.read_string()
            reader.expect(58)
            if key != "records":
                reader.read_raw_value()
            else:
                in_records = True
                reader.expect(91)
                while True:
                    reader.skip_ws()
                    if reader.peek() == 93:
                        reader.take()
                        break
                    raw = reader.read_raw_value()
                    total_records += 1
                    matches = re.findall(rb'"observation_id"\s*:\s*"([^"\\]*)"', raw)
                    if len(matches) != 1:
                        raise ValueError(f"Could not safely identify record ID in {path}")
                    observation_id = matches[0].decode("utf-8")
                    if observation_id in requested_ids:
                        record = json.loads(raw.decode("utf-8"))
                        if not isinstance(record, dict) or str(record.get("observation_id")) != observation_id:
                            raise ValueError(f"Requested record ID mismatch: {observation_id}")
                        if observation_id in found:
                            raise ValueError(f"Duplicate requested observation ID: {observation_id}")
                        found[observation_id] = record
                    reader.skip_ws()
                    delimiter = reader.take()
                    if delimiter == 93:
                        break
                    if delimiter != 44:
                        raise ValueError("Pinned JSON records array delimiter changed")
                break
            reader.skip_ws()
            delimiter = reader.take()
            if delimiter == 125:
                break
            if delimiter != 44:
                raise ValueError("Pinned JSON root object delimiter changed")
    if not in_records:
        raise ValueError(f"Pinned JSON has no records array: {path}")
    missing = requested_ids - set(found)
    if missing:
        raise ValueError(f"Input is missing {len(missing)} requested records; first={sorted(missing)[0]}")
    return [found[item] for item in sorted(requested_ids)], {
        "total_records_scanned": total_records,
        "requested_records_decoded": len(found),
        "nonrequested_records_not_decoded": total_records - len(found),
    }


def _normal_path(value: str) -> str:
    return value.replace("\\", "/").lstrip("./")


def _export_fallback(source_relative: str, expected_sha256: str) -> tuple[Path, dict[str, Any]]:
    """Resolve an explicitly pinned export only after a direct EPERM."""
    payload = read_json(EXPORT_MAP_PATH)
    exports = payload.get("exports")
    if not isinstance(exports, dict):
        raise ValueError("Pinned input export map has no exports object")
    wanted = _normal_path(source_relative)
    matches = []
    for key, item in exports.items():
        candidates = [str(key), str(item.get("source") or ""), str(item.get("source_path") or "")]
        if wanted in {_normal_path(candidate) for candidate in candidates if candidate}:
            matches.append(item)
    if len(matches) != 1:
        raise ValueError(f"Export map must resolve exactly one entry for {source_relative}")
    item = matches[0]
    if str(item.get("sha256")) != expected_sha256:
        raise ValueError(f"Export map SHA differs from pinned source: {source_relative}")
    export_path = ROOT / str(item["export_path"])
    observed = sha256_file(export_path)
    if observed != expected_sha256:
        raise ValueError(f"Pinned export SHA mismatch: {source_relative}")
    return export_path, {
        "map_path": str(EXPORT_MAP_PATH.relative_to(ROOT)),
        "map_sha256": sha256_file(EXPORT_MAP_PATH),
        "export_path": str(export_path.relative_to(ROOT)),
        "expected_sha256": expected_sha256,
        "observed_sha256": observed,
        "match": True,
    }


def verify_file_pin(path: Path, expected_sha256: str, source_relative: str) -> tuple[Path, dict[str, Any]]:
    try:
        observed = sha256_file(path)
        if observed != expected_sha256:
            raise ValueError(f"Pinned hash mismatch: {source_relative}")
        return path, {
            "path": str(path.relative_to(ROOT)),
            "expected_sha256": expected_sha256,
            "observed_sha256": observed,
            "match": True,
            "source": "direct",
        }
    except PermissionError:
        return _export_fallback(source_relative, expected_sha256)


def verify_package_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    package_manifest_path = TASK_PACKAGE / "manifest.json"
    package_manifest_sha = sha256_file(package_manifest_path)
    if package_manifest_sha != EXPECTED_PACKAGE_HASHES["manifest.json"]:
        raise ValueError("Pinned TASK14 input manifest SHA mismatch")
    package_manifest = read_json(package_manifest_path)
    package_checks = {}
    for name in ("handoff.json", "market_scope_contract.json"):
        path = TASK_PACKAGE / name
        meta = package_manifest.get("outputs", {}).get(name, {})
        observed = sha256_file(path)
        expected = EXPECTED_PACKAGE_HASHES[name]
        if observed != expected or observed != meta.get("sha256") or path.stat().st_size != meta.get("bytes"):
            raise ValueError(f"Pinned TASK14 package hash/size mismatch: {name}")
        package_checks[name] = {
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "expected_sha256": expected,
            "observed_sha256": observed,
            "match": True,
        }
    handoff = read_json(TASK_PACKAGE / "handoff.json")
    contract = read_json(TASK_PACKAGE / "market_scope_contract.json")
    if handoff.get("status") != "prompt_ready_no_training":
        raise ValueError("TASK14 handoff state changed")
    if handoff.get("baseline_manifest_sha256") != EXPECTED_BASELINE_HASHES["manifest.json"]:
        raise ValueError("TASK14 handoff baseline manifest pin changed")
    if _normal_path(str(handoff.get("baseline_run", ""))) != _normal_path(
        "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
    ):
        raise ValueError("TASK14 handoff baseline run path changed")
    if handoff.get("primary_comparison") != {
        "train_oof_common_ids": EXPECTED_COUNTS["SUPPORTED"]["train"],
        "validation_common_ids": EXPECTED_COUNTS["SUPPORTED"]["validation"],
    }:
        raise ValueError("TASK14 handoff common-population counts changed")
    if handoff.get("threshold_fixed") != EXPECTED_THRESHOLD or handoff.get("model_runs_started") is not False:
        raise ValueError("TASK14 handoff threshold/model-run state changed")
    pinned_handoff_sources = {
        _normal_path("reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/manifest.json"): EXPECTED_BASELINE_HASHES["manifest.json"],
        _normal_path("reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/train_oof_predictions.json"): EXPECTED_BASELINE_HASHES["train_oof_predictions.json"],
        _normal_path("reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/validation_predictions.json"): EXPECTED_BASELINE_HASHES["validation_predictions.json"],
        _normal_path("reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/fold_manifest.json"): EXPECTED_BASELINE_HASHES["fold_manifest.json"],
    }
    observed_handoff_sources = {
        _normal_path(str(item["path"])): str(item["sha256"])
        for item in handoff.get("source_files", [])
        if isinstance(item, dict) and item.get("path") and item.get("sha256")
    }
    if any(observed_handoff_sources.get(path) != digest for path, digest in pinned_handoff_sources.items()):
        raise ValueError("TASK14 handoff source file pins changed")
    if contract.get("status") != "design_pinned_no_models_run":
        raise ValueError("TASK14 cohort contract state changed")
    if tuple(contract.get("selection", {}).get("allowlist", [])) != market_scope.SUPPORTED_CITIES:
        raise ValueError("Pinned supported-city allowlist changed")
    if contract.get("selection", {}).get("threshold") != EXPECTED_THRESHOLD:
        raise ValueError("Pinned support threshold changed")
    if contract.get("selection", {}).get("uses_target") is not False:
        raise ValueError("Market selection must remain target-free")
    if contract.get("selection", {}).get("uses_validation_counts_for_selection") is not False:
        raise ValueError("Market selection must not use validation counts")
    if contract.get("no_test_targets_used") is not True:
        raise ValueError("TASK14 contract no-test-target flag changed")
    return {"manifest_sha256": package_manifest_sha, "files": package_checks}, contract


def verify_baseline_pins() -> tuple[dict[str, Any], dict[str, Path], dict[str, Any]]:
    verified: dict[str, Path] = {}
    hashes: dict[str, Any] = {}
    for name, expected in EXPECTED_BASELINE_HASHES.items():
        path = BASELINE_DIR / name
        verified_path, detail = verify_file_pin(path, expected, str(path.relative_to(ROOT)))
        verified[name] = verified_path
        hashes[name] = detail
    baseline_manifest = read_json(verified["manifest.json"])
    if baseline_manifest.get("run_id") != "run_20261008T235959Z_retry5":
        raise ValueError("Pinned 06c baseline run ID changed")
    source_pins = baseline_manifest.get("input_hashes", {})
    required_source_names = {
        "adapted_modeling_view": ADAPTED_PATH,
        "geo_overlay": GEO_OVERLAY_PATH,
        "fold_manifest": FOLD_PATH,
    }
    for name, default_path in required_source_names.items():
        meta = source_pins.get(name)
        if not isinstance(meta, dict) or not meta.get("expected"):
            raise ValueError(f"Baseline manifest is missing required input pin: {name}")
        if _normal_path(str(meta.get("path"))) != _normal_path(str(default_path.relative_to(ROOT))):
            raise ValueError(f"Pinned source path changed: {name}")
        verified_path, detail = verify_file_pin(
            default_path, str(meta["expected"]), str(default_path.relative_to(ROOT))
        )
        verified[name] = verified_path
        hashes[name] = detail
    code_fingerprint = baseline_manifest.get("code_fingerprint", {})
    code_files = {}
    mismatches = []
    for relative, meta in sorted(code_fingerprint.get("locked_files", {}).items()):
        path = ROOT / relative
        observed = sha256_file(path)
        expected = str(meta.get("expected"))
        match = observed == expected
        code_files[relative] = {"expected_sha256": expected, "observed_sha256": observed, "match": match}
        if not match:
            mismatches.append(relative)
    for relative, expected in sorted(code_fingerprint.get("new_module", {}).items()):
        path = ROOT / relative
        observed = sha256_file(path)
        match = observed == expected
        code_files[relative] = {"expected_sha256": expected, "observed_sha256": observed, "match": match}
        if not match:
            mismatches.append(relative)
    if mismatches:
        raise ValueError(f"Inherited baseline code pins changed: {mismatches}")
    if code_fingerprint.get("locked_code_mismatches"):
        raise ValueError("Baseline manifest recorded locked-code mismatches")

    output_pins = baseline_manifest.get("outputs", {})
    for name in ("train_oof_predictions.json", "validation_predictions.json"):
        meta = output_pins.get(name, {})
        if meta.get("sha256") != EXPECTED_BASELINE_HASHES[name]:
            raise ValueError(f"Baseline manifest prediction hash disagreement: {name}")
        if int(meta.get("bytes", -1)) != verified[name].stat().st_size:
            raise ValueError(f"Baseline manifest prediction byte count changed: {name}")
    return hashes, verified, {
        "baseline_manifest": baseline_manifest,
        "code_fingerprint": {
            "algorithm": "sha256",
            "inherited_locked_files": code_files,
            "mismatches": mismatches,
        },
    }


def contract_id_maps(contract: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    output = []
    for name in ("train_id_map", "validation_id_map"):
        records = contract.get(name)
        if not isinstance(records, list):
            raise ValueError(f"Cohort contract {name} must be an array")
        by_id = {}
        for item in records:
            if not isinstance(item, dict) or not item.get("observation_id"):
                raise ValueError(f"Malformed cohort contract record in {name}")
            observation_id = str(item["observation_id"])
            if observation_id in by_id:
                raise ValueError(f"Duplicate contract observation ID: {observation_id}")
            by_id[observation_id] = item
        output.append(by_id)
    train, validation = output
    if set(train) & set(validation):
        raise ValueError("Pinned train and validation ID maps overlap")
    return train, validation


def rows_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output = {}
    for row in rows:
        observation_id = str(row.get("observation_id") or "")
        if not observation_id or observation_id in output:
            raise ValueError(f"Missing or duplicate input observation ID: {observation_id}")
        output[observation_id] = row
    return output


def load_rows(
    contract: dict[str, Any], verified_sources: dict[str, Path]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train_contract, validation_contract = contract_id_maps(contract)
    requested_ids = set(train_contract) | set(validation_contract)
    adapted_records, adapted_scan = selected_records(verified_sources["adapted_modeling_view"], requested_ids)
    adapted_by_id = rows_by_id(adapted_records)
    if set(adapted_by_id) != requested_ids:
        raise ValueError("Adapted input IDs do not equal the frozen train/validation IDs")

    expected_metadata = {**train_contract, **validation_contract}
    for observation_id, row in adapted_by_id.items():
        expected = expected_metadata[observation_id]
        for field in ("city", "property_cluster_id", "source_listing_id", "partition"):
            if str(row.get(field) or "") != str(expected.get(field) or ""):
                raise ValueError(f"Pinned {field} label/ID changed: {observation_id}")
        price = row.get("asking_price_vnd")
        if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(float(price)) or float(price) <= 0:
            raise ValueError(f"Invalid target price for contract row: {observation_id}")

    overlay_records, overlay_scan = selected_records(
        verified_sources["geo_overlay"], requested_ids
    )
    overlay = {
        "schema_version": geo_features_v3.GEO_OVERLAY_SCHEMA,
        "target_included": False,
        "records": overlay_records,
    }
    overlay_sha = sha256_file(verified_sources["geo_overlay"])
    rows, geo_audit = geo_features_v3.join_geo_overlay(
        [adapted_by_id[item] for item in sorted(requested_ids)],
        overlay,
        overlay_sha256=overlay_sha,
    )
    if not geo_audit.get("base_ids_preserved") or not geo_audit.get("target_preserved"):
        raise ValueError("Pinned GEO overlay join failed one-to-one target preservation")
    return rows, {
        "adapted_modeling_view_scan": adapted_scan,
        "geo_overlay_scan": overlay_scan,
        "geo_join": geo_audit,
        "loaded_train_validation_rows": len(rows),
        "loaded_test_rows": 0,
        "test_targets_decoded": False,
    }


def check_fold_contract(
    rows: list[dict[str, Any]], fold_manifest: dict[str, Any], contract: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, int]]:
    by_id = rows_by_id(rows)
    train_ids = {
        observation_id
        for observation_id, row in by_id.items()
        if row.get("partition") == "train"
    }
    val_ids = {
        observation_id
        for observation_id, row in by_id.items()
        if row.get("partition") == "validation"
    }
    contract_train, contract_val = contract_id_maps(contract)
    if train_ids != set(contract_train) or val_ids != set(contract_val):
        raise ValueError("Loaded row partitions differ from the frozen cohort contract")
    folds = fold_manifest.get("folds")
    if not isinstance(folds, list) or len(folds) != 5:
        raise ValueError("Pinned 05b fold contract must contain five outer folds")
    query_fold_by_id: dict[str, int] = {}
    per_fold = []
    train_clusters = {str(by_id[item]["property_cluster_id"]) for item in train_ids}
    val_clusters = {str(by_id[item]["property_cluster_id"]) for item in val_ids}
    if train_clusters & val_clusters:
        raise ValueError("Train and validation property clusters overlap")
    for fold in folds:
        fold_id = int(fold["fold"])
        fit_ids = {str(item) for item in fold.get("fit_ids", [])}
        oof_ids = {str(item) for item in fold.get("oof_ids", [])}
        if not fit_ids | oof_ids <= train_ids or not fit_ids <= train_ids or not oof_ids <= train_ids:
            raise ValueError(f"Fold {fold_id} contains IDs outside frozen train")
        if fit_ids & oof_ids or fit_ids | oof_ids != train_ids:
            raise ValueError(f"Fold {fold_id} does not partition the original train IDs")
        fit_clusters = {str(by_id[item]["property_cluster_id"]) for item in fit_ids}
        query_clusters = {str(by_id[item]["property_cluster_id"]) for item in oof_ids}
        if fit_clusters & query_clusters:
            raise ValueError(f"Outer fold {fold_id} has property-cluster overlap")
        for observation_id in oof_ids:
            if observation_id in query_fold_by_id:
                raise ValueError(f"Outer OOF ID appears in multiple folds: {observation_id}")
            query_fold_by_id[observation_id] = fold_id
        per_fold.append(
            {
                "fold": fold_id,
                "fit_rows": len(fit_ids),
                "query_rows": len(oof_ids),
                "supported_fit_rows": sum(by_id[item]["city"] in market_scope.SUPPORTED_CITIES for item in fit_ids),
                "supported_query_rows": sum(by_id[item]["city"] in market_scope.SUPPORTED_CITIES for item in oof_ids),
                "fit_ids_sha256": hashlib.sha256("\n".join(sorted(fit_ids)).encode()).hexdigest(),
                "query_ids_sha256": hashlib.sha256("\n".join(sorted(oof_ids)).encode()).hexdigest(),
            }
        )
    if set(query_fold_by_id) != train_ids:
        raise ValueError("Outer fold query IDs do not cover frozen train exactly once")
    return {
        "fold_count": len(folds),
        "train_ids_covered_once": len(query_fold_by_id) == len(train_ids),
        "train_validation_cluster_overlap_count": 0,
        "outer_fold_cluster_overlap_count": 0,
        "folds": per_fold,
    }, query_fold_by_id


def cohort_counts(rows: list[dict[str, Any]], contract: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    train = [row for row in rows if row.get("partition") == "train"]
    validation = [row for row in rows if row.get("partition") == "validation"]
    allowlist = set(market_scope.SUPPORTED_CITIES)
    partitions = {
        "train": train,
        "validation": validation,
    }
    actual = {}
    city_counts = defaultdict(lambda: Counter())
    city_clusters = defaultdict(lambda: defaultdict(set))
    city_listings = defaultdict(set)
    for partition, population in partitions.items():
        supported = [row for row in population if row.get("city") in allowlist]
        sparse = [row for row in population if row.get("city") not in allowlist]
        actual[partition] = {
            "ALL": {
                "rows": len(population),
                "clusters": len({str(row["property_cluster_id"]) for row in population}),
            },
            "SUPPORTED": {
                "rows": len(supported),
                "clusters": len({str(row["property_cluster_id"]) for row in supported}),
            },
            "SPARSE": {
                "rows": len(sparse),
                "clusters": len({str(row["property_cluster_id"]) for row in sparse}),
            },
        }
        for row in population:
            city = str(row.get("city") or "UNKNOWN")
            city_counts[city][f"{partition}_rows"] += 1
            city_clusters[city][partition].add(str(row["property_cluster_id"]))
            if partition == "train" and row.get("source_listing_id"):
                city_listings[city].add(str(row["source_listing_id"]))

    expected_train = EXPECTED_COUNTS["ALL"]
    expected_supported = EXPECTED_COUNTS["SUPPORTED"]
    expected_sparse = EXPECTED_COUNTS["SPARSE"]
    checks = {
        "all_train_rows": actual["train"]["ALL"]["rows"] == expected_train["train"],
        "all_train_clusters": actual["train"]["ALL"]["clusters"] == expected_train["train_clusters"],
        "all_validation_rows": actual["validation"]["ALL"]["rows"] == expected_train["validation"],
        "supported_train_rows": actual["train"]["SUPPORTED"]["rows"] == expected_supported["train"],
        "supported_train_clusters": actual["train"]["SUPPORTED"]["clusters"] == expected_supported["train_clusters"],
        "supported_validation_rows": actual["validation"]["SUPPORTED"]["rows"] == expected_supported["validation"],
        "supported_validation_clusters": actual["validation"]["SUPPORTED"]["clusters"] == expected_supported["validation_clusters"],
        "sparse_train_rows": actual["train"]["SPARSE"]["rows"] == expected_sparse["train"],
        "sparse_train_clusters": actual["train"]["SPARSE"]["clusters"] == expected_sparse["train_clusters"],
        "sparse_validation_rows": actual["validation"]["SPARSE"]["rows"] == expected_sparse["validation"],
    }
    if not all(checks.values()):
        raise ValueError(f"Frozen ALL/SUPPORTED/SPARSE counts changed: {actual}")

    contract_cities = {str(item["city"]): item for item in contract.get("cities", [])}
    observed_cities = {}
    for city in sorted(set(contract_cities) | set(city_counts)):
        counter = city_counts[city]
        train_clusters = city_clusters[city]["train"]
        actual_city = {
            "train_observations": int(counter.get("train_rows", 0)),
            "train_unique_clusters": len(train_clusters),
            "train_unique_listings": len(city_listings[city]),
            "validation_observations": int(counter.get("validation_rows", 0)),
            "validation_unique_clusters": len(city_clusters[city]["validation"]),
        }
        observed_cities[city] = {**actual_city, "selected": city in allowlist}
        pinned = contract_cities.get(city)
        if pinned:
            expected = {
                "train_observations": int(pinned["train_observations"]),
                "train_unique_clusters": int(pinned["train_unique_clusters"]),
                "train_unique_listings": int(pinned["train_unique_listings"]),
                "validation_observations": int(pinned["validation_observations"]),
            }
            observed_for_contract = {
                key: actual_city[key]
                for key in ("train_observations", "train_unique_clusters", "train_unique_listings", "validation_observations")
            }
            if observed_for_contract != expected or bool(pinned.get("selected")) != (city in allowlist):
                raise ValueError(f"Frozen source-city label/count changed: {city}")
    dong_nai = observed_cities.get("Dong Nai", {})
    if dong_nai.get("train_unique_clusters") != 99 or dong_nai.get("selected") is not False:
        raise ValueError("Dong Nai support boundary changed from 99 unique train clusters")
    return {
        "selection": {
            "threshold_unique_train_clusters_per_city": EXPECTED_THRESHOLD,
            "allowlist": list(market_scope.SUPPORTED_CITIES),
            "selection_uses_train_covariates_only": True,
            "labels_are_legacy_source_cities": True,
            "geographic_remapping": False,
        },
        "counts": actual,
        "city_counts": observed_cities,
        "contract_counts_match": checks,
    }, {"checks": checks, "city_counts_match_contract": True}


def _prediction_records(payload: Any, *, partition: str, variant: str) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or payload.get("target_included") is not True:
        raise ValueError(f"Pinned {partition} predictions lack declared ground truth")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Pinned {partition} predictions have no records")
    selected = [item for item in records if item.get("variant") == "U0"]
    if any(item.get("partition") != partition for item in selected):
        raise ValueError(f"Pinned U0 {partition} file contains another partition")
    if len({str(item.get("observation_id")) for item in selected}) != len(selected):
        raise ValueError(f"Pinned U0 {partition} prediction IDs are not unique")
    return [{**item, "variant": variant} for item in selected]


def _assert_prediction_alignment(
    predictions: list[dict[str, Any]], rows: list[dict[str, Any]], *, partition: str,
    fold_by_id: dict[str, int] | None = None,
) -> None:
    row_map = rows_by_id(rows)
    pred_map = {str(item["observation_id"]): item for item in predictions}
    if set(pred_map) != set(row_map):
        raise ValueError(f"{partition} prediction IDs differ from pinned input rows")
    for observation_id, prediction in pred_map.items():
        row = row_map[observation_id]
        for key in ("city", "property_cluster_id", "source_listing_id", "partition"):
            if str(prediction.get(key) or "") != str(row.get(key) or ""):
                raise ValueError(f"{partition} prediction {key} mismatch: {observation_id}")
        if float(prediction["asking_price_vnd"]) != float(row["asking_price_vnd"]):
            raise ValueError(f"{partition} prediction ground-truth mismatch: {observation_id}")
        pred = float(prediction["prediction_vnd"])
        if not math.isfinite(pred) or pred <= 0:
            raise ValueError(f"Invalid baseline prediction: {observation_id}")
        if fold_by_id is not None and int(prediction["fold"]) != int(fold_by_id[observation_id]):
            raise ValueError(f"Baseline OOF fold changed: {observation_id}")


def baseline_reuse_parity(
    train_predictions: list[dict[str, Any]],
    val_predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    result = {
        "baseline_run_id": "run_20261008T235959Z_retry5",
        "refit_A_ALL": False,
        "source_prediction_hashes_match_pins": True,
        "prediction_reuse": "Pinned U0 records copied directly; only variant label is set to A_ALL",
        "metrics": {},
        "all_checks_pass": True,
    }
    for name, rows in (("train_oof", train_predictions), ("validation", val_predictions)):
        observed = market_scope.metric_dict(
            [{"asking_price_vnd": row["asking_price_vnd"]} for row in rows],
            np.asarray([row["prediction_vnd"] for row in rows], dtype=float),
        )
        expected = EXPECTED_U0_METRICS[name]
        delta = float(observed["MAPE_pct"] - expected["MAPE_pct"])
        match = observed["N"] == expected["N"] and abs(delta) <= 1e-8
        result["metrics"][name] = {
            "observed_N": observed["N"],
            "expected_N": expected["N"],
            "observed_MAPE_pct": observed["MAPE_pct"],
            "expected_MAPE_pct": expected["MAPE_pct"],
            "delta_pct_points": delta,
            "tolerance_pct_points": 1e-8,
            "match": match,
        }
        result["all_checks_pass"] = result["all_checks_pass"] and match
    if not result["all_checks_pass"]:
        raise ValueError("Pinned A_ALL U0 metric parity failed")
    return result


def _variant_metrics(rows: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    row_metrics = market_scope.metric_dict(rows, predictions)
    cluster_metrics = market_scope.metric_dict(
        rows, predictions, weights=market_scope.equal_cluster_weights(rows)
    )
    return {
        "N": len(rows),
        "clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "row_weighted": row_metrics,
        "equal_cluster_weighted": cluster_metrics,
        "macro_8_city_MAPE_pct": market_scope.city_macro_mape(rows, predictions)
        if {str(row.get("city")) for row in rows} == set(market_scope.SUPPORTED_CITIES)
        else None,
    }


def _delta_metrics(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for weighting in ("row_weighted", "equal_cluster_weighted"):
        result[weighting] = {}
        for key, value_a in a[weighting].items():
            value_b = b[weighting].get(key)
            result[weighting][key] = (
                float(value_b - value_a)
                if isinstance(value_a, (int, float)) and isinstance(value_b, (int, float))
                else None
            )
    result["macro_8_city_MAPE_pct"] = (
        float(b["macro_8_city_MAPE_pct"] - a["macro_8_city_MAPE_pct"])
        if a.get("macro_8_city_MAPE_pct") is not None and b.get("macro_8_city_MAPE_pct") is not None
        else None
    )
    return result


def _prediction_map(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_id = {}
    for record in records:
        observation_id = str(record["observation_id"])
        if observation_id in by_id:
            raise ValueError(f"Duplicate prediction ID after variant filtering: {observation_id}")
        by_id[observation_id] = record
    return by_id


def same_population_comparison(
    dataset_name: str,
    rows: list[dict[str, Any]],
    a_records: list[dict[str, Any]],
    b_records: list[dict[str, Any]],
) -> dict[str, Any]:
    ids = [str(row["observation_id"]) for row in rows]
    a_map = _prediction_map(a_records)
    b_map = _prediction_map(b_records)
    if set(a_map) != set(ids) or set(b_map) != set(ids):
        raise ValueError(f"{dataset_name} A/B predictions are not on the exact same ID set")
    for observation_id in ids:
        a = a_map[observation_id]
        b = b_map[observation_id]
        if float(a["asking_price_vnd"]) != float(b["asking_price_vnd"]):
            raise ValueError(f"{dataset_name} A/B labels differ: {observation_id}")
        if dataset_name == "train_oof_supported" and int(a["fold"]) != int(b["fold"]):
            raise ValueError(f"{dataset_name} A/B outer fold differs: {observation_id}")
    a_preds = np.asarray([a_map[item]["prediction_vnd"] for item in ids], dtype=float)
    b_preds = np.asarray([b_map[item]["prediction_vnd"] for item in ids], dtype=float)
    a_metrics = _variant_metrics(rows, a_preds)
    b_metrics = _variant_metrics(rows, b_preds)
    return {
        "population": "same_supported_rows",
        "ID_set_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
        "A_ALL": a_metrics,
        "B_SUPPORTED": b_metrics,
        "delta_B_minus_A": _delta_metrics(a_metrics, b_metrics),
    }


def _area_tail_cutoff(train_rows: list[dict[str, Any]]) -> float:
    areas = np.asarray([float(row["area_m2"]) for row in train_rows], dtype=float)
    if not np.isfinite(areas).all() or (areas <= 0).any():
        raise ValueError("Training area must be positive and finite")
    return float(np.quantile(areas, AREA_TAIL_QUANTILE))


def _slice_annotation(
    rows: list[dict[str, Any]],
    a_records: list[dict[str, Any]],
    original_fit_rows: list[dict[str, Any]],
    area_tail_cutoff: float,
) -> dict[str, dict[str, str]]:
    seen_projects = {
        project
        for project in (snapshot_features_v3._trusted_project_id(row) for row in original_fit_rows)
        if project
    }
    a_map = _prediction_map(a_records)
    output = {}
    for row in rows:
        observation_id = str(row["observation_id"])
        prediction = a_map[observation_id]
        support = int(prediction.get("reference_support_clusters") or 0)
        if support <= 0:
            support_band = "0"
        elif support < 5:
            support_band = "1_4"
        elif support < 20:
            support_band = "5_19"
        else:
            support_band = "20_plus"
        project = snapshot_features_v3._trusted_project_id(row)
        geo_status = (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status")
        output[observation_id] = {
            "original_u0_reference_level": str(prediction.get("reference_fallback_level") or "unavailable"),
            "original_u0_reference_support": support_band,
            "project_seen_in_original_all_fit": "seen_project" if project and project in seen_projects else "unseen_or_unlinked_project",
            "geo_scope": "GEO_present" if geo_status == "listing_valid" else "GEO_missing",
            "area_tail": "train_top_decile" if float(row["area_m2"]) >= area_tail_cutoff else "below_train_top_decile",
        }
    return output


def _slice_metrics(
    rows: list[dict[str, Any]],
    a_records: list[dict[str, Any]],
    b_records: list[dict[str, Any]],
    annotations: dict[str, dict[str, str]],
) -> dict[str, Any]:
    a_map = _prediction_map(a_records)
    b_map = _prediction_map(b_records)
    fields = (
        "original_u0_reference_level",
        "original_u0_reference_support",
        "project_seen_in_original_all_fit",
        "geo_scope",
        "area_tail",
    )
    result = {}
    for field in fields:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            observation_id = str(row["observation_id"])
            grouped[annotations[observation_id][field]].append(row)
        result[field] = {}
        for group, group_rows in sorted(grouped.items()):
            group_ids = {str(row["observation_id"]) for row in group_rows}
            ordered_ids = [str(row["observation_id"]) for row in group_rows]
            if set(ordered_ids) != group_ids:
                raise AssertionError("Slice row IDs are not unique")
            a_rows = [a_map[item] for item in ordered_ids]
            b_rows = [b_map[item] for item in ordered_ids]
            a_preds = np.asarray([item["prediction_vnd"] for item in a_rows], dtype=float)
            b_preds = np.asarray([item["prediction_vnd"] for item in b_rows], dtype=float)
            a_metric = _variant_metrics(group_rows, a_preds)
            b_metric = _variant_metrics(group_rows, b_preds)
            result[field][group] = {
                "A_ALL": a_metric,
                "B_SUPPORTED": b_metric,
                "delta_B_minus_A": _delta_metrics(a_metric, b_metric),
            }
    return result


def _descriptive_metrics(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = _prediction_map(records)
    ordered = [by_id[str(row["observation_id"])] for row in rows]
    predictions = np.asarray([row["prediction_vnd"] for row in ordered], dtype=float)
    output = _variant_metrics(rows, predictions)
    output["variant"] = "A_ALL"
    output["interpretation"] = "Descriptive only; not a same-population gain claim"
    return output


def _paired_bootstrap_for_population(
    rows: list[dict[str, Any]], a_records: list[dict[str, Any]], b_records: list[dict[str, Any]]
) -> dict[str, Any]:
    a_map = _prediction_map(a_records)
    b_map = _prediction_map(b_records)
    ordered_ids = [str(row["observation_id"]) for row in rows]
    return market_scope.paired_cluster_bootstrap(
        rows,
        np.asarray([a_map[item]["prediction_vnd"] for item in ordered_ids], dtype=float),
        np.asarray([b_map[item]["prediction_vnd"] for item in ordered_ids], dtype=float),
        seed=BOOTSTRAP_SEED,
        n_bootstrap=BOOTSTRAP_REPLICATES,
    )


def _train_descriptives(
    train_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    values = {
        "ALL": train_rows,
        "SUPPORTED": [row for row in train_rows if row["city"] in market_scope.SUPPORTED_CITIES],
        "SPARSE": [row for row in train_rows if row["city"] not in market_scope.SUPPORTED_CITIES],
    }
    result = {}
    for population, rows in values.items():
        projects = [snapshot_features_v3._trusted_project_id(row) for row in rows]
        project_clusters: dict[str, set[str]] = defaultdict(set)
        for row, project in zip(rows, projects, strict=True):
            if project:
                project_clusters[project].add(str(row["property_cluster_id"]))
        project_support = [len(clusters) for clusters in project_clusters.values()]
        linked_clusters = set().union(*project_clusters.values()) if project_clusters else set()
        top_project_clusters = max(project_support, default=0)
        prices = np.asarray([float(row["asking_price_vnd"]) for row in rows], dtype=float)
        areas = np.asarray([float(row["area_m2"]) for row in rows], dtype=float)
        ppsqm = prices / areas
        result[population] = {
            "partition": "train_only",
            "rows": len(rows),
            "clusters": len({str(row["property_cluster_id"]) for row in rows}),
            "verified_project_ids": len(project_clusters),
            "project_cluster_support_total": sum(project_support),
            "top_project_cluster_share_of_linked_project_clusters": float(
                top_project_clusters / len(linked_clusters)
            ) if linked_clusters else None,
            "price_vnd": {
                "p10": float(np.quantile(prices, 0.10)),
                "median": float(np.quantile(prices, 0.50)),
                "p90": float(np.quantile(prices, 0.90)),
            },
            "area_m2": {
                "p10": float(np.quantile(areas, 0.10)),
                "median": float(np.quantile(areas, 0.50)),
                "p90": float(np.quantile(areas, 0.90)),
            },
            "asking_price_per_m2_vnd_descriptive_only": {
                "median": float(np.quantile(ppsqm, 0.50)),
                "p90": float(np.quantile(ppsqm, 0.90)),
            },
            "targets_are_asking_prices_not_transactions": True,
        }
    return result


def _reference_distribution(records: list[dict[str, Any]]) -> dict[str, Any]:
    levels = Counter(str(row.get("reference_fallback_level") or "unavailable") for row in records)
    support = np.asarray([int(row.get("reference_support_clusters") or 0) for row in records], dtype=float)
    return {
        "rows": len(records),
        "fallback_level_counts": dict(sorted(levels.items())),
        "support_clusters": {
            "min": int(np.min(support)) if len(support) else None,
            "median": float(np.median(support)) if len(support) else None,
            "p90": float(np.quantile(support, 0.90)) if len(support) else None,
            "max": int(np.max(support)) if len(support) else None,
        },
    }


def reference_pool_delta(
    datasets: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]],
    prediction_audit: dict[str, Any],
) -> dict[str, Any]:
    result = {
        "definition": "A level is the original pinned U0 fallback level; B level is recomputed from that branch's supported fit pool.",
        "training_reference_pools": "B fit pool only; query target removed; cluster and same-listing revisions excluded",
        "smoothing_strength": 0.0,
        "datasets": {},
        "B_reference_audits": prediction_audit,
    }
    for dataset_name, (_rows, a_records, b_records) in datasets.items():
        a_map = _prediction_map(a_records)
        b_map = _prediction_map(b_records)
        levels = Counter()
        for observation_id in sorted(set(a_map) & set(b_map)):
            level_a = str(a_map[observation_id].get("reference_fallback_level") or "unavailable")
            level_b = str(b_map[observation_id].get("reference_fallback_level") or "unavailable")
            levels[f"{level_a} -> {level_b}"] += 1
        result["datasets"][dataset_name] = {
            "A_original_U0": _reference_distribution(a_records),
            "B_supported_fit_pool": _reference_distribution(b_records),
            "A_to_B_fallback_level_flow": dict(sorted(levels.items())),
        }
    return result


def scope_coverage(
    cohort: dict[str, Any],
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    train_a: list[dict[str, Any]],
    val_a: list[dict[str, Any]],
    train_b: list[dict[str, Any]],
    val_b: list[dict[str, Any]],
) -> dict[str, Any]:
    supported_val = [row for row in val_rows if row["city"] in market_scope.SUPPORTED_CITIES]
    sparse_val = [row for row in val_rows if row["city"] not in market_scope.SUPPORTED_CITIES]
    supported_train = [row for row in train_rows if row["city"] in market_scope.SUPPORTED_CITIES]
    sparse_train = [row for row in train_rows if row["city"] not in market_scope.SUPPORTED_CITIES]
    return {
        "training": {
            "ALL": {"rows": len(train_rows), "clusters": len({r["property_cluster_id"] for r in train_rows})},
            "SUPPORTED": {"rows": len(supported_train), "clusters": len({r["property_cluster_id"] for r in supported_train})},
            "SPARSE": {"rows": len(sparse_train), "clusters": len({r["property_cluster_id"] for r in sparse_train})},
        },
        "validation": {
            "ALL": {"rows": len(val_rows), "A_ALL_predictions": len(val_a)},
            "SUPPORTED": {
                "rows": len(supported_val),
                "A_ALL_predictions_on_same_IDs": sum(row["city"] in market_scope.SUPPORTED_CITIES for row in val_a),
                "B_SUPPORTED_predictions": len(val_b),
            },
            "SPARSE": {
                "rows": len(sparse_val),
                "A_ALL_descriptive_predictions": sum(row["city"] not in market_scope.SUPPORTED_CITIES for row in val_a),
                "B_SUPPORTED_predictions": 0,
                "B_predictions_emitted": False,
            },
        },
        "city_counts": cohort["city_counts"],
        "routing_policy": "No combined B_SUPPORTED plus A_ALL sparse route is evaluated or proposed.",
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(json_safe(row))


def _build_leaderboard(
    datasets: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    output = []
    metric_keys = (
        "MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "R2", "p90_APE_pct",
        "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within_10_pct",
        "within_20_pct", "within_30_pct",
    )
    for dataset, (rows, records) in datasets.items():
        record_map = _prediction_map(records)
        ordered = [record_map[str(row["observation_id"])] for row in rows]
        predictions = np.asarray([record["prediction_vnd"] for record in ordered], dtype=float)
        metrics = {
            "row_weighted": market_scope.metric_dict(rows, predictions),
            "equal_cluster_weighted": market_scope.metric_dict(
                rows, predictions, weights=market_scope.equal_cluster_weights(rows)
            ),
        }
        macro = None
        if {str(row.get("city")) for row in rows} == set(market_scope.SUPPORTED_CITIES):
            macro = market_scope.city_macro_mape(rows, predictions)
        for weighting, values in metrics.items():
            output.append(
                {
                    "dataset": dataset,
                    "variant": "A_ALL" if all(record.get("variant") == "A_ALL" for record in records) else "B_SUPPORTED",
                    "weighting": weighting,
                    "N": values["N"],
                    "clusters": len({str(row["property_cluster_id"]) for row in rows}),
                    "macro_8_city_MAPE_pct": macro,
                    **{key: values[key] for key in metric_keys},
                }
            )
    return output


def _city_metrics_csv(
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    predictions_by_variant: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    output = []
    metric_keys = (
        "MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "R2", "p90_APE_pct",
        "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within_10_pct",
        "within_20_pct", "within_30_pct",
    )
    for dataset, rows in rows_by_dataset.items():
        a_records = predictions_by_variant["A_ALL"]
        b_records = predictions_by_variant["B_SUPPORTED"]
        a_map = _prediction_map(a_records)
        b_map = _prediction_map(b_records)
        for city in sorted({str(row.get("city") or "UNKNOWN") for row in rows}):
            city_rows = [row for row in rows if str(row.get("city") or "UNKNOWN") == city]
            ordered_ids = [str(row["observation_id"]) for row in city_rows]
            a_city = [a_map[item] for item in ordered_ids if item in a_map]
            b_city = [b_map[item] for item in ordered_ids if item in b_map]
            a_metric = market_scope.metric_dict(
                city_rows, np.asarray([item["prediction_vnd"] for item in a_city], dtype=float)
            )
            b_metric = (
                market_scope.metric_dict(
                    city_rows, np.asarray([item["prediction_vnd"] for item in b_city], dtype=float)
                )
                if len(b_city) == len(city_rows)
                else None
            )
            row_output = {
                    "dataset": dataset,
                    "city_source_label": city,
                    "market_group": "SUPPORTED" if city in market_scope.SUPPORTED_CITIES else "SPARSE",
                    "N": len(city_rows),
                    "clusters": len({str(row["property_cluster_id"]) for row in city_rows}),
                    "sample_size_status": "smallN_not_ranking_confident" if dataset.startswith("validation") and len(city_rows) < 30 else "reported_descriptively",
                    "A_ALL_MAPE_pct": a_metric["MAPE_pct"],
                    "A_ALL_p95_APE_pct": a_metric["p95_APE_pct"],
                    "B_SUPPORTED_MAPE_pct": b_metric["MAPE_pct"] if b_metric else None,
                    "B_SUPPORTED_p95_APE_pct": b_metric["p95_APE_pct"] if b_metric else None,
                    "delta_B_minus_A_MAPE_pct": b_metric["MAPE_pct"] - a_metric["MAPE_pct"] if b_metric else None,
                }
            for key in metric_keys:
                row_output[f"A_ALL_{key}"] = a_metric.get(key)
                row_output[f"B_SUPPORTED_{key}"] = b_metric.get(key) if b_metric else None
                row_output[f"delta_B_minus_A_{key}"] = (
                    b_metric[key] - a_metric[key]
                    if b_metric and isinstance(a_metric.get(key), (int, float)) and isinstance(b_metric.get(key), (int, float))
                    else None
                )
            output.append(row_output)
    return output


def _gate_result(metrics: dict[str, Any], city_rows: list[dict[str, Any]]) -> dict[str, Any]:
    oof = metrics["comparisons"]["train_oof_supported"]
    validation = metrics["comparisons"]["validation_supported"]
    oof_delta = oof["delta_B_minus_A"]["row_weighted"]["MAPE_pct"]
    val_delta = validation["delta_B_minus_A"]["row_weighted"]["MAPE_pct"]
    val_p95_delta = validation["delta_B_minus_A"]["row_weighted"]["p95_APE_pct"]
    oof_upper = metrics["paired_cluster_bootstrap"]["train_oof_supported"]["row_weighted"]["delta_ci_95"]["MAPE_pct"][1]
    city_violations = [
        row["city_source_label"]
        for row in city_rows
        if row["dataset"] == "validation_supported"
        and row["N"] >= 30
        and row.get("delta_B_minus_A_MAPE_pct") is not None
        and row["delta_B_minus_A_MAPE_pct"] > 1.0
    ]
    gates = {
        "oof_mape_improves_by_at_least_0_10_points": oof_delta <= -0.10,
        "oof_paired_cluster_ci_upper_below_zero": oof_upper < 0,
        "validation_876_point_delta_not_positive": val_delta <= 0,
        "validation_p95_not_more_than_1_point_worse": val_p95_delta <= 1.0,
        "no_city_with_validation_n_at_least_30_worse_by_more_than_1_point": not city_violations,
    }
    passed = all(gates.values())
    ci_contains_zero = (
        metrics["paired_cluster_bootstrap"]["train_oof_supported"]["row_weighted"]["ci_status"]
        == "inconclusive_ci_contains_zero"
    )
    validation_ci_contains_zero = (
        metrics["paired_cluster_bootstrap"]["validation_supported"]["row_weighted"]["ci_status"]
        == "inconclusive_ci_contains_zero"
    )
    any_primary_ci_contains_zero = ci_contains_zero or validation_ci_contains_zero
    return {
        "status": "research_candidate_B_only" if passed else "HOLD",
        "passed": passed,
        "gates": gates,
        "observed": {
            "oof_delta_MAPE_pct_points": oof_delta,
            "oof_ci95_upper_MAPE_pct_points": oof_upper,
            "validation_delta_MAPE_pct_points": val_delta,
            "validation_delta_p95_APE_pct_points": val_p95_delta,
            "validation_cities_over_1_point_worse_with_N_at_least_30": city_violations,
        },
        "inconclusive_oof_ci": ci_contains_zero,
        "inconclusive_validation_ci": validation_ci_contains_zero,
        "any_primary_ci_contains_zero": any_primary_ci_contains_zero,
        "if_inconclusive_research_preference": (
            "Retain ALL for research because it covers more markets; this is an operating choice, not an equivalence result."
            if any_primary_ci_contains_zero
            else None
        ),
        "research_direction": (
            "Continue ALL for research: B_SUPPORTED fails the preregistered OOF gate, and the favorable validation point delta has a paired CI that contains zero. The wider ALL coverage is the operating preference; this is not an equivalence claim."
            if not passed
            else "B_SUPPORTED may be considered as a research candidate on the declared supported scope only; official adoption remains false."
        ),
        "official_model_adopted": False,
        "selection_lock_changed": False,
    }


def _report_text(summary: dict[str, Any], metrics: dict[str, Any], gate: dict[str, Any]) -> str:
    oof = metrics["comparisons"]["train_oof_supported"]
    val = metrics["comparisons"]["validation_supported"]
    val_ci = metrics["paired_cluster_bootstrap"]["validation_supported"]["row_weighted"]["delta_ci_95"]["MAPE_pct"]
    return "\n".join(
        [
            "TASK14 — So sánh phạm vi thị trường ALL và SUPPORTED trên full F2",
            "",
            f"Run: {summary['run_id']}",
            "Trạng thái: nghiên cứu offline; chưa thay model chính thức.",
            "A_ALL dùng lại dự đoán U0 đã ghim. B_SUPPORTED là một pooled model cho 8 city.",
            "",
            "So sánh OOF cùng 3.753 dòng SUPPORTED:",
            f"  A_ALL MAPE: {oof['A_ALL']['row_weighted']['MAPE_pct']:.6f}%",
            f"  B_SUPPORTED MAPE: {oof['B_SUPPORTED']['row_weighted']['MAPE_pct']:.6f}%",
            f"  Delta B-A: {oof['delta_B_minus_A']['row_weighted']['MAPE_pct']:.6f} điểm phần trăm",
            f"  CI paired cluster 95%: {metrics['paired_cluster_bootstrap']['train_oof_supported']['row_weighted']['delta_ci_95']['MAPE_pct']}",
            "",
            "So sánh validation cùng 876 ID SUPPORTED:",
            f"  A_ALL MAPE: {val['A_ALL']['row_weighted']['MAPE_pct']:.6f}%",
            f"  B_SUPPORTED MAPE: {val['B_SUPPORTED']['row_weighted']['MAPE_pct']:.6f}%",
            f"  Delta B-A: {val['delta_B_minus_A']['row_weighted']['MAPE_pct']:.6f} điểm phần trăm",
            f"  Delta p95 APE: {val['delta_B_minus_A']['row_weighted']['p95_APE_pct']:.6f} điểm phần trăm",
            f"  CI paired cluster 95% của delta MAPE: {val_ci}",
            "  CI validation chứa 0: chưa phân định được khác biệt; không chứng minh tương đương.",
            "",
            f"Gate candidate B: {gate['status']}.",
            f"Hướng nghiên cứu: {gate['research_direction']}",
            "Val đã được xem qua nhiều vòng nên không phải xác nhận độc lập.",
            "Nếu B thắng, kết quả chỉ hỗ trợ pipeline restricted trên cùng population; estimator và reference pool cùng đổi nên chưa tách được hiệu ứng hai thành phần.",
            "Threshold 100 là ngưỡng cohort nghiên cứu; chưa xác nhận đủ support về diversity dự án/giá/diện tích.",
            "Quảng Ninh có validation N=25; không đủ để xếp hạng thành phố chắc chắn.",
            "Giá mục tiêu là giá chào, không phải giá giao dịch. Không dùng test targets hoặc test predictions.",
            "",
        ]
    )


def _report_html(summary: dict[str, Any], metrics: dict[str, Any], gate: dict[str, Any]) -> str:
    oof = metrics["comparisons"]["train_oof_supported"]
    val = metrics["comparisons"]["validation_supported"]
    ci = metrics["paired_cluster_bootstrap"]["train_oof_supported"]["row_weighted"]["delta_ci_95"]["MAPE_pct"]
    val_ci = metrics["paired_cluster_bootstrap"]["validation_supported"]["row_weighted"]["delta_ci_95"]["MAPE_pct"]
    rows = [
        ("OOF, supported 3.753", oof["A_ALL"]["row_weighted"]["MAPE_pct"], oof["B_SUPPORTED"]["row_weighted"]["MAPE_pct"], oof["delta_B_minus_A"]["row_weighted"]["MAPE_pct"]),
        ("Validation, supported 876", val["A_ALL"]["row_weighted"]["MAPE_pct"], val["B_SUPPORTED"]["row_weighted"]["MAPE_pct"], val["delta_B_minus_A"]["row_weighted"]["MAPE_pct"]),
    ]
    body = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{a:.6f}%</td><td>{b:.6f}%</td><td>{delta:.6f} pp</td></tr>"
        for label, a, b, delta in rows
    )
    return (
        "<!doctype html><html lang=\"vi\"><head><meta charset=\"utf-8\"><title>TASK14 market scope</title>"
        "<style>body{font:16px system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#17212b}"
        "table{border-collapse:collapse}td,th{padding:.55rem .8rem;border:1px solid #ccd3da;text-align:right}th:first-child{text-align:left}"
        "</style></head><body>"
        f"<h1>TASK14 — ALL và SUPPORTED trên full F2</h1><p>Run {html.escape(summary['run_id'])}; nghiên cứu offline, chưa thay model chính thức.</p>"
        "<table><thead><tr><th>Tập so sánh</th><th>A_ALL MAPE</th><th>B_SUPPORTED MAPE</th><th>Delta B-A</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
        f"<p>OOF paired cluster bootstrap 95% CI của delta MAPE: {html.escape(str(ci))}. Validation CI95: {html.escape(str(val_ci))}.</p>"
        "<p>Validation CI chứa 0 nên chưa phân định được khác biệt; điều này không chứng minh tương đương. Quảng Ninh có validation N=25, không đủ để xếp hạng thành phố chắc chắn.</p>"
        f"<p>Gate candidate B: <strong>{html.escape(gate['status'])}</strong>.</p>"
        f"<p>Hướng nghiên cứu: {html.escape(gate['research_direction'])}</p>"
        "<p>Validation đã được xem qua nhiều vòng; đây không phải xác nhận độc lập. Nếu B thắng, estimator và reference fit pool cùng thay đổi nên chưa thể tách hiệu ứng. Ngưỡng 100 chưa chứng minh đủ diversity dự án/giá/diện tích.</p>"
        "<p>Target là giá chào, không phải giao dịch. Không dùng test target hoặc tạo test prediction.</p>"
        "</body></html>\n"
    )


def _package_versions() -> dict[str, Any]:
    versions = snapshot_protocol_v3.software_versions_v3()
    for package in ("pytest", "ruff"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    versions["platform"] = platform.platform()
    return versions


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None, help="Optional new output run ID")
    return parser.parse_args()


def main() -> None:
    started = utc_now()
    timer = time.perf_counter()
    args = _parse_args()
    run_id = args.run_id or f"run_{started.strftime('%Y%m%dT%H%M%SZ')}"
    if not re.fullmatch(r"run_[A-Za-z0-9T_\-]+", run_id):
        raise ValueError("run_id must be a safe run_ identifier")
    out_dir = OUTPUT_ROOT / run_id
    if out_dir.exists():
        raise FileExistsError(f"Output run already exists: {out_dir}")

    package_pins, contract = verify_package_inputs()
    baseline_pin_details, verified_sources, baseline_details = verify_baseline_pins()
    fold_path, fold_pin = verify_file_pin(
        FOLD_PATH,
        EXPECTED_BASELINE_HASHES["fold_manifest.json"],
        str(FOLD_PATH.relative_to(ROOT)),
    )
    fold_manifest = read_json(fold_path)
    train_payload = read_json(verified_sources["train_oof_predictions.json"])
    validation_payload = read_json(verified_sources["validation_predictions.json"])

    all_rows, load_audit = load_rows(contract, verified_sources)
    split_audit, fold_by_id = check_fold_contract(all_rows, fold_manifest, contract)
    by_id = rows_by_id(all_rows)
    train_rows = [by_id[item] for item in sorted(by_id) if by_id[item]["partition"] == "train"]
    validation_rows = [by_id[item] for item in sorted(by_id) if by_id[item]["partition"] == "validation"]
    cohort, cohort_check = cohort_counts(all_rows, contract)
    supported_train = [row for row in train_rows if row["city"] in market_scope.SUPPORTED_CITIES]
    sparse_train = [row for row in train_rows if row["city"] not in market_scope.SUPPORTED_CITIES]
    supported_validation = [row for row in validation_rows if row["city"] in market_scope.SUPPORTED_CITIES]
    sparse_validation = [row for row in validation_rows if row["city"] not in market_scope.SUPPORTED_CITIES]

    a_train = _prediction_records(train_payload, partition="train", variant="A_ALL")
    a_validation = _prediction_records(validation_payload, partition="validation", variant="A_ALL")
    _assert_prediction_alignment(a_train, train_rows, partition="train", fold_by_id=fold_by_id)
    _assert_prediction_alignment(a_validation, validation_rows, partition="validation")
    parity = baseline_reuse_parity(a_train, a_validation)
    a_train_map = _prediction_map(a_train)
    a_val_map = _prediction_map(a_validation)
    a_train_supported = [a_train_map[str(row["observation_id"])] for row in supported_train]
    a_train_sparse = [a_train_map[str(row["observation_id"])] for row in sparse_train]
    a_val_supported = [a_val_map[str(row["observation_id"])] for row in supported_validation]
    a_val_sparse = [a_val_map[str(row["observation_id"])] for row in sparse_validation]

    print(f"TASK14 preflight complete: {run_id}; fitting pooled SUPPORTED branch across {len(market_scope.SUPPORTED_CITIES)} cities.", flush=True)
    b_train_records: list[dict[str, Any]] = []
    b_oof_reference_audits = []
    fold_lookup = {int(item["fold"]): item for item in fold_manifest["folds"]}
    for fold_id in sorted(fold_lookup):
        fold = fold_lookup[fold_id]
        fit_rows_all = [by_id[str(item)] for item in fold["fit_ids"]]
        query_rows_all = [by_id[str(item)] for item in fold["oof_ids"]]
        fit_rows = [row for row in fit_rows_all if row["city"] in market_scope.SUPPORTED_CITIES]
        query_rows = [row for row in query_rows_all if row["city"] in market_scope.SUPPORTED_CITIES]
        fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
        query_clusters = {str(row["property_cluster_id"]) for row in query_rows}
        fit_listings = {str(row.get("source_listing_id") or "") for row in fit_rows}
        query_listings = {str(row.get("source_listing_id") or "") for row in query_rows}
        if fit_clusters & query_clusters:
            raise ValueError(f"SUPPORTED outer fit/query cluster overlap in fold {fold_id}")
        model, fit_audit = market_scope.fit_supported_model(fit_rows)
        predictions, refs, ref_audit = market_scope.predict_supported_model(model, query_rows)
        if fit_clusters & query_clusters:
            raise ValueError(f"SUPPORTED cluster overlap after reference transform in fold {fold_id}")
        for row, prediction, reference in zip(query_rows, predictions, refs, strict=True):
            observation_id = str(row["observation_id"])
            b_train_records.append(
                {
                    "observation_id": observation_id,
                    "source_listing_id": row.get("source_listing_id"),
                    "property_cluster_id": row.get("property_cluster_id"),
                    "partition": "train",
                    "variant": "B_SUPPORTED",
                    "fold": fold_id,
                    "asking_price_vnd": float(row["asking_price_vnd"]),
                    "prediction_vnd": float(prediction),
                    "city": row.get("city"),
                    "geo_scope": "GEO_present" if (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status") == "listing_valid" else "GEO_missing",
                    "reference_fallback_level": reference.get("fallback_level"),
                    "reference_support_clusters": int(reference.get("support_cluster_count") or 0),
                    "market_group": "SUPPORTED",
                }
            )
        b_oof_reference_audits.append(
            {
                "fold": fold_id,
                "fit_rows_all_scope": len(fit_rows_all),
                "fit_rows_supported": len(fit_rows),
                "fit_clusters_supported": len(fit_clusters),
                "query_rows_supported": len(query_rows),
                "outer_fit_query_cluster_overlap_count": len(fit_clusters & query_clusters),
                "outer_fit_query_listing_overlap_before_reference_exclusion": len(fit_listings & query_listings),
                "fit_audit": fit_audit,
                "query_reference_audit": ref_audit,
            }
        )
        print(f"  fold {fold_id}: fitted {len(fit_rows)} supported rows; predicted {len(query_rows)} supported OOF rows.", flush=True)
    if len(_prediction_map(b_train_records)) != EXPECTED_COUNTS["SUPPORTED"]["train"]:
        raise ValueError("SUPPORTED OOF prediction count is not 3,753")

    b_validation_records: list[dict[str, Any]] = []
    validation_model, validation_fit_audit = market_scope.fit_supported_model(supported_train)
    b_val_predictions, b_val_refs, b_val_reference_audit = market_scope.predict_supported_model(
        validation_model, supported_validation
    )
    fit_clusters = {str(row["property_cluster_id"]) for row in supported_train}
    query_clusters = {str(row["property_cluster_id"]) for row in supported_validation}
    fit_listings = {str(row.get("source_listing_id") or "") for row in supported_train}
    query_listings = {str(row.get("source_listing_id") or "") for row in supported_validation}
    if fit_clusters & query_clusters:
        raise ValueError("SUPPORTED validation clusters overlap supported train reference pool")
    for row, prediction, reference in zip(supported_validation, b_val_predictions, b_val_refs, strict=True):
        b_validation_records.append(
            {
                "observation_id": str(row["observation_id"]),
                "source_listing_id": row.get("source_listing_id"),
                "property_cluster_id": row.get("property_cluster_id"),
                "partition": "validation",
                "variant": "B_SUPPORTED",
                "fold": None,
                "asking_price_vnd": float(row["asking_price_vnd"]),
                "prediction_vnd": float(prediction),
                "city": row.get("city"),
                "geo_scope": "GEO_present" if (row.get("_geo_coordinate") or {}).get("coordinate_resolution_status") == "listing_valid" else "GEO_missing",
                "reference_fallback_level": reference.get("fallback_level"),
                "reference_support_clusters": int(reference.get("support_cluster_count") or 0),
                "market_group": "SUPPORTED",
            }
        )
    if len(_prediction_map(b_validation_records)) != EXPECTED_COUNTS["SUPPORTED"]["validation"]:
        raise ValueError("SUPPORTED validation prediction count is not 876")

    comparison_rows = {
        "train_oof_supported": supported_train,
        "validation_supported": supported_validation,
    }
    comparison_records = {
        "train_oof_supported": (a_train_supported, b_train_records),
        "validation_supported": (a_val_supported, b_validation_records),
    }
    comparisons = {
        dataset: same_population_comparison(dataset, comparison_rows[dataset], a_rec, b_rec)
        for dataset, (a_rec, b_rec) in comparison_records.items()
    }
    bootstrap = {
        dataset: _paired_bootstrap_for_population(comparison_rows[dataset], a_rec, b_rec)
        for dataset, (a_rec, b_rec) in comparison_records.items()
    }
    area_tail_cutoff = _area_tail_cutoff(train_rows)
    annotations = {
        "train_oof_supported": _slice_annotation(
            supported_train, a_train_supported, train_rows, area_tail_cutoff
        ),
        "validation_supported": _slice_annotation(
            supported_validation, a_val_supported, train_rows, area_tail_cutoff
        ),
    }
    slices = {
        dataset: _slice_metrics(
            comparison_rows[dataset],
            comparison_records[dataset][0],
            comparison_records[dataset][1],
            annotations[dataset],
        )
        for dataset in comparison_rows
    }
    metrics = {
        "schema_version": "luna-14-same-population-metrics-v1",
        "delta_definition": "B_SUPPORTED minus A_ALL; negative is lower error",
        "metric_definitions": {
            "MAPE_pct": "mean absolute percentage error, percent",
            "MdAPE_pct": "median absolute percentage error, percent",
            "MAE_vnd": "mean absolute error in VND",
            "MdAE_vnd": "median absolute error in VND",
            "R2": "coefficient of determination; null for constant targets or N < 2",
            "p90_APE_pct": "90th percentile absolute percentage error, percent",
            "p95_APE_pct": "95th percentile absolute percentage error, percent",
            "p99_APE_pct": "99th percentile absolute percentage error, percent",
            "max_APE_pct": "maximum absolute percentage error, percent",
            "within_10_pct": "share with APE <= 10%, percent",
            "within_20_pct": "share with APE <= 20%, percent",
            "within_30_pct": "share with APE <= 30%, percent",
        },
        "weighting": {
            "row_weighted": "each observation has equal weight",
            "equal_cluster_weighted": "each property_cluster_id has equal total weight",
            "macro_8_city_MAPE_pct": "arithmetic mean of city row-weighted MAPE over the same eight supported cities",
        },
        "comparisons": comparisons,
        "slices_using_original_u0_groups": slices,
        "descriptive_A_ALL": {
            "train_oof_all_4072": _descriptive_metrics(train_rows, a_train),
            "train_oof_sparse_319": _descriptive_metrics(sparse_train, a_train_sparse),
            "validation_all_949": _descriptive_metrics(validation_rows, a_validation),
            "validation_sparse_73": _descriptive_metrics(sparse_validation, a_val_sparse),
        },
        "train_only_project_price_area_descriptives": _train_descriptives(train_rows),
        "area_tail_definition": {
            "field": "area_m2",
            "cutoff": area_tail_cutoff,
            "quantile": AREA_TAIL_QUANTILE,
            "fit_population": "ALL train rows only",
            "same_grouping_for_A_and_B": True,
        },
        "paired_cluster_bootstrap": bootstrap,
        "validation_seen_in_prior_research_rounds": True,
    }

    reference_audit = {
        "train_oof_supported": b_oof_reference_audits,
        "validation_supported": {
            "fit_rows_supported": len(supported_train),
            "fit_clusters_supported": len(fit_clusters),
            "query_rows_supported": len(supported_validation),
            "outer_fit_query_cluster_overlap_count": len(fit_clusters & query_clusters),
            "outer_fit_query_listing_overlap_before_reference_exclusion": len(fit_listings & query_listings),
            "fit_audit": validation_fit_audit,
            "query_reference_audit": b_val_reference_audit,
        },
    }
    references = reference_pool_delta(
        {
            "train_oof_supported": (supported_train, a_train_supported, b_train_records),
            "validation_supported": (supported_validation, a_val_supported, b_validation_records),
        },
        reference_audit,
    )

    leaderboard_datasets = {
        "train_oof_supported": (supported_train, a_train_supported),
        "train_oof_all": (train_rows, a_train),
        "train_oof_sparse": (sparse_train, a_train_sparse),
        "validation_supported_A": (supported_validation, a_val_supported),
        "validation_supported_B": (supported_validation, b_validation_records),
        "validation_all": (validation_rows, a_validation),
        "validation_sparse": (sparse_validation, a_val_sparse),
    }
    # The supported rows need paired A/B entries in the leaderboard.
    leaderboard_datasets["train_oof_supported_B"] = (supported_train, b_train_records)
    leaderboard = _build_leaderboard(leaderboard_datasets)
    city_rows_by_dataset = {
        "train_oof_all": train_rows,
        "train_oof_supported": supported_train,
        "train_oof_sparse": sparse_train,
        "validation_all": validation_rows,
        "validation_supported": supported_validation,
        "validation_sparse": sparse_validation,
    }
    city_predictions = {"A_ALL": a_train + a_validation, "B_SUPPORTED": b_train_records + b_validation_records}
    city_metrics = _city_metrics_csv(city_rows_by_dataset, city_predictions)
    gate = _gate_result(metrics, city_metrics)
    metrics["gate"] = gate
    coverage = scope_coverage(
        cohort,
        train_rows,
        validation_rows,
        a_train,
        a_validation,
        b_train_records,
        b_validation_records,
    )

    feature_fields = list(snapshot_features_v3.FEATURE_SET_ALLOWLIST[market_scope.F2_FEATURE_SET])
    numeric_fields, categorical_fields = snapshot_features_v3._feature_columns(market_scope.F2_FEATURE_SET)
    registry = {
        "schema_version": "luna-14-experiment-registry-v1",
        "official_model_changed": False,
        "experiments": [
            {
                "id": "A_ALL",
                "population": "all pinned train/validation markets",
                "estimator": "reuse pinned U0 predictions; no refit",
                "train_rows": len(train_rows),
                "train_oof_predictions": len(a_train),
                "validation_rows": len(validation_rows),
                "validation_predictions": len(a_validation),
                "is_primary_comparison": "restricted to exact supported IDs when compared with B_SUPPORTED",
            },
            {
                "id": "B_SUPPORTED",
                "population": "one pooled model across fixed eight-city allowlist",
                "train_rows": len(supported_train),
                "train_unique_clusters": len({str(row["property_cluster_id"]) for row in supported_train}),
                "train_oof_predictions": len(b_train_records),
                "validation_rows": len(supported_validation),
                "validation_predictions": len(b_validation_records),
                "sparse_validation_predictions": 0,
                "estimator": "LightGBM log-price",
                "model_config": {**market_scope.MODEL_CONFIG, "seed": market_scope.MODEL_SEED},
                "feature_set": market_scope.F2_FEATURE_SET,
                "raw_semantic_feature_count": len(feature_fields),
                "raw_semantic_features": feature_fields,
                "numeric_raw_features": list(numeric_fields),
                "categorical_raw_features": list(categorical_fields),
                "preprocessing": "median numeric imputation with missing indicators, StandardScaler, UNKNOWN categorical imputation, one-hot handle_unknown=ignore; fit per outer-fit pool",
                "project_support": "fit per outer-fit pool; support never copied from full train",
                "reference_smoothing_strength": 0.0,
                "reference_training": "deterministic five-fold cluster OOF within outer fit; query cluster and all same-listing revisions excluded; query targets omitted",
                "reference_validation": "supported outer-fit pool only; query cluster and all same-listing revisions excluded; query targets omitted",
                "no_tuning_or_extra_blocks": True,
            },
        ],
    }
    cohort_output = {
        "schema_version": "luna-14-cohort-contract-v1",
        "source_contract_sha256": EXPECTED_PACKAGE_HASHES["market_scope_contract.json"],
        **cohort["selection"],
        "counts": cohort["counts"],
        "city_counts": cohort["city_counts"],
        "outer_fold_policy": "Intersect pinned05b fit/query IDs with the frozen eight-city allowlist; preserve original outer fold IDs and partitions; no split rebuild or rebalance.",
        "supported_branch_is_single_pooled_model": True,
        "train_targets_used_only_for_fit_and_allowed_training_references": True,
        "validation_targets_used_for_evaluation_only": True,
        "test_targets_used": False,
        "test_predictions_emitted": False,
    }
    cohort_counts_output = {
        "schema_version": "luna-14-cohort-counts-v1",
        **cohort["counts"],
        "city_counts": cohort["city_counts"],
    }
    scope_coverage_output = scope_coverage(
        cohort, train_rows, validation_rows, a_train, a_validation, b_train_records, b_validation_records
    )
    baseline_reuse_output = {
        **parity,
        "pinned_hashes": EXPECTED_BASELINE_HASHES,
        "train_oof_A_all_records": len(a_train),
        "validation_A_all_records": len(a_validation),
        "train_oof_A_supported_restricted": len(a_train_supported),
        "train_oof_A_sparse_descriptive": len(a_train_sparse),
        "validation_A_supported_restricted": len(a_val_supported),
        "validation_A_sparse_descriptive": len(a_val_sparse),
        "source_record_hashes_verified_before_prediction_read": True,
    }

    preregistered_gate = {
        "oof_primary_mape_delta_B_minus_A_at_most": -0.10,
        "oof_paired_cluster_bootstrap_ci95_upper_below": 0.0,
        "validation_876_mape_delta_at_most": 0.0,
        "validation_p95_ape_delta_at_most": 1.0,
        "city_validation_n_minimum_for_gate": 30,
        "city_mape_delta_maximum_for_gate": 1.0,
        "candidate_is_research_only": True,
        "official_adoption_even_if_passed": False,
        "historical_selection_lock_modified": False,
    }
    limitations = {
        "schema_version": "luna-14-limitations-v1",
        "items": [
            "The eight-city allowlist and 100-cluster threshold define a research cohort; they do not establish sufficiency for project, price, or area diversity.",
            "If B_SUPPORTED wins, both the estimator fit pool and reference fit pool change; this experiment cannot isolate model negative transfer from reference-pooling effects.",
            "Validation has been viewed in prior research rounds and is not independent confirmation.",
            "Quang Ninh validation N=25 is too small for confident city ranking; city results and intervals are descriptive.",
            "If a paired confidence interval contains zero, the result is inconclusive and does not prove equivalence.",
            "The outcome concerns asking-price estimates, not transaction prices or an accuracy ceiling.",
            "A_ALL sparse predictions are descriptive only. No hybrid B_SUPPORTED plus A_ALL sparse service route is evaluated.",
            "No test targets were loaded into modeling rows, no test metrics were computed, and no test predictions were emitted.",
        ],
        "interpretation": (
            "A B win is evidence only that the restricted training pipeline improves on the same supported population. "
            "If A is as good or better, continuing ALL has broader coverage but does not prove reliability in every market."
        ),
    }
    checks = {
        "task_package_hashes_match": True,
        "baseline_artifact_hashes_match": True,
        "inherited_source_code_hashes_match": True,
        "cohort_counts_match": cohort_check,
        "outer_fold_ids_and_clusters_valid": split_audit,
        "A_ALL_prediction_parity": parity,
        "A_B_supported_OOF_exact_IDs_and_fold_ids": True,
        "A_B_supported_validation_exact_IDs_and_ground_truth": True,
        "B_supported_train_oof_count": len(b_train_records) == 3753,
        "B_supported_validation_count": len(b_validation_records) == 876,
        "B_sparse_predictions_count": 0,
        "B_reference_audits": reference_audit,
        "test_targets_decoded": load_audit["test_targets_decoded"],
        "test_predictions_emitted": False,
        "official_model_changed": False,
    }
    if not checks["A_B_supported_OOF_exact_IDs_and_fold_ids"] or not checks["A_B_supported_validation_exact_IDs_and_ground_truth"]:
        raise ValueError("Primary A/B population pairing check failed")
    if any(int(audit["query_reference_audit"]["query_cluster_overlap_before_transform"]) != 0 for audit in b_oof_reference_audits):
        raise ValueError("B OOF reference pool leaked an outer held-out cluster")
    if int(b_val_reference_audit["query_cluster_overlap_before_transform"]) != 0:
        raise ValueError("B validation reference pool overlaps a query cluster")

    summary = {
        "schema_version": "luna-14-summary-v1",
        "task_id": market_scope.TASK_ID,
        "run_id": run_id,
        "status": "completed_research_comparison",
        "official_model_changed": False,
        "counts": EXPECTED_COUNTS,
        "primary_oof_delta_MAPE_pct_points": comparisons["train_oof_supported"]["delta_B_minus_A"]["row_weighted"]["MAPE_pct"],
        "primary_validation_delta_MAPE_pct_points": comparisons["validation_supported"]["delta_B_minus_A"]["row_weighted"]["MAPE_pct"],
        "paired_oof_ci95_MAPE_pct_points": bootstrap["train_oof_supported"]["row_weighted"]["delta_ci_95"]["MAPE_pct"],
        "paired_validation_ci95_MAPE_pct_points": bootstrap["validation_supported"]["row_weighted"]["delta_ci_95"]["MAPE_pct"],
        "candidate_gate": gate["status"],
        "research_direction": gate["research_direction"],
        "val_independent_confirmation": False,
        "test_targets_used": False,
        "test_predictions_emitted": False,
    }
    report_txt = _report_text(summary, metrics, gate)
    report_html = _report_html(summary, metrics, gate)
    overall_columns = [
        "dataset", "variant", "weighting", "N", "clusters", "macro_8_city_MAPE_pct",
        "MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "R2", "p90_APE_pct",
        "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within_10_pct",
        "within_20_pct", "within_30_pct",
    ]
    city_columns = [
        "dataset", "city_source_label", "market_group", "N", "clusters", "sample_size_status",
        "A_ALL_MAPE_pct", "A_ALL_p95_APE_pct", "B_SUPPORTED_MAPE_pct",
        "B_SUPPORTED_p95_APE_pct", "delta_B_minus_A_MAPE_pct",
    ] + [
        f"{prefix}_{metric}"
        for metric in (
            "MAPE_pct", "MdAPE_pct", "MAE_vnd", "MdAE_vnd", "R2", "p90_APE_pct",
            "p95_APE_pct", "p99_APE_pct", "max_APE_pct", "within_10_pct",
            "within_20_pct", "within_30_pct",
        )
        for prefix in ("A_ALL", "B_SUPPORTED", "delta_B_minus_A")
    ]
    source_input_hashes = {
        name: detail for name, detail in baseline_pin_details.items()
    }
    source_input_hashes["05b_fold_manifest"] = fold_pin
    source_input_hashes["task_package"] = package_pins
    source_input_hashes["baseline_manifest_sha256"] = EXPECTED_BASELINE_HASHES["manifest.json"]
    source_input_hashes["baseline_train_prediction_sha256"] = EXPECTED_BASELINE_HASHES["train_oof_predictions.json"]
    source_input_hashes["baseline_validation_prediction_sha256"] = EXPECTED_BASELINE_HASHES["validation_predictions.json"]
    source_input_hashes["export_map"] = {"used": any(detail.get("source") != "direct" for detail in baseline_pin_details.values()) or fold_pin.get("source") != "direct"}

    code_hashes = {
        "src/avm/modeling/luna_14_market_scope.py": sha256_file(ROOT / "src/avm/modeling/luna_14_market_scope.py"),
        "scripts/run_luna_14_market_scope.py": sha256_file(Path(__file__).resolve()),
        **baseline_details["code_fingerprint"]["inherited_locked_files"],
    }
    command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    fold_ids = [
        {
            "fold": item["fold"],
            "fit_ids_sha256": item["fit_ids_sha256"],
            "query_ids_sha256": item["query_ids_sha256"],
            "fit_rows": item["fit_rows"],
            "query_rows": item["query_rows"],
            "supported_fit_rows": item["supported_fit_rows"],
            "supported_query_rows": item["supported_query_rows"],
        }
        for item in split_audit["folds"]
    ]
    output_files = {
        "cohort_contract.json": cohort_output,
        "cohort_counts.json": cohort_counts_output,
        "experiment_registry.json": registry,
        "baseline_reuse_parity.json": baseline_reuse_output,
        "train_oof_predictions.json": {
            "schema_version": "luna-14-train-oof-predictions-v1",
            "partition": "train",
            "variant_counts": {"A_ALL": len(a_train), "B_SUPPORTED": len(b_train_records)},
            "records": sorted(a_train + b_train_records, key=lambda item: (item["variant"], item.get("fold") if item.get("fold") is not None else -1, item["observation_id"])),
        },
        "validation_predictions.json": {
            "schema_version": "luna-14-validation-predictions-v1",
            "partition": "validation",
            "variant_counts": {"A_ALL": len(a_validation), "B_SUPPORTED": len(b_validation_records)},
            "records": sorted(a_validation + b_validation_records, key=lambda item: (item["variant"], item["observation_id"])),
        },
        "metrics_same_population.json": metrics,
        "paired_cluster_bootstrap.json": {
            "schema_version": "luna-14-paired-cluster-bootstrap-v1",
            "primary_comparisons": bootstrap,
        },
        "reference_pool_delta.json": references,
        "scope_coverage.json": scope_coverage_output,
        "summary.json": summary,
        "checks.json": checks,
        "limitations.json": limitations,
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    for name, payload in output_files.items():
        write_json(out_dir / name, payload)
    _write_csv(out_dir / "overall_and_macro_leaderboard.csv", leaderboard, overall_columns)
    _write_csv(out_dir / "city_metrics.csv", city_metrics, city_columns)
    (out_dir / "report.txt").write_text(report_txt, encoding="utf-8")
    (out_dir / "report.html").write_text(report_html, encoding="utf-8")
    handoff = {
        "schema_version": "luna-14-handoff-v1",
        "task_id": market_scope.TASK_ID,
        "run_id": run_id,
        "status": "completed_research_comparison",
        "official_model_changed": False,
        "manifest_path": str((out_dir / "manifest.json").relative_to(ROOT)),
        "primary_metrics": {
            "oof_supported_delta_MAPE_pct_points": summary["primary_oof_delta_MAPE_pct_points"],
            "oof_supported_ci95": summary["paired_oof_ci95_MAPE_pct_points"],
            "validation_supported_delta_MAPE_pct_points": summary["primary_validation_delta_MAPE_pct_points"],
            "validation_supported_ci95": summary["paired_validation_ci95_MAPE_pct_points"],
        },
        "candidate_gate": gate["status"],
        "research_direction": gate["research_direction"],
        "test_targets_used": False,
        "test_predictions_emitted": False,
        "open_limitations": [
            "Validation is not independent confirmation.",
            "A win cannot be attributed solely to estimator population because reference pool changes too.",
            "The support threshold does not prove project/price/area diversity sufficiency.",
        ],
    }
    write_json(out_dir / "handoff.json", handoff)
    output_hashes = {}
    for path in sorted(out_dir.iterdir()):
        if path.is_file():
            output_hashes[path.name] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    ended = utc_now()
    elapsed = time.perf_counter() - timer
    manifest = {
        "schema_version": "luna-14-market-scope-manifest-v1",
        "task_id": market_scope.TASK_ID,
        "run_id": run_id,
        "status": "completed_research_comparison",
        "created_at_utc": utc_text(started),
        "completed_at_utc": utc_text(ended),
        "runtime_seconds": elapsed,
        "command": command,
        "working_directory": str(ROOT),
        "versions": _package_versions(),
        "configuration": {
            "A_ALL": "pinned U0 predictions reused without refit",
            "B_SUPPORTED": {
                "feature_set": market_scope.F2_FEATURE_SET,
                "model": "lightgbm_log",
                "model_config": {**market_scope.MODEL_CONFIG, "seed": market_scope.MODEL_SEED},
                "reference_smoothing_strength": 0.0,
                "outer_folds": fold_ids,
                "inner_reference_folds": 5,
            },
            "preregistered_gate": preregistered_gate,
            "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED},
        },
        "input_hashes": source_input_hashes,
        "inherited_code_hashes": code_hashes,
        "output_hashes": output_hashes,
        "loading_audit": load_audit,
        "no_test_targets_used": True,
        "test_predictions_emitted": False,
        "official_model_changed": False,
    }
    write_json(out_dir / "manifest.json", manifest)
    print(f"TASK14 completed: {out_dir}", flush=True)
    print(f"  OOF supported delta MAPE B-A: {summary['primary_oof_delta_MAPE_pct_points']:.6f} pp", flush=True)
    print(f"  Validation supported delta MAPE B-A: {summary['primary_validation_delta_MAPE_pct_points']:.6f} pp", flush=True)
    print(f"  Candidate gate: {gate['status']}; official model unchanged.", flush=True)


if __name__ == "__main__":
    main()
