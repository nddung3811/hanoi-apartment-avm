"""TASK11 fixed-U0 residual LightGBM research experiment.

This module is deliberately isolated from the shared pipeline.  It reuses the
exact TASK10 full-F2 reference engine and pinned U0 predictions, creates a
separate inner-OOF reference plane for the full training population, and never
loads the test partition.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TASK_ID = "TASK_11_residual_lightgbm"
BASELINE_REL = Path(
    "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/"
    "run_20261008T235959Z_retry5"
)
TASK_PACKAGE_REL = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261009_reference_wave"
)
AFTER_TASK10_REL = TASK_PACKAGE_REL / "after_task10"
TASK10_RUN_REL = Path(
    "reports/avm/coordination_v115/luna_delivery/TASK_10_reference_diagnostics/"
    "run_20261009T044556Z"
)
OUTPUT_ROOT = ROOT / "reports/avm/coordination_v115/luna_delivery" / TASK_ID

PINNED = {
    "reference_wave_manifest": (
        "bb4ca448301a86588e9623474d79903e" "cd2c2c1b9a32702024245b01c55756d4"
    ),
    "reference_wave_handoff": (
        "60527ca1144712eddd462cc3807218a4" "af8ff14e0d38f0a56dea78bde1e0bcb3"
    ),
    "results_available": (
        "8425daf8053566229a8f5369988b5298" "bc66eb0c0011e0039d755c95e0345469"
    ),
    "task11_prompt": "b8c7e7df727dd2cf731e006512b037ca28b820bfa2a18f0e14a2bd34d3778835",
    "after_task10_manifest": (
        "94ef840c4da278c599e2e54e0a4e8579b" "1cf6f32e78f12ab06308b75999568fb"
    ),
    "after_task10_handoff": (
        "bc1a7ba178f9062c27d7529e1f9d9331" "a133c586f2db0087ff4b92a087e5237b"
    ),
    "task10_manifest": (
        "fc02b24dbb4128d0f42bf7201c38fc48" "5451a264c95c06a6c1b284cc74091418"
    ),
    "baseline_manifest": (
        "022b4f28b03a234cdef79eb161704a584" "c9430af41084dfbd29f4a12741f411e"
    ),
    "fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
    "task10_module": "5d7882ab680be050e04b261488c26663662532f3ddd443a83121fa08ed3a2333",
    "task10_runner": "fe784fea50aef35f748b75ce56ab6bf77b35bf6c9c4627bb812b0ba1b96f0f32",
    "task14_module": "1a671458ae52fab7be2fb6b30a7f41eadbf4a90325f7edeefb2d96437280e7e6",
    "task14_runner": "639ef0ab922cc6e77c181410f7ae333d9b98e81c734b489d4607da6b0659a5e3",
    "train_oof_predictions": (
        "9dac35d5e6340dc8df6146115ac2e02e6f6" "ddd81a2d91e5527bea652a73f223f"
    ),
    "validation_predictions": (
        "9447e6a3ef7edec9f3c34408389ce0cbe1fb" "67460c7d39b782689d6066d4a80e"
    ),
}

TASK10_ARTIFACTS = {
    "fold_reference_contract.json": {
        "sha256": "c407a5ef7f5a1277269002b830eca0671a51515235dfe8caa75c938cd5d30b69",
        "bytes": 11186504,
    },
    "cross_fitted_training_reference_features.json": {
        "sha256": "e196327cfceaa80d83de05e76f26e5401d60838a5b1efc867ca2acb90e102fa0",
        "bytes": 16686677,
    },
    "outer_query_reference_features.json": {
        "sha256": "2ec3cf8b0b5d13cdd8d607ea9d302c955b113083ffdcf5447ef48c37eda4280f",
        "bytes": 4176090,
    },
    "validation_query_reference_features.json": {
        "sha256": "9d24294a17a47626b3d3f159e9754db96f266232c18d56670bf57d9dbc3e94d7",
        "bytes": 982131,
    },
}

EXPECTED_COUNTS = {
    "train": 4072,
    "train_clusters": 3921,
    "validation": 949,
    "validation_clusters": 905,
}
EXPECTED_U0_MAPE = {"train_oof": 11.804843363940046, "validation": 10.585980416939343}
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
REFERENCE_FIELDS = (
    "reference_ppsqm_log",
    "reference_support_clusters_log1p",
    "area_times_reference_price_log",
    "reference_fallback_level",
)
REFERENCE_LEVELS = {"project", "city_district", "city", "global"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _ids_sha256(values: Any) -> str:
    normalized = sorted(str(value) for value in values)
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, value: Any) -> None:
    payload = _json_safe(value)
    path.write_text(
        json.dumps(
            payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )


def _checked_file(path: Path, expected_sha256: str, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Pinned input is missing: {label}: {path}")
    observed = _sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(
            f"Pinned input hash drift for {label}: expected {expected_sha256}, "
            f"observed {observed}"
        )
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "bytes": path.stat().st_size,
        "expected_sha256": expected_sha256,
        "observed_sha256": observed,
        "match": True,
    }


def _verify_manifest_outputs(
    run_dir: Path, manifest: dict[str, Any], *, label: str
) -> dict[str, dict[str, Any]]:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError(f"{label} manifest has no output registry")
    verified: dict[str, dict[str, Any]] = {}
    for name, metadata in sorted(outputs.items()):
        if Path(name).name != name or not isinstance(metadata, dict):
            raise ValueError(f"Unsafe or malformed output entry in {label}: {name}")
        path = run_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"{label} output missing: {path}")
        observed = _sha256_file(path)
        expected = str(metadata.get("sha256") or "")
        expected_bytes = int(metadata.get("bytes", -1))
        actual_bytes = path.stat().st_size
        if observed != expected or actual_bytes != expected_bytes:
            raise ValueError(f"{label} output hash/size mismatch: {name}")
        verified[name] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "bytes": actual_bytes,
            "sha256": observed,
            "match": True,
        }
    return verified


def _verify_code_fingerprint(task10_manifest: dict[str, Any]) -> dict[str, Any]:
    fingerprint = task10_manifest.get("code_fingerprint")
    if not isinstance(fingerprint, dict):
        raise ValueError("Pinned TASK10 manifest has no code fingerprint")
    result: dict[str, Any] = {}
    entries: list[tuple[str, str, str]] = []
    for key, metadata in fingerprint.get("inherited_baseline_code", {}).items():
        if key in {"task14_reference_helper", "task14_runner_helper"}:
            relative = str(metadata.get("path") or "").replace("\\", "/")
            expected = str(metadata.get("expected_sha256") or "")
        else:
            relative = key
            expected = str(metadata.get("expected_sha256") or "")
        if not relative or not expected:
            raise ValueError(f"Malformed inherited code fingerprint: {key}")
        entries.append((key, relative, expected))
    for key, metadata in fingerprint.get("task_code", {}).items():
        relative = key.replace("\\", "/")
        expected = str(metadata.get("sha256") or "")
        if not relative or not expected:
            raise ValueError(f"Malformed TASK10 task-code fingerprint: {key}")
        entries.append((key, relative, expected))
    for label, relative, expected in entries:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Pinned helper/code missing: {relative}")
        observed = _sha256_file(path)
        if observed != expected:
            raise ValueError(f"Pinned helper/code changed since TASK10: {relative}")
        result[label] = {
            "path": relative,
            "expected_sha256": expected,
            "observed_sha256": observed,
            "match": True,
        }
    for label, relative, expected in (
        (
            "task10_module",
            "src/avm/modeling/luna_10_reference_diagnostics.py",
            PINNED["task10_module"],
        ),
        (
            "task10_runner",
            "scripts/run_luna_10_reference_diagnostics.py",
            PINNED["task10_runner"],
        ),
    ):
        path = ROOT / relative
        detail = _checked_file(path, expected, label=label)
        result[label] = detail
    return result


def verify_inputs() -> dict[str, Any]:
    """Verify all pinned prompt, baseline, TASK10, and helper bytes before use."""
    input_hashes: dict[str, Any] = {}
    package_manifest_path = ROOT / TASK_PACKAGE_REL / "manifest.json"
    package_manifest_pin = _checked_file(
        package_manifest_path,
        PINNED["reference_wave_manifest"],
        label="reference-wave manifest",
    )
    package_manifest = _read_json(package_manifest_path)
    input_hashes["reference_wave_manifest"] = package_manifest_pin
    for filename, pin_name in (
        ("handoff.json", "reference_wave_handoff"),
        ("results_available.json", "results_available"),
        ("11_residual_lightgbm_prompt.txt", "task11_prompt"),
    ):
        path = ROOT / TASK_PACKAGE_REL / filename
        detail = _checked_file(path, PINNED[pin_name], label=pin_name)
        metadata = package_manifest.get("outputs", {}).get(filename, {})
        if detail["bytes"] != int(metadata.get("bytes", -1)) or detail[
            "observed_sha256"
        ] != metadata.get("sha256"):
            raise ValueError(f"Reference-wave package manifest entry drift: {filename}")
        input_hashes[pin_name] = detail

    after_manifest_path = ROOT / AFTER_TASK10_REL / "manifest.json"
    after_manifest_pin = _checked_file(
        after_manifest_path,
        PINNED["after_task10_manifest"],
        label="after-task10 package manifest",
    )
    after_manifest = _read_json(after_manifest_path)
    input_hashes["after_task10_package_manifest"] = after_manifest_pin
    after_outputs = _verify_manifest_outputs(
        ROOT / AFTER_TASK10_REL, after_manifest, label="after-task10"
    )
    after_handoff_path = ROOT / AFTER_TASK10_REL / "handoff.json"
    after_handoff_pin = _checked_file(
        after_handoff_path, PINNED["after_task10_handoff"], label="after-task10 handoff"
    )
    input_hashes["after_task10_handoff"] = after_handoff_pin
    after_handoff = _read_json(after_handoff_path)
    if after_handoff.get("task10_manifest_sha256") != PINNED["task10_manifest"]:
        raise ValueError(
            "After-task10 handoff does not pin the required TASK10 manifest"
        )
    if str(after_handoff.get("task10_run", "")).replace("\\", "/") != str(
        TASK10_RUN_REL
    ).replace("\\", "/"):
        raise ValueError("After-task10 handoff points to a different TASK10 run")
    if (
        after_outputs.get("handoff.json", {}).get("sha256")
        != PINNED["after_task10_handoff"]
    ):
        raise ValueError("After-task10 package manifest does not bind handoff.json")

    task10_dir = ROOT / TASK10_RUN_REL
    task10_manifest_path = task10_dir / "manifest.json"
    task10_manifest_pin = _checked_file(
        task10_manifest_path, PINNED["task10_manifest"], label="TASK10 final manifest"
    )
    input_hashes["task10_manifest"] = task10_manifest_pin
    task10_manifest = _read_json(task10_manifest_path)
    if (
        task10_manifest.get("run_id") != "run_20261009T044556Z"
        or task10_manifest.get("task_id") != "TASK_10_reference_diagnostics"
    ):
        raise ValueError("Pinned TASK10 run identity changed")
    task10_outputs = _verify_manifest_outputs(
        task10_dir, task10_manifest, label="TASK10"
    )
    input_hashes["task10_outputs"] = task10_outputs
    if len(task10_outputs) != 19:
        raise ValueError(f"Unexpected TASK10 output count: {len(task10_outputs)}")

    artifacts: dict[str, Path] = {}
    reference_artifacts = after_handoff.get("reference_artifacts")
    if not isinstance(reference_artifacts, dict):
        raise ValueError("After-task10 handoff has no reference artifact pins")
    expected_labels = {
        "fold_reference_contract": "fold_reference_contract.json",
        "cross_fitted_training_reference_features": (
            "cross_fitted_training_reference_features.json"
        ),
        "outer_query_reference_features": "outer_query_reference_features.json",
        "validation_query_reference_features": (
            "validation_query_reference_features.json"
        ),
    }
    for label, filename in expected_labels.items():
        spec = reference_artifacts.get(label)
        expected = TASK10_ARTIFACTS[filename]
        if not isinstance(spec, dict):
            raise ValueError(f"Missing TASK10 handoff artifact pin: {label}")
        path = ROOT / str(spec.get("path") or "")
        if path.resolve() != (task10_dir / filename).resolve():
            raise ValueError(
                f"TASK10 handoff path is not the exact pinned run: {label}"
            )
        if (
            spec.get("sha256") != expected["sha256"]
            or int(spec.get("bytes", -1)) != expected["bytes"]
        ):
            raise ValueError(f"TASK10 handoff artifact pin changed: {label}")
        detail = _checked_file(path, expected["sha256"], label=f"TASK10 {label}")
        if detail["bytes"] != expected["bytes"]:
            raise ValueError(f"TASK10 artifact byte count changed: {label}")
        manifest_entry = task10_outputs.get(filename, {})
        if (
            manifest_entry.get("sha256") != expected["sha256"]
            or manifest_entry.get("bytes") != expected["bytes"]
        ):
            raise ValueError(
                f"TASK10 manifest does not bind the expected artifact: {label}"
            )
        artifacts[label] = path
        input_hashes[label] = detail

    code_fingerprint = _verify_code_fingerprint(task10_manifest)
    input_hashes["inherited_code_fingerprint"] = code_fingerprint
    for label, relative, expected in (
        (
            "task14_reference_helper",
            "src/avm/modeling/luna_14_market_scope.py",
            PINNED["task14_module"],
        ),
        (
            "task14_runner_helper",
            "scripts/run_luna_14_market_scope.py",
            PINNED["task14_runner"],
        ),
    ):
        detail = _checked_file(ROOT / relative, expected, label=label)
        input_hashes[label] = detail

    # The pinned TASK10 loader owns target scrubbing and inherited source checks.
    from avm.modeling import luna_10_reference_diagnostics as task10

    task10_inputs, verified, preflight, wave_handoff, results_available = (
        task10.verify_inputs()
    )
    if (
        task10_inputs.get("baseline_manifest", {}).get("observed_sha256")
        != PINNED["baseline_manifest"]
    ):
        raise ValueError("Pinned U0 baseline manifest changed")
    if (
        task10_inputs.get("train_oof_predictions", {}).get("observed_sha256")
        != PINNED["train_oof_predictions"]
    ):
        raise ValueError("Pinned U0 OOF artifact changed")
    if (
        task10_inputs.get("validation_predictions", {}).get("observed_sha256")
        != PINNED["validation_predictions"]
    ):
        raise ValueError("Pinned U0 validation artifact changed")
    input_hashes["task10_loader_inputs"] = task10_inputs

    return {
        "input_hashes": input_hashes,
        "verified": verified,
        "preflight": preflight,
        "wave_handoff": wave_handoff,
        "results_available": results_available,
        "after_task10_handoff": after_handoff,
        "task10_manifest": task10_manifest,
        "task10_outputs": task10_outputs,
        "artifacts": artifacts,
        "task10_module": task10,
    }


def _require_finite_positive(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be positive and finite")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be positive and finite") from exc
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return numeric


def _close(
    left: Any,
    right: Any,
    *,
    label: str,
    relative: float = 1e-12,
    absolute: float = 1e-7,
) -> None:
    a = float(left)
    b = float(right)
    if (
        not math.isfinite(a)
        or not math.isfinite(b)
        or not math.isclose(a, b, rel_tol=relative, abs_tol=absolute)
    ):
        raise ValueError(f"Reference/matrix parity failed for {label}: {a!r} != {b!r}")


def _reference_adapter(record: dict[str, Any], *, training: bool) -> dict[str, Any]:
    total = _require_finite_positive(
        record.get("reference_total_price_vnd"), "reference_total_price_vnd"
    )
    ppsqm = _require_finite_positive(record.get("reference_ppsqm"), "reference_ppsqm")
    support = record.get("reference_support_clusters")
    if isinstance(support, bool) or not isinstance(support, int) or support < 0:
        raise ValueError("reference_support_clusters must be a non-negative integer")
    reference_log = math.log(total)
    expected_log_key = "training_ref_log" if training else "query_ref_log"
    if record.get(expected_log_key) is None:
        raise ValueError(f"Missing {expected_log_key} on a positive reference")
    _close(
        record[expected_log_key],
        reference_log,
        label=expected_log_key,
        relative=0.0,
        absolute=1e-12,
    )
    if record.get("smoothing_strength") != REFERENCE_SMOOTHING:
        raise ValueError("Reference smoothing drifted from the fixed U0 value")
    if record.get("query_target_in_reference_inputs") is not False:
        raise ValueError("A reference record reports query target in reference inputs")
    fallback = str(record.get("reference_fallback_level") or "")
    if fallback not in REFERENCE_LEVELS:
        raise ValueError(
            f"Reference fallback level is missing or unknown: {fallback!r}"
        )
    return {
        "reference_ppsqm": ppsqm,
        "baseline_total_price_vnd": total,
        "support_cluster_count": support,
        "fallback_level": fallback,
        "reference_log": reference_log,
        "reference_role": record.get("reference_role"),
        "inner_fold": record.get("inner_fold"),
    }


def _fresh_reference_adapter(
    reference: dict[str, Any], *, training: bool
) -> dict[str, Any]:
    total = _require_finite_positive(
        reference.get("baseline_total_price_vnd"), "fresh baseline_total_price_vnd"
    )
    ppsqm = _require_finite_positive(
        reference.get("reference_ppsqm"), "fresh reference_ppsqm"
    )
    support = int(reference.get("support_cluster_count") or 0)
    if support < 0:
        raise ValueError("Fresh reference support must not be negative")
    fallback = str(reference.get("fallback_level") or "")
    if fallback not in REFERENCE_LEVELS:
        raise ValueError(
            f"Fresh reference fallback level is missing or unknown: {fallback!r}"
        )
    return {
        "reference_ppsqm": ppsqm,
        "baseline_total_price_vnd": total,
        "support_cluster_count": support,
        "fallback_level": fallback,
        "reference_log": math.log(total),
        "reference_role": "training_crossfit" if training else "query",
        "inner_fold": reference.get("oof_fold"),
    }


def _assert_cache_matches_fresh(
    cached: dict[str, Any],
    fresh: dict[str, Any],
    row: dict[str, Any],
    *,
    training: bool,
    expected_outer_fold: int | None,
) -> dict[str, Any]:
    if str(cached.get("observation_id")) != str(row["observation_id"]):
        raise ValueError("TASK10 reference cache observation ID mismatch")
    for key in ("property_cluster_id", "source_listing_id"):
        if str(cached.get(key) or "") != str(row.get(key) or ""):
            raise ValueError(f"TASK10 reference cache identity mismatch: {key}")
    _close(
        cached.get("area_m2"),
        row.get("area_m2"),
        label="area_m2",
        relative=0.0,
        absolute=0.0,
    )
    if (
        expected_outer_fold is not None
        and int(cached.get("outer_fold", -1)) != expected_outer_fold
    ):
        raise ValueError("TASK10 crossfit cache was read from the wrong outer fold")
    if training:
        if (
            cached.get("reference_role") != "training_crossfit"
            or cached.get("query_ref_log") is not None
        ):
            raise ValueError("TASK10 training reference cache has the wrong role")
        if int(cached.get("inner_fold", -1)) < 0:
            raise ValueError("TASK10 training cache is missing inner_fold")
    else:
        if cached.get("reference_role") not in {"outer_query", "validation_query"}:
            raise ValueError("TASK10 query reference cache has the wrong role")
        if cached.get("training_ref_log") is not None:
            raise ValueError("TASK10 query reference cache must not be a fit reference")
    cached_ref = _reference_adapter(cached, training=training)
    fresh_ref = _fresh_reference_adapter(fresh, training=training)
    if training and int(cached.get("inner_fold")) != int(fresh.get("oof_fold", -1)):
        raise ValueError(
            "TASK10 cached inner fold differs from the current pinned reference engine"
        )
    for field in ("reference_ppsqm", "baseline_total_price_vnd", "reference_log"):
        _close(cached_ref[field], fresh_ref[field], label=field)
    if cached_ref["support_cluster_count"] != fresh_ref["support_cluster_count"]:
        raise ValueError(
            "TASK10 reference support differs from the current pinned engine"
        )
    if cached_ref["fallback_level"] != fresh_ref["fallback_level"]:
        raise ValueError("TASK10 fallback level differs from the current pinned engine")
    return cached_ref


def _cache_to_record(record: dict[str, Any], *, training: bool) -> dict[str, Any]:
    adapted = _reference_adapter(record, training=training)
    return {
        "reference_ppsqm": adapted["reference_ppsqm"],
        "baseline_total_price_vnd": adapted["baseline_total_price_vnd"],
        "support_cluster_count": adapted["support_cluster_count"],
        "fallback_level": adapted["fallback_level"],
        "reference_log": adapted["reference_log"],
        "observation_id": str(record["observation_id"]),
        "property_cluster_id": str(record["property_cluster_id"]),
        "source_listing_id": str(record["source_listing_id"]),
    }


def _reference_rows_by_id(
    records: list[dict[str, Any]], *, label: str
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for record in records:
        observation_id = str(record.get("observation_id") or "")
        if not observation_id or observation_id in output:
            raise ValueError(
                f"Missing or duplicate reference observation ID in {label}"
            )
        output[observation_id] = record
    return output


def _validate_task10_reference_contract(
    contract: dict[str, Any],
    crossfit_payload: dict[str, Any],
    outer_payload: dict[str, Any],
    validation_payload: dict[str, Any],
    fold_manifest: dict[str, Any],
) -> dict[str, Any]:
    if contract.get("schema_version") != "task10-fold-reference-contract-v1":
        raise ValueError("TASK10 fold reference contract schema changed")
    if contract.get("baseline_manifest_sha256") != PINNED["baseline_manifest"]:
        raise ValueError("TASK10 reference contract baseline pin changed")
    if contract.get("fold_manifest_sha256") != PINNED["fold_manifest"]:
        raise ValueError("TASK10 reference contract fold pin changed")
    if (
        contract.get("test_partition_loaded") is not False
        or contract.get("test_targets_used") is not False
    ):
        raise ValueError("TASK10 reference contract reports test access")
    contract_digest = contract.get("contract_sha256")
    contract_payload = {
        key: value for key, value in contract.items() if key != "contract_sha256"
    }
    if not contract_digest or _canonical_sha256(contract_payload) != contract_digest:
        raise ValueError("TASK10 reference contract self-hash mismatch")
    pool = contract.get("reference_pool_contract", {})
    if pool.get("smoothing_strength") != REFERENCE_SMOOTHING:
        raise ValueError("TASK10 reference contract smoothing changed")
    if pool.get("hierarchy") != "project -> city_district -> city -> global":
        raise ValueError("TASK10 reference hierarchy changed")
    crossfit = crossfit_payload.get("records")
    outer = outer_payload.get("records")
    validation = validation_payload.get("records")
    if not isinstance(crossfit, list) or len(crossfit) != 16288:
        raise ValueError("Pinned TASK10 crossfit cache must contain exactly 16288 rows")
    if not isinstance(outer, list) or len(outer) != EXPECTED_COUNTS["train"]:
        raise ValueError(
            "Pinned TASK10 outer-query references must cover 4072 train rows"
        )
    if (
        not isinstance(validation, list)
        or len(validation) != EXPECTED_COUNTS["validation"]
    ):
        raise ValueError(
            "Pinned TASK10 validation-query references must cover 949 rows"
        )
    if crossfit_payload.get("key") != ["outer_fold", "inner_fold", "observation_id"]:
        raise ValueError("TASK10 inner-reference cache key changed")
    if outer_payload.get("key") != ["outer_fold", "observation_id"]:
        raise ValueError("TASK10 outer-query cache key changed")
    if validation_payload.get("key") != ["observation_id"]:
        raise ValueError("TASK10 validation-query cache key changed")
    expected_folds = {int(item["fold"]) for item in fold_manifest["folds"]}
    crossfit_keys = set()
    counts_by_outer: dict[int, int] = defaultdict(int)
    for record in crossfit:
        key = (
            int(record["outer_fold"]),
            int(record["inner_fold"]),
            str(record["observation_id"]),
        )
        if key in crossfit_keys:
            raise ValueError(
                "Duplicate (outer_fold, inner_fold, ID) in TASK10 inner-reference cache"
            )
        crossfit_keys.add(key)
        counts_by_outer[key[0]] += 1
        if key[0] not in expected_folds:
            raise ValueError(
                "TASK10 inner-reference cache contains an unknown outer fold"
            )
        if record.get("query_target_in_reference_inputs") is not False:
            raise ValueError("TASK10 inner-reference cache reports query target access")
        if record.get("smoothing_strength") != REFERENCE_SMOOTHING:
            raise ValueError("TASK10 inner-reference cache smoothing changed")
    if set(counts_by_outer) != expected_folds or sum(counts_by_outer.values()) != 16288:
        raise ValueError(
            "TASK10 inner-reference cache does not cover exactly five outer-fit pools"
        )
    outer_by_id = _reference_rows_by_id(outer, label="outer query")
    validation_by_id = _reference_rows_by_id(validation, label="validation query")
    if any(int(record.get("outer_fold", -1)) not in expected_folds for record in outer):
        raise ValueError("TASK10 outer-query references contain an unknown fold")
    audits = contract.get("outer_and_inner_fold_audits", {})
    if audits.get("inner_reference_fold_count") != 25:
        raise ValueError("TASK10 reference contract no longer has 25 inner-fold audits")
    if len(audits.get("outer_folds", [])) != 5:
        raise ValueError("TASK10 reference contract no longer has five outer-fit pools")
    for fold_audit in audits.get("outer_folds", []):
        for item in fold_audit.get("inner_folds", []):
            if (
                item.get("cluster_overlap_count") != 0
                or item.get("listing_overlap_count") != 0
            ):
                raise ValueError("TASK10 recorded an inner cluster/listing overlap")
            helper_audit = item.get("helper_audit", {})
            if (
                helper_audit.get("query_cluster_overlap_before_transform") != 0
                or helper_audit.get("post_exclusion_cluster_overlap_count") != 0
                or helper_audit.get("post_exclusion_same_listing_overlap_count") != 0
            ):
                raise ValueError("TASK10 helper audit found inner reference leakage")
    return {
        "crossfit_cache_rows": len(crossfit),
        "crossfit_rows_by_outer_fold": dict(sorted(counts_by_outer.items())),
        "outer_query_rows": len(outer_by_id),
        "validation_query_rows": len(validation_by_id),
        "outer_folds": sorted(expected_folds),
        "inner_reference_fold_audits": audits.get("inner_reference_fold_count"),
        "cluster_listing_isolation_in_pinned_audits": True,
        "test_partition_loaded": False,
        "test_targets_used": False,
    }


def _reference_log(record: dict[str, Any], *, training: bool) -> float:
    adapted = _reference_adapter(record, training=training)
    return float(adapted["reference_log"])


def _reference_matrix(
    state: Any,
    rows: list[dict[str, Any]],
    reference_records: list[dict[str, Any]],
    *,
    training_features: bool,
    task14: Any,
    snapshot_features_v3: Any,
) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    if len(rows) != len(reference_records):
        raise ValueError("Reference plane and feature rows have different lengths")
    feature_rows = [dict(row) for row in rows]
    if not training_features:
        for row in feature_rows:
            row.pop("asking_price_vnd", None)
    matrix = state.matrix(
        rows if training_features else feature_rows, training_features=training_features
    )
    matrix = task14._replace_reference_columns(matrix, feature_rows, reference_records)
    numeric_fields, categorical_fields = snapshot_features_v3._feature_columns(
        F2_FEATURE_SET
    )
    numeric_index = {name: index for index, name in enumerate(numeric_fields)}
    categorical_index = {
        name: len(numeric_fields) + 1 + index
        for index, name in enumerate(categorical_fields)
    }
    if matrix.shape[0] != len(rows) or matrix.shape[1] != len(numeric_fields) + 1 + len(
        categorical_fields
    ):
        raise ValueError(
            "R1 raw F2 matrix shape changed from the pinned feature contract"
        )
    for index, reference in enumerate(reference_records):
        total = _require_finite_positive(
            reference.get("baseline_total_price_vnd"), "matrix reference total"
        )
        ppsqm = _require_finite_positive(
            reference.get("reference_ppsqm"), "matrix reference ppsqm"
        )
        support = int(reference.get("support_cluster_count") or 0)
        expected_log = _reference_log(reference, training=training_features)
        _close(
            matrix[index, numeric_index["reference_ppsqm_log"]],
            math.log(ppsqm),
            label="X.reference_ppsqm_log",
        )
        _close(
            matrix[index, numeric_index["reference_support_clusters_log1p"]],
            math.log1p(support),
            label="X.reference_support_clusters_log1p",
        )
        _close(
            matrix[index, numeric_index["area_times_reference_price_log"]],
            expected_log,
            label="X.area_times_reference_price_log",
            relative=0.0,
            absolute=1e-12,
        )
        if str(matrix[index, categorical_index["reference_fallback_level"]]) != str(
            reference.get("fallback_level")
        ):
            raise ValueError(
                "X.reference_fallback_level differs from the fit-scoped reference"
            )
        _close(
            total,
            float(rows[index]["area_m2"]) * ppsqm,
            label="area_m2*reference_ppsqm",
            relative=1e-12,
            absolute=1e-6,
        )
    if not np.isfinite(
        np.asarray(
            matrix[:, numeric_index["area_times_reference_price_log"]], dtype=float
        )
    ).all():
        raise ValueError("R1 reference-derived X column contains non-finite values")
    return matrix, {
        "matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "matrix_dtype": str(matrix.dtype),
        "raw_numeric_fields": numeric_fields,
        "raw_categorical_fields": categorical_fields,
        "raw_feature_count": len(numeric_fields) + len(categorical_fields),
        "reference_columns": list(REFERENCE_FIELDS),
        "reference_x_parity": True,
    }


def _full_train_reference_plane(
    train_rows: list[dict[str, Any]], task14: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_refs, audit = task14.inner_oof_reference_features(train_rows)
    raw_by_id = _reference_rows_by_id(raw_refs, label="new full-train inner OOF")
    rows_by_id = {str(row["observation_id"]): row for row in train_rows}
    if set(raw_by_id) != set(rows_by_id) or len(raw_refs) != EXPECTED_COUNTS["train"]:
        raise ValueError(
            "New full-train inner-OOF plane must cover all 4072 train IDs exactly once"
        )
    if (
        audit.get("query_targets_in_reference_inputs") is not False
        or audit.get("heldout_cluster_overlap_count") != 0
    ):
        raise ValueError("New full-train inner-OOF reference audit failed")
    for fold in audit.get("folds", []):
        if (
            fold.get("query_cluster_overlap_before_transform") != 0
            or fold.get("post_exclusion_cluster_overlap_count") != 0
            or fold.get("post_exclusion_same_listing_overlap_count") != 0
        ):
            raise ValueError(
                "New full-train inner-OOF reference has cluster/listing overlap"
            )
    records = []
    for observation_id in sorted(rows_by_id):
        row = rows_by_id[observation_id]
        ref = raw_by_id[observation_id]
        if str(ref.get("property_cluster_id")) != str(row.get("property_cluster_id")):
            raise ValueError("Full-train reference plane cluster label changed")
        if str(ref.get("source_listing_id")) != str(row.get("source_listing_id")):
            raise ValueError("Full-train reference plane listing label changed")
        total = _require_finite_positive(
            ref.get("baseline_total_price_vnd"), "full-train reference total"
        )
        ppsqm = _require_finite_positive(
            ref.get("reference_ppsqm"), "full-train reference ppsqm"
        )
        support = int(ref.get("support_cluster_count") or 0)
        if support < 0:
            raise ValueError("Full-train reference support must be non-negative")
        reference_log = math.log(total)
        _close(
            total,
            float(row["area_m2"]) * ppsqm,
            label="full-train area*reference",
            relative=1e-12,
            absolute=1e-6,
        )
        records.append(
            {
                "schema_version": "task11-full-train-crossfit-reference-v1",
                "population": "train_full_fit",
                "outer_fold": None,
                "inner_fold": int(ref["oof_fold"]),
                "observation_id": observation_id,
                "property_cluster_id": str(row["property_cluster_id"]),
                "source_listing_id": str(row["source_listing_id"]),
                "city": str(row.get("city") or "UNKNOWN"),
                "area_m2": float(row["area_m2"]),
                "reference_role": "training_crossfit",
                "reference_ppsqm": ppsqm,
                "reference_total_price_vnd": total,
                "reference_fallback_level": str(
                    ref.get("fallback_level") or "unavailable"
                ),
                "reference_support_clusters": support,
                "training_ref_log": reference_log,
                "query_ref_log": None,
                "smoothing_strength": REFERENCE_SMOOTHING,
                "query_target_in_reference_inputs": False,
            }
        )
    return records, audit


def _training_target(
    rows: list[dict[str, Any]], references: list[dict[str, Any]], *, training: bool
) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    if len(rows) != len(references):
        raise ValueError("Residual target rows and fit-reference rows differ in length")
    log_price = np.asarray(
        [
            math.log(
                _require_finite_positive(
                    row.get("asking_price_vnd"), "asking_price_vnd"
                )
            )
            for row in rows
        ],
        dtype=float,
    )
    ref_log = np.asarray(
        [_reference_log(item, training=training) for item in references], dtype=float
    )
    residual = log_price - ref_log
    if not np.isfinite(residual).all():
        raise ValueError("R1 residual target contains non-finite values")
    reconstructed = ref_log + residual
    if not np.allclose(reconstructed, log_price, rtol=0.0, atol=1e-12):
        raise ValueError("R1 target/reference decomposition identity failed before fit")
    return residual, {
        "rows": len(rows),
        "training_reference_role": all(
            item.get("reference_role") == "training_crossfit" for item in references
        ),
        "max_abs_log_identity_error": float(np.max(np.abs(reconstructed - log_price)))
        if len(rows)
        else 0.0,
        "target_decomposition_identity": True,
    }


def _fit_residual_pipeline(
    fit_rows: list[dict[str, Any]],
    fit_references: list[dict[str, Any]],
    *,
    task14: Any,
    snapshot_features_v3: Any,
    snapshot_protocol_v3: Any,
) -> tuple[Any, Any, dict[str, Any], Any]:
    from avm.modeling.snapshot_features_v3 import SnapshotFeatureStateV3

    state = SnapshotFeatureStateV3.fit(
        fit_rows,
        F2_FEATURE_SET,
        smoothing_strength=REFERENCE_SMOOTHING,
        seed=MODEL_SEED,
    )
    matrix, matrix_audit = _reference_matrix(
        state,
        fit_rows,
        fit_references,
        training_features=True,
        task14=task14,
        snapshot_features_v3=snapshot_features_v3,
    )
    residual_target, target_audit = _training_target(
        fit_rows, fit_references, training=True
    )
    pipeline = snapshot_protocol_v3._pipeline_v3(
        "lightgbm_log", MODEL_CONFIG, seed=MODEL_SEED, feature_set=F2_FEATURE_SET
    )
    pipeline.fit(matrix, residual_target)
    return (
        state,
        pipeline,
        {"matrix": matrix_audit, "target": target_audit},
        residual_target,
    )


def _predict_residual(
    state: Any,
    pipeline: Any,
    query_rows: list[dict[str, Any]],
    query_references: list[dict[str, Any]],
    *,
    task14: Any,
    snapshot_features_v3: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    import numpy as np

    feature_rows = [dict(row) for row in query_rows]
    for row in feature_rows:
        row.pop("asking_price_vnd", None)
    matrix, matrix_audit = _reference_matrix(
        state,
        query_rows,
        query_references,
        training_features=False,
        task14=task14,
        snapshot_features_v3=snapshot_features_v3,
    )
    residual_prediction = np.asarray(pipeline.predict(matrix), dtype=float)
    reference_logs = np.asarray(
        [_reference_log(item, training=False) for item in query_references], dtype=float
    )
    log_prediction = reference_logs + residual_prediction
    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.exp(log_prediction)
    if (
        len(predictions) != len(query_rows)
        or not np.isfinite(residual_prediction).all()
        or not np.isfinite(predictions).all()
        or (predictions <= 0).any()
    ):
        raise ValueError(
            "R1 predictions must be positive and finite; rows are not dropped or "
            "APE-capped"
        )
    return (
        predictions,
        residual_prediction,
        {
            "matrix": matrix_audit,
            "prediction_rows": len(query_rows),
            "all_predictions_positive_finite": True,
        },
    )


def _adapt_query_cache(
    records: list[dict[str, Any]], *, role: str
) -> list[dict[str, Any]]:
    output = []
    for record in records:
        adapted = _cache_to_record(record, training=False)
        adapted["reference_role"] = role
        adapted["query_ref_log"] = float(record["query_ref_log"])
        adapted["training_ref_log"] = None
        adapted["smoothing_strength"] = record["smoothing_strength"]
        adapted["query_target_in_reference_inputs"] = record[
            "query_target_in_reference_inputs"
        ]
        adapted["reference_fallback_level"] = record["reference_fallback_level"]
        adapted["reference_support_clusters"] = record["reference_support_clusters"]
        adapted["reference_total_price_vnd"] = record["reference_total_price_vnd"]
        adapted["area_m2"] = record["area_m2"]
        return_record = {
            "reference_ppsqm": adapted["reference_ppsqm"],
            "baseline_total_price_vnd": adapted["baseline_total_price_vnd"],
            "support_cluster_count": adapted["support_cluster_count"],
            "fallback_level": adapted["fallback_level"],
            "reference_log": adapted["reference_log"],
            "observation_id": adapted["observation_id"],
            "property_cluster_id": adapted["property_cluster_id"],
            "source_listing_id": adapted["source_listing_id"],
            "reference_role": role,
            "query_ref_log": adapted["query_ref_log"],
            "training_ref_log": None,
            "smoothing_strength": adapted["smoothing_strength"],
            "query_target_in_reference_inputs": False,
            "reference_fallback_level": adapted["reference_fallback_level"],
            "reference_support_clusters": adapted["reference_support_clusters"],
            "reference_total_price_vnd": adapted["reference_total_price_vnd"],
            "area_m2": adapted["area_m2"],
        }
        output.append(return_record)
    return output


def _adapt_training_cache(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for record in records:
        adapted = _cache_to_record(record, training=True)
        adapted.update(
            {
                "reference_role": "training_crossfit",
                "training_ref_log": float(record["training_ref_log"]),
                "query_ref_log": None,
                "smoothing_strength": record["smoothing_strength"],
                "query_target_in_reference_inputs": record[
                    "query_target_in_reference_inputs"
                ],
                "reference_fallback_level": record["reference_fallback_level"],
                "reference_support_clusters": record["reference_support_clusters"],
                "reference_total_price_vnd": record["reference_total_price_vnd"],
                "area_m2": record["area_m2"],
                "inner_fold": record["inner_fold"],
                "outer_fold": record["outer_fold"],
            }
        )
        output.append(adapted)
    return output


def _assert_reference_audit(audit: dict[str, Any], *, label: str) -> None:
    if audit.get("query_targets_in_reference_inputs") is not False:
        raise ValueError(f"{label} reference audit includes query targets")
    for key in (
        "query_cluster_overlap_before_transform",
        "post_exclusion_cluster_overlap_count",
        "post_exclusion_same_listing_overlap_count",
    ):
        if audit.get(key) != 0:
            raise ValueError(
                f"{label} reference isolation failed: {key}={audit.get(key)!r}"
            )


def _fresh_query_refs(
    fit_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    task14: Any,
    *,
    label: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    references, audit = task14.safe_reference_features(fit_rows, query_rows)
    _assert_reference_audit(audit, label=label)
    by_id = _reference_rows_by_id(references, label=label)
    if set(by_id) != {str(row["observation_id"]) for row in query_rows}:
        raise ValueError(f"{label} references do not cover exactly the query IDs")
    return by_id, audit


def _crossfit_by_outer(
    records: list[dict[str, Any]],
) -> dict[int, dict[str, dict[str, Any]]]:
    output: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        fold = int(record["outer_fold"])
        observation_id = str(record["observation_id"])
        if observation_id in output[fold]:
            raise ValueError("Duplicate TASK10 outer-fold/observation inner reference")
        output[fold][observation_id] = record
    return dict(output)


def _make_full_train_output_refs(
    train_rows: list[dict[str, Any]],
    plane: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = _reference_rows_by_id(plane, label="full-train plane")
    output = []
    for row in train_rows:
        record = by_id[str(row["observation_id"])]
        output.append(
            {
                "reference_ppsqm": record["reference_ppsqm"],
                "baseline_total_price_vnd": record["reference_total_price_vnd"],
                "support_cluster_count": record["reference_support_clusters"],
                "fallback_level": record["reference_fallback_level"],
                "reference_log": record["training_ref_log"],
                "reference_role": record["reference_role"],
                "training_ref_log": record["training_ref_log"],
                "query_ref_log": None,
                "smoothing_strength": record["smoothing_strength"],
                "query_target_in_reference_inputs": record[
                    "query_target_in_reference_inputs"
                ],
                "reference_fallback_level": record["reference_fallback_level"],
                "reference_support_clusters": record["reference_support_clusters"],
                "reference_total_price_vnd": record["reference_total_price_vnd"],
                "area_m2": record["area_m2"],
                "inner_fold": record["inner_fold"],
                "observation_id": record["observation_id"],
                "property_cluster_id": record["property_cluster_id"],
                "source_listing_id": record["source_listing_id"],
            }
        )
    return output


def _prepare_task10_reference_caches(
    artifacts: dict[str, Path],
    rows_by_id: dict[str, dict[str, Any]],
    fold_manifest: dict[str, Any],
    task14: Any,
) -> tuple[
    dict[int, dict[str, dict[str, Any]]],
    dict[int, dict[str, dict[str, Any]]],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    contract = _read_json(artifacts["fold_reference_contract"])
    crossfit_payload = _read_json(artifacts["cross_fitted_training_reference_features"])
    outer_payload = _read_json(artifacts["outer_query_reference_features"])
    validation_payload = _read_json(artifacts["validation_query_reference_features"])
    contract_audit = _validate_task10_reference_contract(
        contract, crossfit_payload, outer_payload, validation_payload, fold_manifest
    )
    crossfit_by_fold = _crossfit_by_outer(crossfit_payload["records"])
    outer_by_fold: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in outer_payload["records"]:
        fold = int(record["outer_fold"])
        observation_id = str(record["observation_id"])
        if observation_id in outer_by_fold[fold]:
            raise ValueError("Duplicate TASK10 outer-query reference key")
        outer_by_fold[fold][observation_id] = record
    validation_by_id = _reference_rows_by_id(
        validation_payload["records"], label="TASK10 validation query"
    )
    cache_parity: dict[str, Any] = {"outer_folds": [], "validation": None}
    for fold in fold_manifest["folds"]:
        fold_id = int(fold["fold"])
        fit_rows = [rows_by_id[str(item)] for item in fold["fit_ids"]]
        query_rows = [rows_by_id[str(item)] for item in fold["oof_ids"]]
        cached_train = crossfit_by_fold.get(fold_id, {})
        if set(cached_train) != {str(row["observation_id"]) for row in fit_rows}:
            raise ValueError(
                "TASK10 inner reference IDs do not equal outer-fit IDs for fold "
                f"{fold_id}"
            )
        fresh_train, fresh_train_audit = task14.inner_oof_reference_features(fit_rows)
        _assert_reference_audit(
            {
                "query_targets_in_reference_inputs": fresh_train_audit.get(
                    "query_targets_in_reference_inputs"
                ),
                "query_cluster_overlap_before_transform": max(
                    (
                        int(item.get("query_cluster_overlap_before_transform", 0))
                        for item in fresh_train_audit.get("folds", [])
                    ),
                    default=0,
                ),
                "post_exclusion_cluster_overlap_count": sum(
                    int(item.get("post_exclusion_cluster_overlap_count", 0))
                    for item in fresh_train_audit.get("folds", [])
                ),
                "post_exclusion_same_listing_overlap_count": sum(
                    int(item.get("post_exclusion_same_listing_overlap_count", 0))
                    for item in fresh_train_audit.get("folds", [])
                ),
            },
            label=f"TASK10 cache parity fold {fold_id} recompute",
        )
        fresh_train_by_id = _reference_rows_by_id(
            fresh_train, label=f"TASK10 inner recompute fold {fold_id}"
        )
        for row in fit_rows:
            observation_id = str(row["observation_id"])
            cache_record = cached_train[observation_id]
            _assert_cache_matches_fresh(
                cache_record,
                fresh_train_by_id[observation_id],
                row,
                training=True,
                expected_outer_fold=fold_id,
            )
        cached_outer = outer_by_fold.get(fold_id, {})
        if set(cached_outer) != {str(row["observation_id"]) for row in query_rows}:
            raise ValueError(
                f"TASK10 outer-query reference IDs differ in fold {fold_id}"
            )
        fresh_outer, outer_audit = _fresh_query_refs(
            fit_rows,
            query_rows,
            task14,
            label=f"TASK10 outer-query recompute fold {fold_id}",
        )
        for row in query_rows:
            observation_id = str(row["observation_id"])
            _assert_cache_matches_fresh(
                cached_outer[observation_id],
                fresh_outer[observation_id],
                row,
                training=False,
                expected_outer_fold=fold_id,
            )
        cache_parity["outer_folds"].append(
            {
                "outer_fold": fold_id,
                "fit_rows": len(fit_rows),
                "query_rows": len(query_rows),
                "inner_reference_cache_rows": len(cached_train),
                "fresh_inner_reference_isolation": fresh_train_audit,
                "fresh_outer_query_isolation": outer_audit,
                "engine_and_reference_matrix_fields_match": True,
            }
        )
    # The validation reference cache is anchored to the complete original train pool.
    train_ids = {
        str(item) for fold in fold_manifest["folds"] for item in fold["oof_ids"]
    }
    train_rows = [rows_by_id[item] for item in sorted(train_ids)]
    validation_rows = [rows_by_id[item] for item in sorted(validation_by_id)]
    fresh_validation, validation_audit = _fresh_query_refs(
        train_rows, validation_rows, task14, label="TASK10 validation-query recompute"
    )
    for row in validation_rows:
        observation_id = str(row["observation_id"])
        _assert_cache_matches_fresh(
            validation_by_id[observation_id],
            fresh_validation[observation_id],
            row,
            training=False,
            expected_outer_fold=None,
        )
    cache_parity["validation"] = {
        "fit_rows": len(train_rows),
        "query_rows": len(validation_rows),
        "fresh_validation_query_isolation": validation_audit,
        "engine_and_reference_matrix_fields_match": True,
    }
    return (
        crossfit_by_fold,
        outer_by_fold,
        validation_by_id,
        {
            "task10_reference_contract_audit": contract_audit,
            "task10_reference_contract_sha256": contract["contract_sha256"],
            "cache_parity": cache_parity,
            "validation_reference_fit_scope": "original train4072 only",
        },
    )


def _train_oof_predictions(
    *,
    rows_by_id: dict[str, dict[str, Any]],
    base_oof: dict[str, dict[str, Any]],
    fold_manifest: dict[str, Any],
    crossfit_by_fold: dict[int, dict[str, dict[str, Any]]],
    outer_by_fold: dict[int, dict[str, dict[str, Any]]],
    task10: Any,
    task14: Any,
    snapshot_features_v3: Any,
    snapshot_protocol_v3: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    import numpy as np

    residual_by_id: dict[str, float] = {}
    r1_by_id: dict[str, float] = {}
    seen_project_by_id: dict[str, bool] = {}
    fit_target_records = []
    audits = []
    for fold in fold_manifest["folds"]:
        fold_id = int(fold["fold"])
        fit_rows = [rows_by_id[str(item)] for item in fold["fit_ids"]]
        query_rows = [rows_by_id[str(item)] for item in fold["oof_ids"]]
        fit_clusters = {str(row["property_cluster_id"]) for row in fit_rows}
        query_clusters = {str(row["property_cluster_id"]) for row in query_rows}
        fit_listings = {str(row["source_listing_id"]) for row in fit_rows}
        query_listings = {str(row["source_listing_id"]) for row in query_rows}
        if fit_clusters & query_clusters or fit_listings & query_listings:
            raise ValueError(f"Outer fold {fold_id} violates cluster/listing isolation")
        fit_projects = {
            str(row.get("project_id") or "")
            for row in fit_rows
            if str(row.get("project_id") or "")
        }
        for query_row in query_rows:
            project_id = str(query_row.get("project_id") or "")
            seen_project_by_id[str(query_row["observation_id"])] = bool(
                project_id and project_id in fit_projects
            )
        cached_training = crossfit_by_fold[fold_id]
        training_refs = [
            _adapt_training_cache([cached_training[str(row["observation_id"])]])[0]
            for row in fit_rows
        ]
        state, pipeline, fit_audit, train_residual = _fit_residual_pipeline(
            fit_rows,
            training_refs,
            task14=task14,
            snapshot_features_v3=snapshot_features_v3,
            snapshot_protocol_v3=snapshot_protocol_v3,
        )
        cached_query = outer_by_fold[fold_id]
        query_refs = [
            _adapt_query_cache(
                [cached_query[str(row["observation_id"])]], role="outer_query"
            )[0]
            for row in query_rows
        ]
        predictions, residual_predictions, predict_audit = _predict_residual(
            state,
            pipeline,
            query_rows,
            query_refs,
            task14=task14,
            snapshot_features_v3=snapshot_features_v3,
        )
        for row, residual, prediction in zip(
            query_rows, residual_predictions, predictions, strict=True
        ):
            observation_id = str(row["observation_id"])
            if observation_id in r1_by_id:
                raise ValueError("R1 outer OOF predicted an ID more than once")
            r1_by_id[observation_id] = float(prediction)
            residual_by_id[observation_id] = float(residual)
        fit_target_records.append(
            {
                "outer_fold": fold_id,
                "fit_rows": len(fit_rows),
                "fit_clusters": len(
                    {str(row["property_cluster_id"]) for row in fit_rows}
                ),
                "residual_target_n": len(train_residual),
                "residual_target_mean": float(np.mean(train_residual)),
                "residual_target_std": float(np.std(train_residual)),
                "training_reference_scope": (
                    "TASK10 inner OOF keyed by (outer_fold, inner_fold, "
                    "observation_id); outer-fit only"
                ),
            }
        )
        audits.append(
            {
                "outer_fold": fold_id,
                "fit_rows": len(fit_rows),
                "query_rows": len(query_rows),
                "fit_pool_cluster_overlap": 0,
                "fit_pool_listing_overlap": 0,
                "fit": fit_audit,
                "query": predict_audit,
            }
        )
    train_ids = set(base_oof)
    if set(r1_by_id) != train_ids or len(r1_by_id) != EXPECTED_COUNTS["train"]:
        raise ValueError("R1 OOF predictions do not match the exact pinned 4072 U0 IDs")
    records = []
    for observation_id in sorted(train_ids):
        row = rows_by_id[observation_id]
        anchor = base_oof[observation_id]
        if float(row["asking_price_vnd"]) != float(anchor["asking_price_vnd"]):
            raise ValueError("U0 OOF target differs from the loaded source target")
        fold_id = int(anchor["fold"])
        ref_cache = outer_by_fold[fold_id][observation_id]
        records.extend(
            [
                {
                    "variant": "U0",
                    "population": "train_oof",
                    "partition": "train",
                    "observation_id": observation_id,
                    "property_cluster_id": str(row["property_cluster_id"]),
                    "source_listing_id": str(row["source_listing_id"]),
                    "outer_fold": fold_id,
                    "city": str(row.get("city") or "UNKNOWN"),
                    "asking_price_vnd": float(row["asking_price_vnd"]),
                    "prediction_vnd": float(anchor["prediction_vnd"]),
                    "prediction_source": "pinned_06c_U0_reused",
                    "original_u0_reference_level": str(
                        anchor.get("reference_fallback_level") or "unavailable"
                    ),
                    "original_u0_reference_support_clusters": int(
                        anchor.get("reference_support_clusters") or 0
                    ),
                    "original_u0_geo_scope": str(anchor.get("geo_scope") or "unknown"),
                    "project_id_seen_in_fit_pool": seen_project_by_id[observation_id],
                    "area_m2": float(row["area_m2"]),
                },
                {
                    "variant": "R1_FIXED_U0",
                    "population": "train_oof",
                    "partition": "train",
                    "observation_id": observation_id,
                    "property_cluster_id": str(row["property_cluster_id"]),
                    "source_listing_id": str(row["source_listing_id"]),
                    "outer_fold": fold_id,
                    "city": str(row.get("city") or "UNKNOWN"),
                    "asking_price_vnd": float(row["asking_price_vnd"]),
                    "prediction_vnd": float(r1_by_id[observation_id]),
                    "predicted_log_residual": residual_by_id[observation_id],
                    "prediction_source": "TASK11_residual_fit",
                    "reference_fallback_level": str(
                        ref_cache.get("reference_fallback_level") or "unavailable"
                    ),
                    "reference_support_clusters": int(
                        ref_cache.get("reference_support_clusters") or 0
                    ),
                    "reference_price_vnd": float(
                        ref_cache["reference_total_price_vnd"]
                    ),
                    "reference_log_price": float(ref_cache["query_ref_log"]),
                    "original_u0_reference_level": str(
                        anchor.get("reference_fallback_level") or "unavailable"
                    ),
                    "original_u0_reference_support_clusters": int(
                        anchor.get("reference_support_clusters") or 0
                    ),
                    "original_u0_geo_scope": str(anchor.get("geo_scope") or "unknown"),
                    "project_id_seen_in_fit_pool": seen_project_by_id[observation_id],
                    "area_m2": float(row["area_m2"]),
                },
            ]
        )
    return (
        records,
        {"outer_folds": audits, "oof_prediction_rows": len(r1_by_id)},
        fit_target_records,
    )


def _validation_predictions(
    *,
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    full_train_references: list[dict[str, Any]],
    validation_cache: dict[str, dict[str, Any]],
    base_validation: dict[str, dict[str, Any]],
    task14: Any,
    snapshot_features_v3: Any,
    snapshot_protocol_v3: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any], Any]:
    import numpy as np

    training_refs = _make_full_train_output_refs(train_rows, full_train_references)
    state, pipeline, fit_audit, train_residual = _fit_residual_pipeline(
        train_rows,
        training_refs,
        task14=task14,
        snapshot_features_v3=snapshot_features_v3,
        snapshot_protocol_v3=snapshot_protocol_v3,
    )
    query_refs = [
        _adapt_query_cache(
            [validation_cache[str(row["observation_id"])]], role="validation_query"
        )[0]
        for row in validation_rows
    ]
    predictions, residual_predictions, predict_audit = _predict_residual(
        state,
        pipeline,
        validation_rows,
        query_refs,
        task14=task14,
        snapshot_features_v3=snapshot_features_v3,
    )
    records = []
    train_projects = {
        str(row.get("project_id") or "")
        for row in train_rows
        if str(row.get("project_id") or "")
    }
    for row, reference, residual_prediction, prediction in zip(
        validation_rows, query_refs, residual_predictions, predictions, strict=True
    ):
        observation_id = str(row["observation_id"])
        anchor = base_validation[observation_id]
        if float(row["asking_price_vnd"]) != float(anchor["asking_price_vnd"]):
            raise ValueError(
                "U0 validation target differs from the loaded source target"
            )
        records.extend(
            [
                {
                    "variant": "U0",
                    "population": "validation",
                    "partition": "validation",
                    "observation_id": observation_id,
                    "property_cluster_id": str(row["property_cluster_id"]),
                    "source_listing_id": str(row["source_listing_id"]),
                    "outer_fold": None,
                    "city": str(row.get("city") or "UNKNOWN"),
                    "asking_price_vnd": float(row["asking_price_vnd"]),
                    "prediction_vnd": float(anchor["prediction_vnd"]),
                    "prediction_source": "pinned_06c_U0_reused",
                    "original_u0_reference_level": str(
                        anchor.get("reference_fallback_level") or "unavailable"
                    ),
                    "original_u0_reference_support_clusters": int(
                        anchor.get("reference_support_clusters") or 0
                    ),
                    "original_u0_geo_scope": str(anchor.get("geo_scope") or "unknown"),
                    "project_id_seen_in_fit_pool": bool(
                        str(row.get("project_id") or "")
                        and str(row.get("project_id")) in train_projects
                    ),
                    "area_m2": float(row["area_m2"]),
                },
                {
                    "variant": "R1_FIXED_U0",
                    "population": "validation",
                    "partition": "validation",
                    "observation_id": observation_id,
                    "property_cluster_id": str(row["property_cluster_id"]),
                    "source_listing_id": str(row["source_listing_id"]),
                    "outer_fold": None,
                    "city": str(row.get("city") or "UNKNOWN"),
                    "asking_price_vnd": float(row["asking_price_vnd"]),
                    "prediction_vnd": float(prediction),
                    "predicted_log_residual": float(residual_prediction),
                    "prediction_source": "TASK11_residual_fit",
                    "reference_fallback_level": str(
                        reference.get("reference_fallback_level") or "unavailable"
                    ),
                    "reference_support_clusters": int(
                        reference.get("reference_support_clusters") or 0
                    ),
                    "reference_price_vnd": float(
                        reference["reference_total_price_vnd"]
                    ),
                    "reference_log_price": float(reference["query_ref_log"]),
                    "original_u0_reference_level": str(
                        anchor.get("reference_fallback_level") or "unavailable"
                    ),
                    "original_u0_reference_support_clusters": int(
                        anchor.get("reference_support_clusters") or 0
                    ),
                    "original_u0_geo_scope": str(anchor.get("geo_scope") or "unknown"),
                    "project_id_seen_in_fit_pool": bool(
                        str(row.get("project_id") or "")
                        and str(row.get("project_id")) in train_projects
                    ),
                    "area_m2": float(row["area_m2"]),
                },
            ]
        )
    return (
        records,
        {
            "fit_rows": len(train_rows),
            "fit_clusters": len(
                {str(row["property_cluster_id"]) for row in train_rows}
            ),
            "train_fit_audit": fit_audit,
            "validation_query_audit": predict_audit,
            "validation_rows": len(validation_rows),
            "training_residual_mean": float(np.mean(train_residual)),
            "training_residual_std": float(np.std(train_residual)),
            "validation_targets_used_for_fit_or_selection": False,
        },
        train_residual,
    )


def _variant_map(
    records: list[dict[str, Any]], variant: str
) -> dict[str, dict[str, Any]]:
    output = {}
    for record in records:
        if record.get("variant") != variant:
            continue
        observation_id = str(record.get("observation_id") or "")
        if not observation_id or observation_id in output:
            raise ValueError(f"Missing or duplicate output ID in {variant}")
        output[observation_id] = record
    return output


def _population_metrics(
    rows: list[dict[str, Any]],
    predictions: dict[str, Any],
    task10: Any,
) -> dict[str, Any]:
    actuals = [float(row["asking_price_vnd"]) for row in rows]
    clusters = [str(row["property_cluster_id"]) for row in rows]
    result = {}
    for variant, values in predictions.items():
        result[variant] = task10.metric_dict(
            actuals, list(map(float, values)), clusters
        )
    delta_metrics = (
        "MAPE_pct",
        "MdAPE_pct",
        "MAE_vnd",
        "MdAE_vnd",
        "R2",
        "p90_APE_pct",
        "p95_APE_pct",
        "p99_APE_pct",
        "max_APE_pct",
        "within_10_pct",
        "within_20_pct",
        "within_30_pct",
    )
    result["delta_R1_minus_U0"] = {
        weight: {
            metric: (
                float(
                    result["R1_FIXED_U0"][weight][metric] - result["U0"][weight][metric]
                )
                if result["R1_FIXED_U0"][weight][metric] is not None
                and result["U0"][weight][metric] is not None
                else None
            )
            for metric in delta_metrics
        }
        for weight in ("row_weighted", "equal_cluster_weighted")
    }
    result["paired_tail_error_delta"] = {
        weight: {
            metric: result["delta_R1_minus_U0"][weight][metric]
            for metric in ("p90_APE_pct", "p95_APE_pct", "p99_APE_pct", "max_APE_pct")
        }
        for weight in ("row_weighted", "equal_cluster_weighted")
    }
    result["delta_definition"] = "R1_FIXED_U0 minus U0; negative favors R1"
    return result


def _paired_cluster_bootstrap(
    rows: list[dict[str, Any]],
    pred_u0: Any,
    pred_r1: Any,
    task10: Any,
    *,
    population: str,
) -> dict[str, Any]:
    import numpy as np

    if len(rows) != len(pred_u0) or len(rows) != len(pred_r1):
        raise ValueError(
            "Paired bootstrap requires same-population aligned predictions"
        )
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["property_cluster_id"])].append(index)
    cluster_ids = sorted(groups)
    if not cluster_ids:
        raise ValueError("Paired cluster bootstrap requires at least one cluster")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    row_delta_mape = []
    row_delta_mae = []
    row_delta_p95 = []
    cluster_delta_mape = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_clusters = rng.choice(cluster_ids, size=len(cluster_ids), replace=True)
        indices = [
            index for cluster in sampled_clusters for index in groups[str(cluster)]
        ]
        sample_rows = [rows[index] for index in indices]
        u0 = np.asarray(pred_u0[indices], dtype=float)
        r1 = np.asarray(pred_r1[indices], dtype=float)
        metric_u0 = task10.metric_dict(
            [float(row["asking_price_vnd"]) for row in sample_rows],
            u0.tolist(),
            [str(row["property_cluster_id"]) for row in sample_rows],
        )["row_weighted"]
        metric_r1 = task10.metric_dict(
            [float(row["asking_price_vnd"]) for row in sample_rows],
            r1.tolist(),
            [str(row["property_cluster_id"]) for row in sample_rows],
        )["row_weighted"]
        row_delta_mape.append(metric_r1["MAPE_pct"] - metric_u0["MAPE_pct"])
        row_delta_mae.append(metric_r1["MAE_vnd"] - metric_u0["MAE_vnd"])
        row_delta_p95.append(metric_r1["p95_APE_pct"] - metric_u0["p95_APE_pct"])
        cluster_weights = [
            1.0 / len(groups[str(cluster)])
            for cluster in sampled_clusters
            for _ in groups[str(cluster)]
        ]
        # The same cluster resamples are used.  Normalize each repeated sampled
        # cluster occurrence to equal weight before aggregating the delta.
        weight_total = float(sum(cluster_weights))
        if weight_total <= 0:
            raise ValueError("Invalid equal-cluster bootstrap weights")
        from avm.modeling.luna_14_market_scope import (
            metric_dict as _metric_with_weights,
        )

        weighted_u0 = _metric_with_weights(
            sample_rows, u0, weights=np.asarray(cluster_weights)
        )["MAPE_pct"]
        weighted_r1 = _metric_with_weights(
            sample_rows, r1, weights=np.asarray(cluster_weights)
        )["MAPE_pct"]
        cluster_delta_mape.append(weighted_r1 - weighted_u0)
    point_u0 = task10.metric_dict(
        [float(row["asking_price_vnd"]) for row in rows],
        np.asarray(pred_u0, dtype=float).tolist(),
        [str(row["property_cluster_id"]) for row in rows],
    )
    point_r1 = task10.metric_dict(
        [float(row["asking_price_vnd"]) for row in rows],
        np.asarray(pred_r1, dtype=float).tolist(),
        [str(row["property_cluster_id"]) for row in rows],
    )

    def bounds(values: list[float]) -> list[float]:
        return [
            float(item)
            for item in np.percentile(np.asarray(values, dtype=float), [2.5, 97.5])
        ]

    row_ci = bounds(row_delta_mape)
    cluster_ci = bounds(cluster_delta_mape)
    status = (
        "contains_zero_inconclusive" if row_ci[0] <= 0 <= row_ci[1] else "excludes_zero"
    )
    return {
        "population": population,
        "N": len(rows),
        "clusters": len(cluster_ids),
        "n_bootstrap": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "resampling_unit": (
            "property_cluster; paired U0 and R1 rows within each sampled cluster"
        ),
        "delta_definition": "R1_FIXED_U0 minus U0; negative favors R1",
        "row_weighted": {
            "observed_delta_MAPE_pct": point_r1["row_weighted"]["MAPE_pct"]
            - point_u0["row_weighted"]["MAPE_pct"],
            "observed_delta_MAE_vnd": point_r1["row_weighted"]["MAE_vnd"]
            - point_u0["row_weighted"]["MAE_vnd"],
            "observed_delta_p95_APE_pct": point_r1["row_weighted"]["p95_APE_pct"]
            - point_u0["row_weighted"]["p95_APE_pct"],
            "ci95_delta_MAPE_pct": row_ci,
            "ci95_delta_MAE_vnd": bounds(row_delta_mae),
            "ci95_delta_p95_APE_pct": bounds(row_delta_p95),
            "ci_status": status,
        },
        "equal_cluster_weighted": {
            "observed_delta_MAPE_pct": point_r1["equal_cluster_weighted"]["MAPE_pct"]
            - point_u0["equal_cluster_weighted"]["MAPE_pct"],
            "ci95_delta_MAPE_pct": cluster_ci,
            "ci_status": "contains_zero_inconclusive"
            if cluster_ci[0] <= 0 <= cluster_ci[1]
            else "excludes_zero",
        },
    }


def _support_bin(value: Any) -> str:
    try:
        support = int(value)
    except (TypeError, ValueError):
        return "unknown"
    if support <= 0:
        return "0"
    if support < 5:
        return "1-4"
    if support < 20:
        return "5-19"
    return "20+"


def _row_ape(row: dict[str, Any]) -> float:
    truth = _require_finite_positive(row.get("asking_price_vnd"), "slice target")
    prediction = _require_finite_positive(row.get("prediction_vnd"), "slice prediction")
    return abs(prediction - truth) / truth * 100.0


def _build_slices(
    populations: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    train_rows: list[dict[str, Any]],
    task10: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import numpy as np

    train_areas = np.asarray(
        [
            _require_finite_positive(row.get("area_m2"), "train area_m2")
            for row in train_rows
        ],
        dtype=float,
    )
    area_tail_threshold = float(np.quantile(train_areas, 0.90))
    output = []
    reference_quality = []
    dimensions = (
        "city",
        "original_u0_project_or_fallback",
        "original_u0_reference_level",
        "original_u0_support_bin",
        "original_u0_geo_missing",
        "area_tail_q90_train",
        "project_seen_in_fit_pool",
    )
    for population, (rows, records) in populations.items():
        by_variant = {
            variant: _variant_map(records, variant) for variant in ("U0", "R1_FIXED_U0")
        }
        ids = set(by_variant["U0"])
        if ids != set(by_variant["R1_FIXED_U0"]) or ids != {
            str(row["observation_id"]) for row in rows
        }:
            raise ValueError(
                f"{population} slices require exact same IDs for U0 and R1"
            )
        project_seen_by_id: dict[str, bool] = {}
        if population == "train_oof":
            for record in records:
                if record.get("variant") != "R1_FIXED_U0":
                    continue
                project_seen_by_id[str(record["observation_id"])] = bool(
                    record.get("project_id_seen_in_fit_pool")
                )
        else:
            all_projects = {str(row.get("project_id") or "") for row in train_rows}
            project_seen_by_id = {
                str(row["observation_id"]): bool(
                    str(row.get("project_id") or "")
                    and str(row.get("project_id")) in all_projects
                )
                for row in rows
            }
        values_by_dimension: dict[str, dict[str, list[dict[str, Any]]]] = {
            dimension: defaultdict(list) for dimension in dimensions
        }
        for row in rows:
            observation_id = str(row["observation_id"])
            u0 = by_variant["U0"][observation_id]
            r1 = by_variant["R1_FIXED_U0"][observation_id]
            original_level = str(u0.get("original_u0_reference_level") or "unavailable")
            support = int(u0.get("original_u0_reference_support_clusters") or 0)
            geo_scope = str(u0.get("original_u0_geo_scope") or "unknown")
            project_id = str(row.get("project_id") or "")
            seen_project = (
                "missing_project"
                if not project_id
                else (
                    "seen"
                    if project_seen_by_id.get(observation_id, False)
                    else "unseen"
                )
            )
            categories = {
                "city": str(row.get("city") or "UNKNOWN"),
                "original_u0_project_or_fallback": "project"
                if original_level == "project"
                else "fallback",
                "original_u0_reference_level": original_level,
                "original_u0_support_bin": _support_bin(support),
                "original_u0_geo_missing": "missing"
                if geo_scope not in {"listing_valid", "valid"}
                else "present",
                "area_tail_q90_train": "tail_ge_q90"
                if float(row.get("area_m2") or 0) >= area_tail_threshold
                else "below_q90",
                "project_seen_in_fit_pool": seen_project,
            }
            for dimension, category in categories.items():
                values_by_dimension[dimension][category].append(
                    {"row": row, "u0": u0, "r1": r1}
                )
            for variant, prediction in (("U0", u0), ("R1_FIXED_U0", r1)):
                if variant == "U0":
                    fallback = str(
                        prediction.get("original_u0_reference_level") or "unavailable"
                    )
                    support_value = prediction.get(
                        "original_u0_reference_support_clusters"
                    )
                else:
                    fallback = str(
                        prediction.get("reference_fallback_level") or "unavailable"
                    )
                    support_value = prediction.get("reference_support_clusters")
                support_bin = _support_bin(support_value)
                reference_quality.append(
                    {
                        "population": population,
                        "variant": variant,
                        "city": str(row.get("city") or "UNKNOWN"),
                        "reference_fallback_level": fallback,
                        "reference_support_bin": support_bin,
                        "observation_id": observation_id,
                        "property_cluster_id": str(row["property_cluster_id"]),
                        "asking_price_vnd": float(row["asking_price_vnd"]),
                        "prediction_vnd": float(prediction["prediction_vnd"]),
                        "ape_pct": _row_ape(prediction),
                    }
                )
        for dimension, grouped in values_by_dimension.items():
            for category, items in sorted(grouped.items()):
                rows_slice = [item["row"] for item in items]
                ids_slice = [str(item["row"]["observation_id"]) for item in items]
                predictions_by_variant = {
                    "U0": [
                        float(by_variant["U0"][item]["prediction_vnd"])
                        for item in ids_slice
                    ],
                    "R1_FIXED_U0": [
                        float(by_variant["R1_FIXED_U0"][item]["prediction_vnd"])
                        for item in ids_slice
                    ],
                }
                output.append(
                    {
                        "population": population,
                        "dimension": dimension,
                        "slice": category,
                        "N": len(items),
                        "clusters": len(
                            {str(item["property_cluster_id"]) for item in rows_slice}
                        ),
                        "small_n_caveat": len(items) < 30,
                        "metrics": _population_metrics(
                            rows_slice, predictions_by_variant, task10
                        ),
                    }
                )
    return {
        "schema_version": "task11-slices-v1",
        "area_tail_threshold_m2_q90_train": area_tail_threshold,
        "original_u0_slices_are_held_fixed": True,
        "dimensions": list(dimensions),
        "reference_quality_interpretation": (
            "Descriptive fit-scoped reference level/support associations; support "
            "counts alone are not verified reliability."
        ),
        "original_u0_slices": output,
    }, reference_quality


def _reference_quality_delta(
    full_train_plane: list[dict[str, Any]],
    train_residual: Any,
    reference_quality: list[dict[str, Any]],
) -> dict[str, Any]:
    import numpy as np

    plane_by_id = _reference_rows_by_id(
        full_train_plane, label="quality full-train plane"
    )
    ordered_ids = sorted(plane_by_id)
    residual_by_id = {
        observation_id: float(value)
        for observation_id, value in zip(ordered_ids, train_residual, strict=True)
    }
    train_quality: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for record in full_train_plane:
        row_id = str(record["observation_id"])
        train_quality[
            (
                str(record["city"]),
                str(record["reference_fallback_level"]),
                _support_bin(record["reference_support_clusters"]),
            )
        ].append(row_id)
    train_quality_rows = []
    for (city, level, support_bin), ids in sorted(train_quality.items()):
        residuals = np.asarray([residual_by_id[item] for item in ids], dtype=float)
        train_quality_rows.append(
            {
                "fit_scope": "full_train_inner_oof_4072",
                "city": city,
                "reference_fallback_level": level,
                "reference_support_bin": support_bin,
                "N": len(ids),
                "clusters": len(
                    {str(plane_by_id[item]["property_cluster_id"]) for item in ids}
                ),
                "residual_log_mean": float(np.mean(residuals)),
                "residual_log_median": float(np.median(residuals)),
                "residual_log_std": float(np.std(residuals)),
            }
        )
    query_groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    for item in reference_quality:
        key = (
            item["population"],
            item["variant"],
            item["city"],
            item["reference_fallback_level"],
            item["reference_support_bin"],
        )
        query_groups[key].append(item)
    query_rows = []
    for (population, variant, city, level, support_bin), items in sorted(
        query_groups.items()
    ):
        ape = np.asarray([item["ape_pct"] for item in items], dtype=float)
        query_rows.append(
            {
                "fit_scope": "outer_fit_pool_for_oof_query"
                if population == "train_oof"
                else "full_train_for_validation_query",
                "population": population,
                "variant": variant,
                "city": city,
                "reference_fallback_level": level,
                "reference_support_bin": support_bin,
                "N": len(items),
                "clusters": len({str(item["property_cluster_id"]) for item in items}),
                "MAPE_pct": float(np.mean(ape)),
                "p95_APE_pct": float(np.quantile(ape, 0.95)),
                "small_n_caveat": len(items) < 30,
            }
        )
    return {
        "schema_version": "task11-reference-pool-delta-v1",
        "scope_rule": (
            "R1 OOF queries use outer-fit-only references; validation queries use "
            "the original 4072 train rows; training residuals use their own inner "
            "OOF pool."
        ),
        "train_reference_quality_by_fit_scoped_level_support": train_quality_rows,
        "query_error_by_reference_level_support": query_rows,
        "support_reliability_caveat": (
            "Support is the unique-cluster count at the selected hierarchy level "
            "and is not, by itself, verified reliability."
        ),
        "dispersion_reliability_audit": "Reserved for a comparable-v2 experiment.",
    }


def _train_residual_distribution(
    full_train_plane: list[dict[str, Any]],
    train_residual: Any,
    outer_fit_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    import numpy as np

    values = np.asarray(train_residual, dtype=float)
    return {
        "schema_version": "task11-train-residual-distribution-v1",
        "full_train_scope": (
            "4072 training rows with a separately generated full-train inner-OOF "
            "reference plane"
        ),
        "N": len(values),
        "mean_log_residual": float(np.mean(values)),
        "std_log_residual": float(np.std(values)),
        "median_log_residual": float(np.median(values)),
        "p10_log_residual": float(np.quantile(values, 0.10)),
        "p90_log_residual": float(np.quantile(values, 0.90)),
        "query_validation_residuals_reported": False,
        "outer_fit_pool_residual_summaries": outer_fit_summaries,
        "full_train_reference_rows": len(full_train_plane),
    }


def _leaderboard_csv(path: Path, metrics: dict[str, Any]) -> None:
    fields = [
        "population",
        "variant",
        "weighting",
        "N",
        "clusters",
        "MAPE_pct",
        "MdAPE_pct",
        "MAE_vnd",
        "MdAE_vnd",
        "R2",
        "p90_APE_pct",
        "p95_APE_pct",
        "p99_APE_pct",
        "max_APE_pct",
        "within_10_pct",
        "within_20_pct",
        "within_30_pct",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for population, variants in metrics.items():
            if not isinstance(variants, dict):
                continue
            for variant in ("U0", "R1_FIXED_U0"):
                detail = variants[variant]
                for weighting in ("row_weighted", "equal_cluster_weighted"):
                    writer.writerow(
                        {
                            "population": population,
                            "variant": variant,
                            "weighting": weighting,
                            "N": detail["N"],
                            "clusters": detail["clusters"],
                            **detail[weighting],
                        }
                    )


def _city_metrics_csv(
    path: Path,
    populations: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    task10: Any,
) -> None:
    fields = [
        "population",
        "city",
        "variant",
        "N",
        "clusters",
        "MAPE_pct",
        "MAE_vnd",
        "p95_APE_pct",
        "small_n_caveat",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for population, (rows, records) in populations.items():
            by_variant = {
                variant: _variant_map(records, variant)
                for variant in ("U0", "R1_FIXED_U0")
            }
            for city in sorted({str(row.get("city") or "UNKNOWN") for row in rows}):
                city_rows = [
                    row for row in rows if str(row.get("city") or "UNKNOWN") == city
                ]
                ids = [str(row["observation_id"]) for row in city_rows]
                for variant in ("U0", "R1_FIXED_U0"):
                    preds = [
                        float(by_variant[variant][item]["prediction_vnd"])
                        for item in ids
                    ]
                    metric = task10.metric_dict(
                        [float(row["asking_price_vnd"]) for row in city_rows],
                        preds,
                        [str(row["property_cluster_id"]) for row in city_rows],
                    )["row_weighted"]
                    writer.writerow(
                        {
                            "population": population,
                            "city": city,
                            "variant": variant,
                            "N": len(city_rows),
                            "clusters": len(
                                {str(row["property_cluster_id"]) for row in city_rows}
                            ),
                            "MAPE_pct": metric["MAPE_pct"],
                            "MAE_vnd": metric["MAE_vnd"],
                            "p95_APE_pct": metric["p95_APE_pct"],
                            "small_n_caveat": len(city_rows) < 30,
                        }
                    )


def _research_gate(
    metrics: dict[str, Any], bootstrap: dict[str, Any], city_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    oof_delta = float(
        metrics["train_oof"]["delta_R1_minus_U0"]["row_weighted"]["MAPE_pct"]
    )
    oof_upper = float(bootstrap["train_oof"]["row_weighted"]["ci95_delta_MAPE_pct"][1])
    val_delta = float(
        metrics["validation"]["delta_R1_minus_U0"]["row_weighted"]["MAPE_pct"]
    )
    val_p95_delta = float(
        metrics["validation"]["delta_R1_minus_U0"]["row_weighted"]["p95_APE_pct"]
    )
    city_by_key = {(row["city"], row["variant"]): row for row in city_rows}
    city_failures = []
    city_deltas = []
    for city in sorted(
        {row["city"] for row in city_rows if row["population"] == "validation"}
    ):
        u0 = city_by_key.get((city, "U0"))
        r1 = city_by_key.get((city, "R1_FIXED_U0"))
        if u0 is None or r1 is None:
            continue
        delta = float(r1["MAPE_pct"] - u0["MAPE_pct"])
        city_deltas.append({"city": city, "N": int(u0["N"]), "delta_MAPE_pp": delta})
        if int(u0["N"]) >= 100 and delta > 1.0:
            city_failures.append(
                {"city": city, "N": int(u0["N"]), "delta_MAPE_pp": delta}
            )
    checks = {
        "oof_improvement_at_least_0_10_pp": oof_delta <= -0.10,
        "oof_ci95_upper_below_zero": oof_upper < 0.0,
        "validation_point_delta_nonpositive": val_delta <= 0.0,
        "validation_p95_increase_at_most_1_pp": val_p95_delta <= 1.0,
        "validation_city_n_ge_100_increase_at_most_1_pp": not city_failures,
    }
    return {
        "status": "RESEARCH_CANDIDATE_GATE_PASS" if all(checks.values()) else "HOLD",
        "checks": checks,
        "oof_delta_MAPE_pp_R1_minus_U0": oof_delta,
        "oof_ci95_upper_delta_MAPE_pp": oof_upper,
        "validation_delta_MAPE_pp_R1_minus_U0": val_delta,
        "validation_delta_p95_APE_pp_R1_minus_U0": val_p95_delta,
        "validation_city_deltas": city_deltas,
        "validation_city_gate_failures": city_failures,
        "gate_is_research_only": True,
        "official_adoption": False,
        "interpretation": (
            "Validation has been viewed in multiple rounds and is not independent "
            "confirmation. A pass does not adopt R1 as the official model."
        ),
    }


def _output_manifest_entry(path: Path) -> dict[str, Any]:
    return {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _check_output_json(path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        json.load(handle)


def _write_run_outputs(
    output_dir: Path,
    *,
    inputs: dict[str, Any],
    input_data: dict[str, Any],
    task10: Any,
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    base_oof: dict[str, dict[str, Any]],
    base_validation: dict[str, dict[str, Any]],
    train_records: list[dict[str, Any]],
    validation_records: list[dict[str, Any]],
    full_train_plane: list[dict[str, Any]],
    full_train_audit: dict[str, Any],
    oof_audit: dict[str, Any],
    validation_audit: dict[str, Any],
    outer_fit_residual_summaries: list[dict[str, Any]],
    validation_train_residual: Any,
    started: datetime,
    elapsed_seconds: float,
    run_id: str,
) -> Path:
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=False)
    train_oof_by_id = {str(row["observation_id"]): row for row in train_rows}
    validation_by_id = {str(row["observation_id"]): row for row in validation_rows}
    train_variant_maps = {
        variant: _variant_map(train_records, variant)
        for variant in ("U0", "R1_FIXED_U0")
    }
    validation_variant_maps = {
        variant: _variant_map(validation_records, variant)
        for variant in ("U0", "R1_FIXED_U0")
    }
    if set(train_variant_maps["U0"]) != set(train_oof_by_id) or set(
        train_variant_maps["R1_FIXED_U0"]
    ) != set(train_oof_by_id):
        raise ValueError("Train OOF output variant ID coverage is incomplete")
    if set(validation_variant_maps["U0"]) != set(validation_by_id) or set(
        validation_variant_maps["R1_FIXED_U0"]
    ) != set(validation_by_id):
        raise ValueError("Validation output variant ID coverage is incomplete")
    populations = {
        "train_oof": (train_rows, train_records),
        "validation": (validation_rows, validation_records),
    }
    metric_output: dict[str, Any] = {}
    bootstrap_output: dict[str, Any] = {}
    for population, population_rows, maps in (
        ("train_oof", train_rows, train_variant_maps),
        ("validation", validation_rows, validation_variant_maps),
    ):
        aligned_ids = sorted(maps["U0"])
        if set(aligned_ids) != set(maps["R1_FIXED_U0"]):
            raise ValueError(f"{population} U0/R1 row IDs are not paired")
        population_by_id = {str(row["observation_id"]): row for row in population_rows}
        aligned_rows = [population_by_id[item] for item in aligned_ids]
        preds = {
            variant: np.asarray(
                [maps[variant][item]["prediction_vnd"] for item in aligned_ids],
                dtype=float,
            )
            for variant in ("U0", "R1_FIXED_U0")
        }
        metric_output[population] = _population_metrics(aligned_rows, preds, task10)
        bootstrap_output[population] = _paired_cluster_bootstrap(
            aligned_rows,
            preds["U0"],
            preds["R1_FIXED_U0"],
            task10,
            population=population,
        )
    # Anchor parity must pass before interpreting any R1 metric.
    if (
        abs(
            metric_output["train_oof"]["U0"]["row_weighted"]["MAPE_pct"]
            - EXPECTED_U0_MAPE["train_oof"]
        )
        > 1e-8
        or abs(
            metric_output["validation"]["U0"]["row_weighted"]["MAPE_pct"]
            - EXPECTED_U0_MAPE["validation"]
        )
        > 1e-8
    ):
        raise ValueError(
            "Reused U0 predictions do not reproduce the pinned baseline MAPE"
        )
    slices, reference_quality_records = _build_slices(populations, train_rows, task10)
    city_path = output_dir / "city_metrics.csv"
    _city_metrics_csv(city_path, populations, task10)
    # Read the freshly written city table for the preregistered research gate.
    with city_path.open("r", encoding="utf-8", newline="") as handle:
        city_rows = list(csv.DictReader(handle))
    normalized_city_rows = [
        {
            **row,
            "N": int(row["N"]),
            "MAPE_pct": float(row["MAPE_pct"]),
            "MAE_vnd": float(row["MAE_vnd"]),
            "p95_APE_pct": float(row["p95_APE_pct"]),
        }
        for row in city_rows
        if row["population"] == "validation"
    ]
    gate = _research_gate(metric_output, bootstrap_output, normalized_city_rows)
    reference_delta = _reference_quality_delta(
        full_train_plane, validation_train_residual, reference_quality_records
    )
    residual_distribution = _train_residual_distribution(
        full_train_plane, validation_train_residual, outer_fit_residual_summaries
    )
    full_plane_path = output_dir / "full_train_cross_fitted_reference_features.json"
    _write_json(
        full_plane_path,
        {
            "schema_version": "task11-full-train-crossfit-reference-plane-v1",
            "key": ["inner_fold", "observation_id"],
            "population": "original_train4072_only",
            "source_task10_outerfit_cache_merged": False,
            "records": full_train_plane,
        },
    )
    full_plane_sha = _sha256_file(full_plane_path)
    full_plane_bytes = full_plane_path.stat().st_size
    full_plane_id_hash = _ids_sha256(
        item["observation_id"] for item in full_train_plane
    )
    baseline_parity = {
        "status": "PASS",
        "baseline_manifest_sha256": PINNED["baseline_manifest"],
        "source_train_oof_sha256": PINNED["train_oof_predictions"],
        "source_validation_sha256": PINNED["validation_predictions"],
        "train_oof_N": len(base_oof),
        "validation_N": len(base_validation),
        "train_oof_MAPE_pct": metric_output["train_oof"]["U0"]["row_weighted"][
            "MAPE_pct"
        ],
        "validation_MAPE_pct": metric_output["validation"]["U0"]["row_weighted"][
            "MAPE_pct"
        ],
        "expected_train_oof_MAPE_pct": EXPECTED_U0_MAPE["train_oof"],
        "expected_validation_MAPE_pct": EXPECTED_U0_MAPE["validation"],
        "prediction_reused_without_refit": True,
        "exact_original_ids_and_folds": True,
        "source_target_and_labels_unchanged": True,
        "test_targets_used": False,
    }
    residual_contract = {
        "schema_version": "task11-residual-contract-v1",
        "task_id": TASK_ID,
        "variant": "R1_FIXED_U0",
        "baseline_run": str(BASELINE_REL).replace("\\", "/"),
        "baseline_manifest_sha256": PINNED["baseline_manifest"],
        "task10_run": str(TASK10_RUN_REL).replace("\\", "/"),
        "task10_manifest_sha256": PINNED["task10_manifest"],
        "fold_manifest_sha256": PINNED["fold_manifest"],
        "target": "z = log(asking_price_vnd) - log(P_ref_train_innerOOF)",
        "prediction": "P_hat = exp(log(P_ref_query) + z_hat)",
        "reference_hierarchy": "project -> city_district -> city -> global",
        "reference_smoothing_strength": REFERENCE_SMOOTHING,
        "oof_training_references": (
            "Exact TASK10 (outer_fold, inner_fold, observation_id) cache after "
            "current-engine parity; each outer-fit only"
        ),
        "validation_fit_references": (
            "New full-train inner OOF plane for original train4072, generated in "
            "this run; separate from the five outer-fit cache pools"
        ),
        "outer_oof_query_references": (
            "TASK10 outer-query references; exact original outer-fit pool only"
        ),
        "validation_query_references": (
            "TASK10 validation-query references; original train4072 only"
        ),
        "full_train_reference_plane": {
            "path": full_plane_path.name,
            "sha256": full_plane_sha,
            "bytes": full_plane_bytes,
            "row_count": len(full_train_plane),
            "observation_ids_sha256": full_plane_id_hash,
            "separate_from_outerfit_cache": True,
        },
        "target_reference_x_parity": {
            "formula": (
                "reference_total_price_vnd = area_m2 * reference_ppsqm; "
                "area_times_reference_price_log = log(reference_total_price_vnd)"
            ),
            "training_target_offset_identity": "log(price) = training_ref_log + z",
            "checked_before_each_fit": True,
        },
        "raw_feature_set": F2_FEATURE_SET,
        "raw_feature_fields": input_data["feature_contract"]["raw_fields"],
        "preprocessing": (
            "Pinned SnapshotFeatureStateV3 / LightGBM F2 pipeline; per-fit "
            "preprocessing; existing missing flags"
        ),
        "model_config": {
            **MODEL_CONFIG,
            "random_state": MODEL_SEED,
            "target_transform": "residual natural-log asking-price offset",
        },
        "validation_is_reporting_only": True,
        "tuning_performed": False,
        "test_partition_loaded": False,
        "test_targets_used": False,
        "official_model_changed": False,
    }
    checks = {
        "schema_version": "task11-checks-v1",
        "pinned_inputs_and_helpers_match": True,
        "task10_manifest_and_all_outputs_match": True,
        "task10_reference_cache_exact_current_engine_parity": True,
        "task10_crossfit_cache_has_five_outerfit_pools_not_one_train_plane": True,
        "new_full_train_reference_plane_covers_4072_original_train_ids": len(
            full_train_plane
        )
        == EXPECTED_COUNTS["train"],
        "full_train_reference_plane_is_separately_hashed": True,
        "full_train_cluster_listing_inner_isolation": True,
        "target_reference_offset_identity": True,
        "X_area_times_reference_price_log_matches_training_reference_log": True,
        "original_fold_fit_holdout_ids_preserved": True,
        "output_ids_and_targets_match_pinned_U0": True,
        "validation_used_only_for_frozen_R1_reporting": True,
        "test_partition_loaded": False,
        "test_targets_used": False,
        "source_cohort_integrity_checked_independently_of_metrics": True,
        "official_model_changed": False,
    }
    limitations = {
        "schema_version": "task11-limitations-v1",
        "items": [
            "Validation has been viewed in multiple rounds and is not independent "
            "confirmation.",
            "R1 changes the residual target representation while F2 already "
            "contains reference-derived features; this is an inductive-bias test, "
            "not a new information source.",
            "A result does not isolate a causal negative-transfer mechanism in "
            "references or the estimator.",
            "Reference support counts are descriptive hierarchy counts, not "
            "verified reliability; dispersion and feature-bank audits are "
            "reserved for comparable-v2.",
            "The target is asking price, not transaction price; no test target or "
            "test prediction was used.",
            "No official model adoption occurs, even if the preregistered research "
            "gate passes.",
            "Cohort and labels remain the pinned U0 version; candidate09c is not "
            "included or selected by model metrics.",
        ],
    }
    summary = {
        "schema_version": "task11-summary-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "completed_diagnostic_research_only",
        "population": {
            "train_oof": EXPECTED_COUNTS["train"],
            "validation": EXPECTED_COUNTS["validation"],
        },
        "metrics": metric_output,
        "research_candidate_gate": gate,
        "official_model_changed": False,
        "test_targets_used": False,
        "full_train_reference_plane": {
            "rows": len(full_train_plane),
            "sha256": full_plane_sha,
            "bytes": full_plane_bytes,
        },
    }
    _write_json(output_dir / "baseline_parity.json", baseline_parity)
    _write_json(output_dir / "residual_contract.json", residual_contract)
    _write_json(output_dir / "metrics_same_population.json", metric_output)
    _write_json(output_dir / "paired_cluster_bootstrap.json", bootstrap_output)
    _write_json(
        output_dir / "fold_reference_contract.json",
        {
            "schema_version": "task11-fold-reference-contract-v1",
            "task10_contract_sha256": input_data["task10_reference_contract_sha256"],
            "task10_cache_parity": input_data["cache_parity"],
            "full_train_inner_oof_reference_audit": full_train_audit,
            "oof_model_audit": oof_audit,
            "validation_model_audit": validation_audit,
            "outer_fold_ids": input_data["outer_fold_ids"],
            "test_partition_loaded": False,
            "test_targets_used": False,
        },
    )
    _write_json(output_dir / "train_residual_distribution.json", residual_distribution)
    _write_json(output_dir / "slices.json", slices)
    _write_json(output_dir / "reference_pool_delta.json", reference_delta)
    _write_json(output_dir / "checks.json", checks)
    _write_json(output_dir / "limitations.json", limitations)
    _write_json(output_dir / "summary.json", summary)
    _write_json(
        output_dir / "train_oof_predictions.json",
        {
            "schema_version": "task11-predictions-v1",
            "partition_scope": ["train"],
            "target_included": True,
            "same_ids_as_pinned_U0": True,
            "records": train_records,
        },
    )
    _write_json(
        output_dir / "validation_predictions.json",
        {
            "schema_version": "task11-predictions-v1",
            "partition_scope": ["validation"],
            "target_included": True,
            "same_ids_as_pinned_U0": True,
            "records": validation_records,
        },
    )
    _leaderboard_csv(output_dir / "overall_leaderboard.csv", metric_output)
    r1_oof_mape = metric_output["train_oof"]["R1_FIXED_U0"]["row_weighted"]["MAPE_pct"]
    r1_validation_mape = metric_output["validation"]["R1_FIXED_U0"]["row_weighted"][
        "MAPE_pct"
    ]
    report_lines = [
        "TASK11 — Residual LightGBM quanh reference (R1_FIXED_U0)",
        f"Run: {run_id}",
        (
            f"Cohort ghim: train {EXPECTED_COUNTS['train']}, "
            f"validation {EXPECTED_COUNTS['validation']}; giữ ID/fold U0."
        ),
        (
            f"U0 MAPE: OOF "
            f"{metric_output['train_oof']['U0']['row_weighted']['MAPE_pct']:.9f}%; "
            f"validation "
            f"{metric_output['validation']['U0']['row_weighted']['MAPE_pct']:.9f}%."
        ),
        (
            f"R1 MAPE: OOF "
            f"{r1_oof_mape:.9f}%; "
            f"validation "
            f"{r1_validation_mape:.9f}%."
        ),
        f"Gate nghiên cứu: {gate['status']}; không thay đổi official model.",
        (
            f"Full-train inner-OOF reference plane: {len(full_train_plane)} rows; "
            f"SHA-256 {full_plane_sha}."
        ),
        "Validation chỉ được dùng để báo cáo frozen R1. Không tuning bằng validation.",
        "Support là số cluster tại hierarchy được chọn; không tự xác nhận độ tin cậy.",
        "Không nạp test partition, không dùng test target, không tạo test predictions.",
    ]
    (output_dir / "report.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    handoff = {
        "schema_version": "task11-consumer-handoff-v1",
        "status": "completed_diagnostic_research_only",
        "task11_run": str(output_dir.relative_to(ROOT)).replace("\\", "/"),
        "task11_manifest_path": "manifest.json",
        "task11_manifest_sha256_available_in_manifest": True,
        "task10_run": str(TASK10_RUN_REL).replace("\\", "/"),
        "task10_manifest_sha256": PINNED["task10_manifest"],
        "task10_reference_artifacts": {
            label: {
                "path": detail["path"],
                "sha256": detail["observed_sha256"],
                "bytes": detail["bytes"],
            }
            for label, detail in input_data["reference_artifact_hashes"].items()
        },
        "full_train_reference_plane": {
            "path": full_plane_path.name,
            "sha256": full_plane_sha,
            "bytes": full_plane_bytes,
            "rows": len(full_train_plane),
            "observation_ids_sha256": full_plane_id_hash,
        },
        "baseline": {
            "manifest_sha256": PINNED["baseline_manifest"],
            "fold_manifest_sha256": PINNED["fold_manifest"],
            "train_oof_N": EXPECTED_COUNTS["train"],
            "validation_N": EXPECTED_COUNTS["validation"],
            "cohort_labels_unchanged": True,
        },
        "official_model_changed": False,
        "test_targets_used": False,
        "notes": [
            "This is one fixed residual LightGBM research branch around U0; no "
            "tuning, calibration, blend, comparable-v2, or candidate09c merge.",
            "16,288 TASK10 inner-reference rows cover five outer-fit pools and "
            "are used only with their (outer_fold, inner_fold, observation_id) keys.",
            "The separately generated 4,072-row full-train inner-OOF plane is "
            "used for fitting the validation model and is not assembled from "
            "outer-fit caches.",
            "Reference quality is descriptive by fallback/support and fit scope; "
            "support alone is not verified reliability.",
        ],
        "outputs": {},
    }
    _write_json(output_dir / "handoff.json", handoff)
    if any(
        path.suffix == ".pyc" or "__pycache__" in path.parts
        for path in output_dir.iterdir()
    ):
        raise ValueError(
            "Output manifest must not include Python bytecode/cache artifacts"
        )
    output_names = sorted(path.name for path in output_dir.iterdir() if path.is_file())
    for name in output_names:
        if name.endswith(".json"):
            _check_output_json(output_dir / name)
    # Avoid a recursive self-hash.  The run manifest hashes handoff.json itself.
    handoff["outputs"] = {
        name: _output_manifest_entry(output_dir / name)
        for name in output_names
        if name != "handoff.json"
    }
    _write_json(output_dir / "handoff.json", handoff)
    output_hashes = {
        name: _output_manifest_entry(output_dir / name)
        for name in sorted(path.name for path in output_dir.iterdir() if path.is_file())
    }
    for name in output_hashes:
        if name.endswith(".json"):
            _check_output_json(output_dir / name)
    manifest = {
        "schema_version": "task11-residual-lightgbm-manifest-v1",
        "task_id": TASK_ID,
        "run_id": run_id,
        "status": "completed_diagnostic_research_only",
        "created_at_utc": started.astimezone(UTC).isoformat(),
        "runtime_seconds": elapsed_seconds,
        "command": {
            "argv": list(sys.argv),
            "cwd": str(Path.cwd()),
        },
        "inputs": inputs,
        "code_fingerprint": input_data["code_fingerprint"],
        "model_config": {
            **MODEL_CONFIG,
            "seed": MODEL_SEED,
            "feature_set": F2_FEATURE_SET,
        },
        "feature_contract": residual_contract,
        "outer_fold_ids": input_data["outer_fold_ids"],
        "software_versions": {
            "python": platform.python_version(),
            "numpy": _package_version("numpy"),
            "scikit_learn": _package_version("scikit-learn"),
            "lightgbm": _package_version("lightgbm"),
        },
        "outputs": output_hashes,
        "checks": checks,
        "official_model_changed": False,
        "test_partition_loaded": False,
        "test_targets_used": False,
    }
    _write_json(output_dir / "manifest.json", manifest)
    return output_dir


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def execute(run_id: str | None = None) -> Path:
    started = datetime.now(UTC)
    start_clock = time.perf_counter()
    run_id = run_id or "run_" + started.strftime("%Y%m%dT%H%M%SZ")
    if not run_id.startswith("run_") or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for char in run_id
    ):
        raise ValueError("run_id must start with run_ and use only letters/numbers/_/-")
    output_dir = OUTPUT_ROOT / run_id
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing TASK11 run: {output_dir}"
        )

    verified_inputs = verify_inputs()
    task10 = verified_inputs["task10_module"]
    task14_path = ROOT / "src/avm/modeling/luna_14_market_scope.py"
    task14_runner_path = ROOT / "scripts/run_luna_14_market_scope.py"
    if (
        _sha256_file(task14_path) != PINNED["task14_module"]
        or _sha256_file(task14_runner_path) != PINNED["task14_runner"]
    ):
        raise ValueError(
            "Pinned TASK14 reference helper hash changed before model work"
        )
    from avm.modeling import luna_14_market_scope as task14
    from avm.modeling import snapshot_features_v3, snapshot_protocol_v3

    verified = verified_inputs["verified"]
    preflight = verified_inputs["preflight"]
    rows_by_id, base_oof, base_validation, fold_manifest, load_audit = (
        task10.load_train_validation(
            verified, preflight, verified_inputs["wave_handoff"]
        )
    )
    if (
        load_audit.get("test_rows_loaded") != 0
        or load_audit.get("test_targets_decoded") is not False
    ):
        raise ValueError("Target-scrubbing loader did not preserve the test boundary")
    if any(str(row.get("partition")) == "test" for row in rows_by_id.values()):
        raise ValueError("Test partition entered the TASK11 modeling rows")
    if (
        len(base_oof) != EXPECTED_COUNTS["train"]
        or len(base_validation) != EXPECTED_COUNTS["validation"]
    ):
        raise ValueError(
            "TASK11 train/validation IDs do not match the pinned U0 populations"
        )
    train_ids = set(base_oof)
    validation_ids = set(base_validation)
    train_rows = [rows_by_id[item] for item in sorted(train_ids)]
    validation_rows = [rows_by_id[item] for item in sorted(validation_ids)]
    if set(train_ids) & set(validation_ids):
        raise ValueError("TASK11 train and validation ID overlap")
    if (
        len({str(row["property_cluster_id"]) for row in train_rows})
        != EXPECTED_COUNTS["train_clusters"]
    ):
        raise ValueError("Pinned train property-cluster count changed")
    if (
        len({str(row["property_cluster_id"]) for row in validation_rows})
        != EXPECTED_COUNTS["validation_clusters"]
    ):
        raise ValueError("Pinned validation property-cluster count changed")

    artifacts = verified_inputs["artifacts"]
    rows_for_reference = rows_by_id
    # Confirm cache identity and current engine/matrix parity before reuse.
    crossfit_by_fold, outer_by_fold, validation_cache, reference_audit = (
        _prepare_task10_reference_caches(
            artifacts,
            rows_for_reference,
            fold_manifest,
            task14,
        )
    )

    # A separate full-train plane is built for the one validation-fit model.
    full_train_plane, full_train_audit = _full_train_reference_plane(train_rows, task14)
    full_train_refs_by_id = _reference_rows_by_id(
        full_train_plane, label="new full-train plane"
    )
    for row in train_rows:
        record = full_train_refs_by_id[str(row["observation_id"])]
        if (
            record["reference_role"] != "training_crossfit"
            or record["query_ref_log"] is not None
        ):
            raise ValueError(
                "Full-train reference plane is not a train-only crossfit input"
            )
        _reference_adapter(record, training=True)

    # R1 outer OOF reuses the exact original fold IDs and keyed TASK10 caches.
    train_records, oof_audit, outer_fit_residual_summaries = _train_oof_predictions(
        rows_by_id=rows_by_id,
        base_oof=base_oof,
        fold_manifest=fold_manifest,
        crossfit_by_fold=crossfit_by_fold,
        outer_by_fold=outer_by_fold,
        task10=task10,
        task14=task14,
        snapshot_features_v3=snapshot_features_v3,
        snapshot_protocol_v3=snapshot_protocol_v3,
    )
    validation_records, validation_audit, validation_train_residual = (
        _validation_predictions(
            train_rows=train_rows,
            validation_rows=validation_rows,
            full_train_references=full_train_plane,
            validation_cache=validation_cache,
            base_validation=base_validation,
            task14=task14,
            snapshot_features_v3=snapshot_features_v3,
            snapshot_protocol_v3=snapshot_protocol_v3,
        )
    )
    if set(_variant_map(train_records, "R1_FIXED_U0")) != train_ids:
        raise ValueError("R1 train OOF output IDs changed")
    if set(_variant_map(validation_records, "R1_FIXED_U0")) != validation_ids:
        raise ValueError("R1 validation output IDs changed")

    numeric_fields, categorical_fields = snapshot_features_v3._feature_columns(
        F2_FEATURE_SET
    )
    if len(numeric_fields) != 22 or len(categorical_fields) != 11:
        raise ValueError(
            "Pinned full-F2 raw feature schema must remain 22 numeric / 11 categorical"
        )
    input_data = {
        "feature_contract": {
            "feature_set": F2_FEATURE_SET,
            "numeric_fields": numeric_fields,
            "categorical_fields": categorical_fields,
            "raw_fields": [*numeric_fields, *categorical_fields],
            "raw_numeric_count": len(numeric_fields),
            "raw_categorical_count": len(categorical_fields),
            "raw_feature_count": len(numeric_fields) + len(categorical_fields),
            "missing_flags": (
                "Pinned SnapshotFeatureStateV3 / preprocessing behavior; "
                "no missing-policy change"
            ),
        },
        "task10_reference_contract_sha256": reference_audit[
            "task10_reference_contract_sha256"
        ],
        "cache_parity": reference_audit["cache_parity"],
        "outer_fold_ids": [
            {
                "fold": int(fold["fold"]),
                "fit_ids_sha256": _ids_sha256(fold["fit_ids"]),
                "oof_ids_sha256": _ids_sha256(fold["oof_ids"]),
            }
            for fold in fold_manifest["folds"]
        ],
        "reference_artifact_hashes": {
            label: verified_inputs["input_hashes"][label]
            for label in (
                "fold_reference_contract",
                "cross_fitted_training_reference_features",
                "outer_query_reference_features",
                "validation_query_reference_features",
            )
        },
        "code_fingerprint": {
            "task11_module": {
                "path": str(Path(__file__).relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256_file(Path(__file__).resolve()),
            },
            "task11_runner": {
                "path": "scripts/run_luna_11_residual_lightgbm.py",
                "sha256": _sha256_file(
                    ROOT / "scripts/run_luna_11_residual_lightgbm.py"
                ),
            },
            "task10_and_inherited_helpers": verified_inputs["input_hashes"][
                "inherited_code_fingerprint"
            ],
        },
    }
    inputs = {
        "pins": PINNED,
        "verified_hashes": verified_inputs["input_hashes"],
        "cohort_identity": {
            "source_cohort_version": (
                "Pinned 06c full-F2 U0 cohort and original 05b folds"
            ),
            "baseline_manifest_sha256": PINNED["baseline_manifest"],
            "fold_manifest_sha256": PINNED["fold_manifest"],
            "train_ids_sha256": _ids_sha256(train_ids),
            "validation_ids_sha256": _ids_sha256(validation_ids),
            "labels_validated_against_pinned_U0": True,
            "candidate09c_merged": False,
            "selection_depends_on_model_metrics": False,
        },
        "loader_audit": load_audit,
        "task10_reference_artifact_audit": reference_audit[
            "task10_reference_contract_audit"
        ],
    }
    return _write_run_outputs(
        output_dir,
        inputs=inputs,
        input_data={
            **input_data,
            "full_train_reference_audit": full_train_audit,
            "oof_audit": oof_audit,
            "validation_audit": validation_audit,
        },
        task10=task10,
        train_rows=train_rows,
        validation_rows=validation_rows,
        base_oof=base_oof,
        base_validation=base_validation,
        train_records=train_records,
        validation_records=validation_records,
        full_train_plane=full_train_plane,
        full_train_audit=full_train_audit,
        oof_audit=oof_audit,
        validation_audit=validation_audit,
        outer_fit_residual_summaries=outer_fit_residual_summaries,
        validation_train_residual=validation_train_residual,
        started=started,
        elapsed_seconds=time.perf_counter() - start_clock,
        run_id=run_id,
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run TASK11 fixed-U0 residual LightGBM research"
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Unique output run ID; existing runs are never overwritten",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify exact pinned inputs/helpers and exit without fitting a model",
    )
    args = parser.parse_args(argv)
    if args.verify_only:
        verified = verify_inputs()
        print(
            json.dumps(
                {
                    "status": "pinned_inputs_verified_model_not_run",
                    "task10_run": str(TASK10_RUN_REL).replace("\\", "/"),
                    "task10_manifest_sha256": PINNED["task10_manifest"],
                    "task10_output_count": len(verified["task10_outputs"]),
                    "full_train_inner_oof_plane_required": EXPECTED_COUNTS["train"],
                    "model_run": False,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0
    output = execute(args.run_id)
    manifest_path = output / "manifest.json"
    print(f"TASK11 output: {output.relative_to(ROOT)}")
    print(f"TASK11 manifest SHA-256: {_sha256_file(manifest_path)}")
    return 0


__all__ = ["execute", "main", "verify_inputs"]
