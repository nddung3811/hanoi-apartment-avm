"""Fail-closed reproduction of the corrected historical T00 anchor."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from avm.data.lineage import AnchorSpec, load_anchor, verify_anchor
from avm.experiments.contracts import RunRecord
from avm.experiments.registry import write_run_record
from avm.reporting.artifacts import write_json_artifact

PROTOCOL_PATH = Path("configs/protocols/corrected_t00_reproduction.toml")
PROTOCOL_SHA256 = "2338b8e35f50acb7cf3827b6c79731f98ac23953582b1415e28d11da5e1d984c"
SUPPORTED_ANCHOR_ID = "corrected_t00_20261010"


@dataclass(frozen=True, slots=True)
class ReproductionResult:
    run_id: str
    status: str
    output_dir: Path


class ReproductionError(RuntimeError):
    """A reproduction stop with a named stage and a non-parity classification."""

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        classification: str,
        expected: Any = None,
        actual: Any = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.classification = classification
        self.expected = expected
        self.actual = actual


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_path(root: Path, value: str) -> Path:
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ReproductionError(
            f"Pinned path escapes repository: {value}",
            stage="path_resolution",
            classification="anchor_or_protocol_error",
        ) from exc
    return candidate


def _protocol(root: Path) -> tuple[dict[str, Any], str]:
    path = _repo_path(root, PROTOCOL_PATH.as_posix())
    actual_hash = _sha256(path)
    if actual_hash != PROTOCOL_SHA256:
        raise ReproductionError(
            "Corrected T00 reproduction protocol hash mismatch",
            stage="protocol_hash",
            classification="anchor_or_protocol_error",
            expected=PROTOCOL_SHA256,
            actual=actual_hash,
        )
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version") != "avm.corrected-t00-reproduction-protocol.v1"
        or payload.get("anchor_id") != SUPPORTED_ANCHOR_ID
        or payload.get("offline_only") is not True
        or payload.get("candidate_selection") is not False
    ):
        raise ReproductionError(
            "Unsupported or unsafe reproduction protocol",
            stage="protocol_schema",
            classification="anchor_or_protocol_error",
        )
    return payload, actual_hash


def _runtime_versions() -> dict[str, str]:
    def installed(distribution: str) -> str:
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            return "NOT_INSTALLED"

    return {
        "python": platform.python_version(),
        "numpy": installed("numpy"),
        "scikit_learn": installed("scikit-learn"),
        "lightgbm": installed("lightgbm"),
    }


def _assert_runtime(anchor: AnchorSpec, protocol: dict[str, Any]) -> dict[str, str]:
    actual = _runtime_versions()
    expected = {
        "python": str(anchor.section("environment")["python"]),
        "numpy": str(anchor.section("environment")["numpy"]),
        "scikit_learn": str(anchor.section("environment")["scikit_learn"]),
        "lightgbm": str(anchor.section("environment")["lightgbm"]),
    }
    protocol_expected = {
        "python": protocol["required_python"],
        "numpy": protocol["required_numpy"],
        "scikit_learn": protocol["required_scikit_learn"],
        "lightgbm": protocol["required_lightgbm"],
    }
    if expected != protocol_expected:
        raise ReproductionError(
            "Anchor environment differs from the pinned reproduction protocol",
            stage="environment_contract",
            classification="anchor_or_protocol_error",
            expected=protocol_expected,
            actual=expected,
        )
    if actual != expected:
        raise ReproductionError(
            "Runtime differs from the corrected T00 anchor; use the repository .venv",
            stage="environment",
            classification="environment_difference",
            expected=expected,
            actual=actual,
        )
    return actual


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _records(payload: Any, *, name: str) -> list[dict[str, Any]]:
    rows = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ReproductionError(
            f"{name} must contain a records list of objects",
            stage="input_schema",
            classification="anchor_or_input_contract_error",
        )
    ids = [str(row.get("observation_id") or "") for row in rows]
    if any(not identifier for identifier in ids) or len(ids) != len(set(ids)):
        raise ReproductionError(
            f"{name} has missing or duplicate observation IDs",
            stage="input_ids",
            classification="anchor_or_input_contract_error",
        )
    return rows


def _hash_ids(rows: list[dict[str, Any]]) -> str:
    return hashlib.sha256(
        "\n".join(sorted(str(row["observation_id"]) for row in rows)).encode("utf-8")
    ).hexdigest()


def _assert_optional_source_partition(
    source_row: dict[str, Any], *, expected_partition: str
) -> None:
    """Honor a source partition column when present; pointer remains authoritative."""
    source_partition = source_row.get("partition")
    if source_partition is not None and source_partition != expected_partition:
        raise ReproductionError(
            "Query label source partition conflicts with the sealed pointer",
            stage="query_label_partition",
            classification="anchor_or_input_contract_error",
            expected=expected_partition,
            actual=source_partition,
        )


def _load_anchor_pins(anchor: AnchorSpec) -> dict[str, Any]:
    matrix_path = anchor.path_for("features", "matrix_contract_path")
    prediction_path = anchor.path_for("artifacts", "predictions_path")
    metrics_path = anchor.path_for("artifacts", "metrics_path")
    values = {
        "matrix_contract": _read_json(matrix_path),
        "historical_predictions": _read_json(prediction_path),
        "historical_metrics": _read_json(metrics_path),
    }
    return values


def _verify_protocol_inputs(
    root: Path, protocol: dict[str, Any], anchor: AnchorSpec
) -> dict[str, Any]:
    for section in ("historical_run", "historical_artifacts", "labels"):
        for key, expected in protocol[section].items():
            if key.endswith("_path"):
                path = _repo_path(root, str(expected))
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Pinned protocol input is missing: {expected}"
                    )
                hash_key = key.removesuffix("_path") + "_sha256"
                declared = protocol[section].get(hash_key)
                if declared is None:
                    # Query labels are checked only after prediction parity.
                    if section == "labels" and key == "query_source_path":
                        continue
                    raise ReproductionError(
                        f"Protocol has no checksum for {section}.{key}",
                        stage="protocol_schema",
                        classification="anchor_or_protocol_error",
                    )
                if section == "labels" and key == "query_source_path":
                    # Only the metadata pointer is read before prediction parity.
                    continue
                actual = _sha256(path)
                if actual != declared:
                    raise ReproductionError(
                        f"Protocol input hash mismatch: {expected}",
                        stage="protocol_input_hash",
                        classification="anchor_or_input_hash_mismatch",
                        expected=declared,
                        actual=actual,
                    )
    manifest = _read_json(
        _repo_path(root, str(protocol["historical_run"]["manifest_path"]))
    )
    if manifest.get("run_id") != protocol["historical_run"]["run_id"]:
        raise ReproductionError(
            "Historical run ID differs from the reproduction protocol",
            stage="historical_manifest",
            classification="anchor_or_protocol_error",
        )
    if (
        manifest.get("mode") != "final_test"
        or manifest.get("test_policy", {}).get("test_used_for_selection") is not False
    ):
        raise ReproductionError(
            "Historical run does not prove test was excluded from selection",
            stage="historical_manifest",
            classification="anchor_or_protocol_error",
        )
    for role in ("predictions", "metrics", "matrix_contract", "label_source_pins"):
        path = protocol["historical_artifacts"][f"{role}_path"]
        digest = protocol["historical_artifacts"][f"{role}_sha256"]
        if (
            manifest.get("output_hashes_excluding_manifest_and_handoff", {}).get(
                f"{role}.json"
            )
            != digest
        ):
            raise ReproductionError(
                f"Historical manifest does not pin {role}",
                stage="historical_manifest",
                classification="anchor_or_protocol_error",
            )
    if (
        manifest.get("input_hashes", {}).get("query_label_metadata")
        != protocol["labels"]["pointer_sha256"]
    ):
        raise ReproductionError(
            "Historical manifest does not pin query label metadata",
            stage="historical_manifest",
            classification="anchor_or_protocol_error",
        )
    if (
        manifest.get("input_hashes", {}).get("query_labels")
        != protocol["labels"]["query_source_sha256"]
    ):
        raise ReproductionError(
            "Historical manifest does not pin query labels",
            stage="historical_manifest",
            classification="anchor_or_protocol_error",
        )
    label_pins = _read_json(
        _repo_path(root, protocol["historical_artifacts"]["label_source_pins_path"])
    )
    query = label_pins.get("query", {})
    source = query.get("source", {})
    expected_query = protocol["labels"]
    if (
        query.get("metadata_path") != expected_query["pointer_path"]
        or query.get("metadata_sha256") != expected_query["pointer_sha256"]
        or query.get("partition") != "test"
        or source.get("path") != expected_query["query_source_path"]
        or source.get("sha256") != expected_query["query_source_sha256"]
        or source.get("expected_sha256") != expected_query["query_source_sha256"]
        or source.get("match") is not True
        or query.get("pointer_statuses") != [expected_query["query_pointer_status"]]
        or query.get("records") != expected_query["query_rows"]
        or label_pins.get("test_label_gate")
        != "opened_only_after_validation_parity_PASS"
    ):
        raise ReproductionError(
            "Historical query-label provenance differs from the protocol",
            stage="query_label_provenance",
            classification="anchor_or_protocol_error",
        )
    fit = label_pins.get("train", {})
    validation = label_pins.get("validation", {})
    for section in (fit, validation):
        source = section.get("source", {})
        if (
            section.get("metadata_path") != expected_query["pointer_path"]
            or section.get("metadata_sha256") != expected_query["pointer_sha256"]
            or source.get("path") != expected_query["fit_source_path"]
            or source.get("sha256") != expected_query["fit_source_sha256"]
            or source.get("expected_sha256") != expected_query["fit_source_sha256"]
            or source.get("match") is not True
        ):
            raise ReproductionError(
                "Historical fit-label provenance differs from the protocol",
                stage="fit_label_provenance",
                classification="anchor_or_protocol_error",
            )
    pointer = _read_json(_repo_path(root, expected_query["pointer_path"]))
    if pointer.get("target_field") != "asking_price_vnd":
        raise ReproductionError(
            "Label pointer target field differs from the anchor target",
            stage="label_pointer",
            classification="anchor_or_protocol_error",
        )
    pointer_by_id = {
        str(item.get("observation_id")): item
        for item in pointer.get("records", [])
        if isinstance(item, dict)
    }
    query_rows = [
        item for item in pointer_by_id.values() if item.get("partition") == "test"
    ]
    if len(query_rows) != int(expected_query["query_rows"]):
        raise ReproductionError(
            "Query-label pointer row count differs from protocol",
            stage="label_pointer",
            classification="anchor_or_protocol_error",
            expected=expected_query["query_rows"],
            actual=len(query_rows),
        )
    return {
        "historical_manifest_sha256": protocol["historical_run"]["manifest_sha256"],
        "label_source_pins_sha256": protocol["historical_artifacts"][
            "label_source_pins_sha256"
        ],
        "pointer_sha256": expected_query["pointer_sha256"],
        "fit_source_path": expected_query["fit_source_path"],
        "fit_source_sha256": expected_query["fit_source_sha256"],
        "query_source_path": expected_query["query_source_path"],
        "query_source_sha256": expected_query["query_source_sha256"],
        "query_label_rows": len(query_rows),
        "query_labels_opened": False,
    }


def _load_fit_labels(
    root: Path,
    protocol: dict[str, Any],
    pointer_payload: dict[str, Any],
    fit_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    labels_cfg = protocol["labels"]
    source_path = _repo_path(root, labels_cfg["fit_source_path"])
    if _sha256(source_path) != labels_cfg["fit_source_sha256"]:
        raise ReproductionError(
            "Fit label source hash mismatch",
            stage="fit_label_hash",
            classification="anchor_or_input_hash_mismatch",
        )
    expected_ids = {str(row["observation_id"]) for row in fit_rows}
    pointer_rows = [
        item
        for item in pointer_payload["records"]
        if str(item.get("observation_id")) in expected_ids
        and item.get("partition") in {"train", "validation"}
    ]
    if {str(item["observation_id"]) for item in pointer_rows} != expected_ids:
        raise ReproductionError(
            "Fit label pointer IDs differ from the fit cohort",
            stage="fit_label_ids",
            classification="anchor_or_input_contract_error",
        )
    for item in pointer_rows:
        if (
            item.get("label_source_path") != labels_cfg["fit_source_path"]
            or item.get("label_source_sha256") != labels_cfg["fit_source_sha256"]
            or item.get("target_field") != "asking_price_vnd"
        ):
            raise ReproductionError(
                "Fit label pointer source differs from protocol",
                stage="fit_label_pointer",
                classification="anchor_or_protocol_error",
            )
    payload = _read_json(source_path)
    records = _records(payload, name="fit label source")
    by_id = {str(row["observation_id"]): row for row in records}
    if not expected_ids.issubset(by_id):
        raise ReproductionError(
            "Fit label source does not cover fit IDs",
            stage="fit_label_ids",
            classification="anchor_or_input_contract_error",
        )
    result: list[dict[str, Any]] = []
    for row in fit_rows:
        identifier = str(row["observation_id"])
        source = by_id[identifier]
        value = source.get("asking_price_vnd")
        if value is None or not math.isfinite(float(value)) or float(value) <= 0:
            raise ReproductionError(
                f"Invalid fit label: {identifier}",
                stage="fit_label_value",
                classification="anchor_or_input_contract_error",
            )
        copied = dict(row)
        copied["asking_price_vnd"] = float(value)
        result.append(copied)
    return result


def _load_query_labels_after_parity(
    root: Path,
    protocol: dict[str, Any],
    pointer_payload: dict[str, Any],
    query_rows: list[dict[str, Any]],
    execution_state: dict[str, bool],
) -> list[float]:
    labels_cfg = protocol["labels"]
    expected_ids = {str(row["observation_id"]) for row in query_rows}
    pointer_rows = [
        item
        for item in pointer_payload["records"]
        if item.get("partition") == "test"
        and str(item.get("observation_id")) in expected_ids
    ]
    if {str(item["observation_id"]) for item in pointer_rows} != expected_ids:
        raise ReproductionError(
            "Query label pointer IDs differ from the query cohort",
            stage="query_label_ids",
            classification="anchor_or_input_contract_error",
        )
    for item in pointer_rows:
        if (
            item.get("label_source_path") != labels_cfg["query_source_path"]
            or item.get("label_source_sha256") != labels_cfg["query_source_sha256"]
            or item.get("status") != labels_cfg["query_pointer_status"]
            or item.get("target_field") != "asking_price_vnd"
        ):
            raise ReproductionError(
                "Query label pointer differs from the sealed protocol",
                stage="query_label_pointer",
                classification="anchor_or_protocol_error",
            )
    source_path = _repo_path(root, labels_cfg["query_source_path"])
    execution_state["query_labels_opened"] = True
    actual_hash = _sha256(source_path)
    if actual_hash != labels_cfg["query_source_sha256"]:
        raise ReproductionError(
            "Query label source hash mismatch after prediction parity",
            stage="query_label_hash",
            classification="anchor_or_input_hash_mismatch",
            expected=labels_cfg["query_source_sha256"],
            actual=actual_hash,
        )
    records = _records(_read_json(source_path), name="query label source")
    by_id = {str(row["observation_id"]): row for row in records}
    if not expected_ids.issubset(by_id):
        raise ReproductionError(
            "Query label source does not cover query IDs",
            stage="query_label_ids",
            classification="anchor_or_input_contract_error",
        )
    labels: list[float] = []
    for row in query_rows:
        source = by_id[str(row["observation_id"])]
        # The pinned label pointer identifies the test IDs. The historical
        # source is keyed by observation_id and has no partition column.
        _assert_optional_source_partition(source, expected_partition="test")
        value = source.get("asking_price_vnd")
        if value is None or not math.isfinite(float(value)) or float(value) <= 0:
            raise ReproductionError(
                "Invalid query label after parity gate",
                stage="query_label_value",
                classification="anchor_or_input_contract_error",
            )
        labels.append(float(value))
    return labels


def _compare_prediction_sets(
    actual_records: list[dict[str, Any]],
    expected_payload: Any,
    tolerance: float,
) -> dict[str, Any]:
    expected_records = _records(expected_payload, name="historical predictions")
    actual = {str(item["observation_id"]): item for item in actual_records}
    expected = {str(item["observation_id"]): item for item in expected_records}
    if actual.keys() != expected.keys():
        raise ReproductionError(
            "Prediction ID set mismatch",
            stage="prediction_ids",
            classification="cohort_or_split_mismatch",
            expected={
                "count": len(expected),
                "ids_sha256": _hash_ids(expected_records),
            },
            actual={"count": len(actual), "ids_sha256": _hash_ids(actual_records)},
        )
    differences = [
        abs(
            float(actual[identifier]["prediction_vnd"])
            - float(expected[identifier]["prediction_vnd"])
        )
        for identifier in sorted(actual)
    ]
    maximum = max(differences, default=0.0)
    parity = {
        "status": "PASS" if maximum <= tolerance else "FAIL",
        "prediction_count": len(actual),
        "prediction_ids_sha256": _hash_ids(actual_records),
        "max_abs_prediction_delta_vnd": maximum,
        "mean_abs_prediction_delta_vnd": sum(differences) / len(differences)
        if differences
        else 0.0,
        "tolerance_vnd": tolerance,
        "test_used_for_selection": False,
        "query_labels_opened": False,
    }
    if parity["status"] != "PASS":
        raise ReproductionError(
            "Corrected T00 prediction parity failed",
            stage="predictions",
            classification="model_or_environment_or_historical_behavior",
            expected=tolerance,
            actual=maximum,
        )
    return parity


def _compare_metrics(
    actual: dict[str, Any], expected: dict[str, Any], protocol: dict[str, Any]
) -> dict[str, Any]:
    relative = float(protocol["metric_relative_tolerance"])
    absolute_vnd = float(protocol["metric_absolute_tolerance_vnd"])
    comparisons: dict[str, Any] = {}
    for key, expected_value in expected.items():
        actual_value = actual.get(key)
        if isinstance(expected_value, dict):
            if not isinstance(actual_value, dict):
                raise ReproductionError(
                    f"Metric object missing: {key}",
                    stage="metrics",
                    classification="metric_contract_mismatch",
                )
            comparisons[key] = _compare_metrics(actual_value, expected_value, protocol)
            continue
        if expected_value is None or actual_value is None:
            passed = expected_value is actual_value
            delta = None
        elif isinstance(expected_value, (int, float)) and not isinstance(
            expected_value, bool
        ):
            delta = abs(float(actual_value) - float(expected_value))
            atol = absolute_vnd if key in {"mae", "rmse"} else 1e-12
            passed = math.isclose(
                float(actual_value),
                float(expected_value),
                rel_tol=relative,
                abs_tol=atol,
            )
        else:
            delta = None
            passed = actual_value == expected_value
        comparisons[key] = {
            "status": "PASS" if passed else "FAIL",
            "expected": expected_value,
            "actual": actual_value,
            "absolute_delta": delta,
        }
        if not passed:
            raise ReproductionError(
                f"Metric parity failed: {key}",
                stage="metrics",
                classification="metric_definition_or_label_mismatch",
                expected=expected_value,
                actual=actual_value,
            )
    return {"status": "PASS", "comparisons": comparisons}


def _new_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"repro_corrected_t00_{stamp}"


def _output_path(repo_root: Path, output_dir: Path) -> Path:
    target = (
        (repo_root / output_dir).resolve()
        if not output_dir.is_absolute()
        else output_dir.resolve()
    )
    try:
        target.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError("Output directory must remain inside the repository") from exc
    if target.exists():
        raise FileExistsError(f"Output directory already exists: {target}")
    return target


def _write_failure(
    output_dir: Path,
    *,
    run_id: str,
    anchor_id: str | None,
    environment: dict[str, str],
    error: Exception,
    command: tuple[str, ...],
    execution_state: dict[str, bool],
) -> None:
    stage = getattr(error, "stage", "runner")
    classification = getattr(error, "classification", "execution_error")
    evidence = {
        "schema_version": "avm.reproduction-failure.v1",
        "run_id": run_id,
        "anchor_id": anchor_id,
        "status": "parity_failed"
        if classification
        in {
            "cohort_or_split_mismatch",
            "model_or_environment_or_historical_behavior",
            "metric_definition_or_label_mismatch",
        }
        else "failed",
        "stage": stage,
        "classification": classification,
        "error": str(error),
        "expected": getattr(error, "expected", None),
        "actual": getattr(error, "actual", None),
        "environment": environment,
        "fresh_fit_performed": execution_state["fresh_fit_performed"],
        "prediction_parity_passed": execution_state["prediction_parity_passed"],
        "query_labels_opened": execution_state["query_labels_opened"],
        "test_used_for_selection": False,
        "limitations": ["No candidate selection was performed."],
    }
    pin = write_json_artifact(
        output_dir, "failure.json", evidence, role="failure_evidence"
    )
    record = RunRecord(
        run_id=run_id,
        run_kind="reproduction",
        status=evidence["status"],
        created_at_utc=datetime.now(UTC).isoformat(),
        anchor_id=anchor_id,
        scope="train+validation fit → test query; metrics only after prediction parity",
        environment=environment,
        code_revision={"status": "unknown; repository contains pre-existing changes"},
        command=command,
        parity={
            "status": evidence["status"],
            "failed_stage": stage,
            "failure_classification": classification,
            "fresh_fit_performed": execution_state["fresh_fit_performed"],
            "prediction_parity_passed": execution_state["prediction_parity_passed"],
            "query_labels_opened": execution_state["query_labels_opened"],
        },
        artifacts=(pin,),
        limitations=tuple(evidence["limitations"]),
    )
    write_run_record(output_dir / "registry", record)


def reproduce_anchor(
    *,
    anchor_path: Path,
    repo_root: Path,
    output_dir: Path,
    offline: bool,
) -> ReproductionResult:
    """Fit the corrected T00 once, check pinned parity, then calculate metrics."""

    if not offline:
        raise ValueError("Only --offline reproduction is supported")
    root = repo_root.resolve()
    target = _output_path(root, output_dir)
    run_id = _new_run_id()
    target.mkdir(parents=True, exist_ok=False)
    command = (
        sys.executable,
        "-m",
        "avm",
        "reproduce",
        "--anchor",
        anchor_path.as_posix(),
        "--offline",
        "--output",
        output_dir.as_posix(),
    )
    environment: dict[str, str] = {"python": platform.python_version()}
    anchor_id: str | None = None
    execution_state = {
        "fresh_fit_performed": False,
        "prediction_parity_passed": False,
        "query_labels_opened": False,
    }
    try:
        protocol, protocol_hash = _protocol(root)
        resolved_anchor_path = (
            anchor_path if anchor_path.is_absolute() else root / anchor_path
        )
        anchor = load_anchor(resolved_anchor_path, repo_root=root)
        anchor_id = anchor.anchor_id
        if anchor_id != SUPPORTED_ANCHOR_ID:
            raise ReproductionError(
                "This Phase 1 reproduction command supports corrected T00 only",
                stage="anchor_scope",
                classification="unsupported_anchor_scope",
                expected=SUPPORTED_ANCHOR_ID,
                actual=anchor_id,
            )
        if protocol.get("anchor_id") != anchor_id:
            raise ReproductionError(
                "Anchor ID differs from reproduction protocol",
                stage="anchor_scope",
                classification="anchor_or_protocol_error",
            )
        environment = _assert_runtime(anchor, protocol)
        verification = verify_anchor(anchor, required_scope="metadata")
        protocol_audit = _verify_protocol_inputs(root, protocol, anchor)
        pins = _load_anchor_pins(anchor)
        pointer_payload = _read_json(
            _repo_path(root, protocol["labels"]["pointer_path"])
        )

        from avm.modeling.evaluation import compute_metrics
        from avm.modeling.features.contracts import adapt_corrected_t00_rows
        from avm.modeling.historical_t00 import replay_scope

        dataset_path = anchor.path_for("dataset", "path")
        dataset_payload = _read_json(dataset_path)
        raw_rows = _records(dataset_payload, name="corrected T00 dataset")
        geo_path = anchor.path_for("dataset", "strict_geo_path")
        geo_rows = _records(_read_json(geo_path), name="strict GEO overlay")
        adapted = adapt_corrected_t00_rows(
            raw_rows,
            geo_rows,
            expected_partition_counts={"train": 4072, "validation": 949, "test": 1242},
        )
        if adapted.audit.get("target_fields_read") != []:
            raise ReproductionError(
                "Target-free row adapter accessed target fields",
                stage="target_free_adapter",
                classification="query_label_access_violation",
                actual=adapted.audit.get("target_fields_read"),
            )
        all_rows = [dict(row) for row in adapted.rows]
        fit_covariates = [
            row
            for row in all_rows
            if row.get("partition") in protocol["fit_partitions"]
        ]
        query_rows = [row for row in all_rows if row.get("partition") == "test"]
        if not fit_covariates or not query_rows:
            raise ReproductionError(
                "Fit or query partition is empty",
                stage="partition_scope",
                classification="cohort_or_split_mismatch",
            )
        if any("asking_price_vnd" in row for row in query_rows):
            raise ReproductionError(
                "Query rows contain target values before parity",
                stage="query_target_guard",
                classification="query_label_access_violation",
            )
        fit_rows = _load_fit_labels(root, protocol, pointer_payload, fit_covariates)
        replay = replay_scope(anchor, fit_rows, query_rows)
        execution_state["fresh_fit_performed"] = True

        expected_matrix = pins["matrix_contract"]
        expected_hashes = expected_matrix["matrix_hashes"]
        actual_hashes = replay.hashes
        mapping = {
            "fit_raw": "fit_raw34",
            "query_raw": "query_raw34",
            "fit_encoded": "fit_encoded",
            "query_encoded": "query_encoded",
            "encoded_feature_names": "encoded_feature_names",
        }
        matrix_comparisons = {
            core: {
                "status": "PASS"
                if actual_hashes.get(core) == expected_hashes.get(historical)
                else "FAIL",
                "expected": expected_hashes.get(historical),
                "actual": actual_hashes.get(core),
            }
            for core, historical in mapping.items()
        }
        logical_order = list(replay.fit_matrix.logical_columns)
        names_width = len(replay.encoded_feature_names)
        matrix_audit = {
            "schema_version": "avm.t00-matrix-parity.v1",
            "anchor_id": anchor_id,
            "status": "PASS"
            if all(item["status"] == "PASS" for item in matrix_comparisons.values())
            and logical_order == expected_matrix["matrix_order"]
            and names_width == expected_matrix["encoded_feature_count"]
            else "FAIL",
            "logical_feature_count": len(logical_order),
            "logical_order": logical_order,
            "expected_logical_count": expected_matrix["logical_feature_count"],
            "encoded_width": names_width,
            "expected_encoded_width": expected_matrix["encoded_feature_count"],
            "encoded_width_semantics": "encoded columns, not business-feature count",
            "hash_comparisons": matrix_comparisons,
            "fit_matrix_ids_sha256": _hash_ids(fit_rows),
            "query_matrix_ids_sha256": _hash_ids(query_rows),
            "fit_rows": len(fit_rows),
            "query_rows": len(query_rows),
            "group_isolation": replay.isolation,
            "feature_consumption": replay.fit_matrix.consumption_audit,
            "query_labels_opened": False,
        }
        if matrix_audit["status"] != "PASS":
            raise ReproductionError(
                "Corrected T00 matrix parity failed",
                stage="matrix",
                classification="refactor_or_historical_feature_behavior",
                expected={
                    "hashes": expected_hashes,
                    "logical_order": expected_matrix["matrix_order"],
                    "encoded_width": expected_matrix["encoded_feature_count"],
                },
                actual={
                    "hashes": actual_hashes,
                    "logical_order": logical_order,
                    "encoded_width": names_width,
                },
            )
        if not replay.isolation.get("passed"):
            raise ReproductionError(
                "Group isolation failed for the query scope",
                stage="group_isolation",
                classification="leakage_guard_failure",
                actual=replay.isolation,
            )

        actual_prediction_records = [
            {
                "observation_id": str(row["observation_id"]),
                "partition": "test",
                "prediction_vnd": float(prediction),
            }
            for row, prediction in zip(query_rows, replay.predictions, strict=True)
        ]
        prediction_parity = _compare_prediction_sets(
            actual_prediction_records,
            pins["historical_predictions"],
            float(protocol["prediction_tolerance_vnd"]),
        )
        execution_state["prediction_parity_passed"] = True
        prediction_pin = write_json_artifact(
            target,
            "predictions.json",
            {
                "schema_version": "avm.reproduction-predictions.v1",
                "anchor_id": anchor_id,
                "partition": "test",
                "records": actual_prediction_records,
            },
            role="predictions",
        )
        matrix_pin = write_json_artifact(
            target, "matrix_parity.json", matrix_audit, role="matrix_parity"
        )

        # This is the only point where query labels may be opened.
        query_labels = _load_query_labels_after_parity(
            root, protocol, pointer_payload, query_rows, execution_state
        )
        actual_metrics = compute_metrics(query_labels, list(replay.predictions))
        metric_parity = _compare_metrics(
            actual_metrics, pins["historical_metrics"], protocol
        )
        metrics_pin = write_json_artifact(
            target,
            "metrics.json",
            {
                "schema_version": "avm.reproduction-metrics.v1",
                "anchor_id": anchor_id,
                "partition": "test",
                "query_label_access": "after prediction parity; diagnostic only",
                "test_used_for_selection": False,
                "metrics": actual_metrics,
                "parity": metric_parity,
            },
            role="metrics",
        )
        parity_payload = {
            "schema_version": "avm.reproduction-parity.v1",
            "anchor_id": anchor_id,
            "anchor_verification": {
                "status": "PASS",
                "scope": "metadata",
                "checked_file_count": len(verification.checked),
                "verification_status": verification.verification_status,
            },
            "protocol_sha256": protocol_hash,
            "protocol_inputs": protocol_audit,
            "matrix": matrix_audit,
            "predictions": prediction_parity,
            "metrics": metric_parity,
            "fresh_fit_performed": True,
            "query_labels_opened": True,
            "test_used_for_selection": False,
            "status": "PASS",
        }
        parity_pin = write_json_artifact(
            target, "parity.json", parity_payload, role="parity"
        )
        report = {
            "schema_version": "avm.reproduction-summary.v1",
            "run_id": run_id,
            "anchor_id": anchor_id,
            "status": "fresh_reproduced",
            "environment": environment,
            "data_scope": {
                "dataset_version": anchor.section("dataset")["version"],
                "fit_partitions": list(protocol["fit_partitions"]),
                "fit_rows": len(fit_rows),
                "query_partition": protocol["query_partition"],
                "query_rows": len(query_rows),
                "fit_ids_sha256": _hash_ids(fit_rows),
                "query_ids_sha256": _hash_ids(query_rows),
            },
            "reference_scope": {
                "training": "five-fold group OOF in fit pool",
                "query": "fit-pool-only; query-cluster excluded",
                "minimum_support_gate": False,
            },
            "feature_scope": {
                "logical_count": 34,
                "encoded_width": names_width,
                "seven_constant_unknown_fields": list(
                    replay.fit_matrix.consumption_audit.get("seven_fields", {})
                ),
            },
            "parity": parity_payload,
            "limitations": [
                "U0 remains separate and is unsupported by this command.",
                "The original TASK25 pipeline and full encoded matrix are unavailable.",
                "Phase 1 does not run candidate experiments or select models.",
            ],
        }
        summary_pin = write_json_artifact(
            target, "summary.json", report, role="summary"
        )
        artifacts = (
            prediction_pin,
            matrix_pin,
            metrics_pin,
            parity_pin,
            summary_pin,
        )
        record = RunRecord(
            run_id=run_id,
            run_kind="reproduction",
            status="fresh_reproduced",
            created_at_utc=datetime.now(UTC).isoformat(),
            anchor_id=anchor_id,
            scope="train+validation fit; fixed test query; metrics diagnostic-only",
            versions={
                "data": anchor.section("dataset")["version"],
                "cohort": "fixed corrected T00 cohort",
                "split": "anchor-pinned partition rows + group-isolated reference OOF",
                "feature": anchor.section("features")["feature_set"],
                "reference": anchor.section("reference")["sha256"],
                "preprocessing": anchor.section("preprocessing")["sha256"],
                "model": anchor.section("model")["config_id"],
            },
            environment={
                **environment,
                "executable": str(Path(__import__("sys").executable)),
            },
            code_revision={"status": "unknown; repo has pre-existing changes"},
            command=command,
            cohort=report["data_scope"],
            split_audit=replay.isolation,
            parity={
                "status": "PASS",
                "fresh_fit_performed": True,
                "prediction": prediction_parity,
                "matrix": matrix_audit,
                "metrics": metric_parity,
                "test_used_for_selection": False,
            },
            metrics=actual_metrics,
            fitted_objects={
                "estimator": "fit in memory for this reproduction; not serialized",
                "preprocessor": "fit in memory for this reproduction; not serialized",
                "full_encoded_fit_matrix": "not serialized",
            },
            artifacts=artifacts,
            limitations=tuple(report["limitations"]),
        )
        write_run_record(target / "registry", record)
        return ReproductionResult(run_id, "fresh_reproduced", target)
    except Exception as exc:
        try:
            _write_failure(
                target,
                run_id=run_id,
                anchor_id=anchor_id,
                environment=environment,
                error=exc,
                command=command,
                execution_state=execution_state,
            )
        except Exception as record_exc:
            raise RuntimeError(
                "Could not serialize failure evidence after the error: "
                f"{exc}; {record_exc}"
            ) from exc
        if isinstance(exc, ReproductionError):
            raise
        raise ReproductionError(
            str(exc),
            stage="runner",
            classification="execution_error",
        ) from exc
