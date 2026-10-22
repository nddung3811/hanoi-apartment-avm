"""Gate-protected five-fold runner for the M0 no-reference ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import sklearn

from avm.data.lineage import load_anchor
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import historical_matrix_hash
from avm.modeling.m0_no_reference_v1 import (
    m0_feature_contract_v1,
    select_m0_raw_matrix_v1,
)
from avm.modeling.models import build_historical_pipeline, model_config

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_004"
CONTROL = RUN / "baseline_quality_exclusion_attempt_002/candidate_attempt_001"
CHECKPOINT = RUN / "root_resume_review_attempt_001/current_checkpoint.json"
FIT_MANIFEST = CONTROL / "fit_manifest.json"
ANCHOR = Path("configs/anchors/corrected_t00_20261010.toml")
TARGET_KEY = "asking_price_vnd"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "joblib": joblib.__version__,
    }


def _verify_checkpoint_and_control(root: Path, protocol: dict[str, Any]) -> None:
    checkpoint_path = root / CHECKPOINT
    if _sha256(checkpoint_path) != protocol.get("checkpoint_sha256"):
        raise ValueError("m0_v1_checkpoint_hash_mismatch")
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint.get("status") != "ROOT_REVIEW_COMPLETE_RESEARCH_READY":
        raise ValueError("m0_v1_checkpoint_not_research_ready")
    for key, item in checkpoint["current_control"].items():
        relative = item["path"]
        expected = item["sha256"]
        path = root / relative
        if protocol["control_pins"].get(key) != expected:
            raise ValueError(f"m0_v1_protocol_control_pin_mismatch:{key}")
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"m0_v1_current_control_pin_mismatch:{relative}")
    if set(protocol["control_pins"]) != set(checkpoint["current_control"]):
        raise ValueError("m0_v1_current_control_key_set_mismatch")
    for relative, expected in checkpoint["review_pins"].items():
        path = root / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"m0_v1_review_pin_mismatch:{relative}")
    fit_manifest_path = root / FIT_MANIFEST
    if _sha256(fit_manifest_path) != protocol["fit_manifest_sha256"]:
        raise ValueError("m0_v1_fit_manifest_hash_mismatch")


def _skip_json_value(text: str, position: int) -> int:
    """Return the end offset of one JSON value without decoding its content."""
    length = len(text)
    while position < length and text[position].isspace():
        position += 1
    if position >= length:
        raise ValueError("m0_v1_json_value_missing")
    start = text[position]
    if start == '"':
        position += 1
        escaped = False
        while position < length:
            char = text[position]
            position += 1
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                return position
        raise ValueError("m0_v1_unterminated_json_string")
    if start in "[{":
        stack = ["]" if start == "[" else "}"]
        position += 1
        in_string = False
        escaped = False
        while position < length and stack:
            char = text[position]
            position += 1
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "[":
                stack.append("]")
            elif char == "{":
                stack.append("}")
            elif char in "]}":
                if not stack or char != stack.pop():
                    raise ValueError("m0_v1_unbalanced_json_value")
        if stack or in_string:
            raise ValueError("m0_v1_unterminated_json_container")
        return position
    while position < length and text[position] not in ",}]":
        position += 1
    return position


def _fit_target_from_json_line(
    text: str, fit_ids: set[str]
) -> tuple[str, float] | None:
    """Decode identity and target only for fit IDs; lexically skip all other values."""
    decoder = json.JSONDecoder()
    position = 0
    while position < len(text) and text[position].isspace():
        position += 1
    if position >= len(text) or text[position] != "{":
        raise ValueError("m0_v1_development_row_not_object")
    position += 1
    identifier: str | None = None
    target: float | None = None
    target_seen = False
    while position < len(text):
        while position < len(text) and (
            text[position].isspace() or text[position] == ","
        ):
            position += 1
        if position < len(text) and text[position] == "}":
            break
        key, end = decoder.raw_decode(text, position)
        if not isinstance(key, str):
            raise ValueError("m0_v1_development_row_key_not_string")
        position = end
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text) or text[position] != ":":
            raise ValueError("m0_v1_development_row_missing_colon")
        position += 1
        while position < len(text) and text[position].isspace():
            position += 1
        value_start = position
        if key == "observation_id":
            value, position = decoder.raw_decode(text, position)
            if not isinstance(value, str):
                raise ValueError("m0_v1_observation_id_not_string")
            identifier = value
        elif key == TARGET_KEY:
            target_seen = True
            if identifier is None:
                raise ValueError("m0_v1_target_precedes_observation_id")
            if identifier in fit_ids:
                value, position = decoder.raw_decode(text, position)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("m0_v1_fit_target_not_numeric")
                target = float(value)
                if not math.isfinite(target) or target <= 0:
                    raise ValueError("m0_v1_fit_target_not_positive_finite")
            else:
                position = _skip_json_value(text, position)
        else:
            position = _skip_json_value(text, position)
        if position <= value_start:
            raise ValueError("m0_v1_json_parser_no_progress")
    if identifier is None or not target_seen:
        raise ValueError("m0_v1_development_row_identity_or_target_missing")
    if identifier not in fit_ids:
        if target is not None:
            raise ValueError("m0_v1_nonfit_target_was_decoded")
        return None
    if target is None:
        raise ValueError("m0_v1_fit_target_not_found")
    return identifier, target


def _read_fit_targets(path: Path, fit_ids: set[str]) -> dict[str, float]:
    targets: dict[str, float] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            selected = _fit_target_from_json_line(line, fit_ids)
            if selected is None:
                continue
            identifier, target = selected
            if identifier in targets:
                raise ValueError("m0_v1_duplicate_fit_target_id")
            targets[identifier] = target
    if set(targets) != fit_ids:
        raise ValueError("m0_v1_fit_target_id_set_mismatch")
    return targets


def _validate_gate(
    *,
    root: Path,
    protocol_path: Path,
    preflight_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
) -> dict[str, str]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    reviewer = json.loads(reviewer_gate_path.read_text(encoding="utf-8"))
    root_gate = json.loads(root_gate_path.read_text(encoding="utf-8"))
    protocol_sha = _sha256(protocol_path)
    preflight_sha = _sha256(preflight_path)
    snapshot_path = root / protocol["source_snapshot_receipt_path"]
    snapshot_sha = _sha256(snapshot_path)
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot_files = {item["path"]: item for item in snapshot.get("files", [])}
    if (
        snapshot.get("status") != "PASS"
        or snapshot.get("protocol_sha256") != protocol_sha
        or set(snapshot_files) != set(protocol.get("source_pins", {}))
    ):
        raise ValueError("m0_v1_source_snapshot_binding_mismatch")
    for relative, expected in protocol["source_pins"].items():
        item = snapshot_files[relative]
        copy = root / item["snapshot_path"]
        if (
            item.get("sha256") != expected
            or not copy.is_file()
            or _sha256(copy) != expected
        ):
            raise ValueError(f"m0_v1_snapshot_copy_mismatch:{relative}")
    cohort_sha = protocol["cohort_manifest_sha256"]
    geo_sha = protocol["geo_parity_receipt_sha256"]
    if protocol.get("status") != "FROZEN_PRE_FIT":
        raise ValueError("m0_v1_protocol_not_frozen")
    if preflight.get("status") != "PASS_NO_FIT":
        raise ValueError("m0_v1_no_fit_preflight_not_pass")
    if (
        preflight.get("rows") != 8035
        or preflight.get("fold_count") != 5
        or preflight.get("dev_preprocessor_fit_count") != 0
        or preflight.get("dev_estimator_fit_count") != 0
        or preflight.get("prediction_or_scoring") is not False
        or preflight.get("heldout_targets_or_text_accessed") is not False
    ):
        raise ValueError("m0_v1_preflight_no_fit_contract_mismatch")
    if preflight.get("protocol_sha256") != protocol_sha:
        raise ValueError("m0_v1_preflight_protocol_mismatch")
    if preflight.get("source_snapshot_receipt_sha256") != snapshot_sha:
        raise ValueError("m0_v1_preflight_snapshot_mismatch")
    if preflight.get("cohort_manifest_sha256") != cohort_sha:
        raise ValueError("m0_v1_preflight_cohort_mismatch")
    if preflight.get("geo_parity_receipt_sha256") != geo_sha:
        raise ValueError("m0_v1_preflight_geo_parity_mismatch")
    for gate, name in ((reviewer, "reviewer"), (root_gate, "root")):
        if gate.get("status") != "PASS":
            raise ValueError(f"m0_v1_{name}_gate_not_pass")
        for key, expected in {
            "m0_protocol_sha256": protocol_sha,
            "m0_preflight_evidence_sha256": preflight_sha,
            "m0_source_snapshot_receipt_sha256": snapshot_sha,
            "cohort_manifest_sha256": cohort_sha,
            "m0_geo_parity_receipt_sha256": geo_sha,
        }.items():
            if gate.get(key) != expected:
                raise ValueError(f"m0_v1_{name}_gate_binding_mismatch:{key}")
    if root_gate.get("fit_authorization") != "AUTHORIZED_M0_FIVE_FOLD_OOF":
        raise ValueError("m0_v1_explicit_fit_authorization_missing")
    if root_gate.get("selected_treatment") != "M0":
        raise ValueError("m0_v1_treatment_not_selected_after_paired_decision")
    decision_sha = root_gate.get("paired_comparable_decision_sha256")
    if not isinstance(decision_sha, str) or len(decision_sha) != 64:
        raise ValueError("m0_v1_paired_comparable_decision_binding_missing")
    if root_gate.get("independent_reviewer_gate_sha256") != _sha256(reviewer_gate_path):
        raise ValueError("m0_v1_root_reviewer_gate_hash_mismatch")
    return {
        "protocol_sha256": protocol_sha,
        "preflight_evidence_sha256": preflight_sha,
        "source_snapshot_receipt_sha256": snapshot_sha,
        "cohort_manifest_sha256": cohort_sha,
        "geo_parity_receipt_sha256": geo_sha,
        "paired_comparable_decision_sha256": decision_sha,
        "reviewer_gate_sha256": _sha256(reviewer_gate_path),
        "root_gate_sha256": _sha256(root_gate_path),
    }


def run_candidate(
    *,
    root: Path,
    protocol_path: Path,
    preflight_path: Path,
    reviewer_gate_path: Path,
    root_gate_path: Path,
    output: Path,
    validate_only: bool = False,
) -> dict[str, Any]:
    root = root.resolve()
    protocol_path = (
        protocol_path if protocol_path.is_absolute() else root / protocol_path
    ).resolve()
    preflight_path = (
        preflight_path if preflight_path.is_absolute() else root / preflight_path
    ).resolve()
    reviewer_gate_path = (
        reviewer_gate_path
        if reviewer_gate_path.is_absolute()
        else root / reviewer_gate_path
    ).resolve()
    root_gate_path = (
        root_gate_path if root_gate_path.is_absolute() else root / root_gate_path
    ).resolve()
    output = (output if output.is_absolute() else root / output).resolve()
    if output.exists():
        raise FileExistsError("m0_v1_candidate_output_exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if output != (root / protocol["candidate_output_path"]).resolve():
        raise ValueError("m0_v1_candidate_output_path_differs_from_protocol")
    bindings = _validate_gate(
        root=root,
        protocol_path=protocol_path,
        preflight_path=preflight_path,
        reviewer_gate_path=reviewer_gate_path,
        root_gate_path=root_gate_path,
    )
    for relative, expected in protocol["source_pins"].items():
        path = root / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"m0_v1_source_pin_mismatch:{relative}")
    if protocol.get("runtime") != _versions():
        raise ValueError("m0_v1_runtime_pin_mismatch")
    if validate_only:
        return {
            "status": "FIT_GATES_VALIDATED_NO_FIT",
            "fit_authorization_bindings": bindings,
            "pipeline_fit_count": 0,
            "preprocessor_fit_count": 0,
            "prediction_or_scoring": False,
        }

    _verify_checkpoint_and_control(root, protocol)
    anchor = load_anchor(root / ANCHOR, repo_root=root)
    base_contract = feature_contract(anchor.payload)
    contract = m0_feature_contract_v1(base_contract)
    fit_manifest = json.loads((root / FIT_MANIFEST).read_text(encoding="utf-8"))
    expected_model_config = model_config(anchor.payload)
    baseline_model_params = protocol["baseline_model_params"]
    if (
        fit_manifest.get("status") != "FIVE_FOLD_OOF_FIT_COMPLETE"
        or len(fit_manifest.get("folds", [])) != 5
        or [int(item["fold_id"]) for item in fit_manifest["folds"]] != list(range(5))
        or sum(int(item["query_rows"]) for item in fit_manifest["folds"]) != 8035
        or any(
            baseline_model_params.get(key) != value
            for key, value in expected_model_config.items()
        )
        or any(
            item["model_params"] != baseline_model_params
            for item in fit_manifest["folds"]
        )
    ):
        raise ValueError("m0_v1_baseline_fold_manifest_mismatch")
    for item in fit_manifest["folds"]:
        relative = str(item["scope_state_path"])
        if (
            protocol["baseline_scope_state_pins"].get(relative)
            != item["scope_state_sha256"]
        ):
            raise ValueError(f"m0_v1_protocol_scope_pin_mismatch:{item['fold_id']}")
        if _sha256(root / CONTROL / relative) != item["scope_state_sha256"]:
            raise ValueError(f"m0_v1_scope_state_hash_mismatch:{item['fold_id']}")
    predictions: list[dict[str, Any]] = []
    folds: list[dict[str, Any]] = []
    pipeline_fit_count = 0
    preprocessor_fit_count = 0
    output.mkdir(parents=True)
    for baseline_fold in fit_manifest["folds"]:
        fold_id = int(baseline_fold["fold_id"])
        scope_path = root / CONTROL / baseline_fold["scope_state_path"]
        if _sha256(scope_path) != baseline_fold["scope_state_sha256"]:
            raise ValueError(f"m0_v1_scope_state_hash_mismatch:{fold_id}")
        state = joblib.load(scope_path)
        fit_ids = [str(value) for value in state["fit_observation_ids"]]
        query_ids = [str(value) for value in state["query_observation_ids"]]
        fit_raw34 = np.asarray(state["fit_raw_matrix"], dtype=object)
        query_raw34 = np.asarray(state["query_raw_matrix"], dtype=object)
        fit_raw30 = select_m0_raw_matrix_v1(fit_raw34, base_contract)
        query_raw30 = select_m0_raw_matrix_v1(query_raw34, base_contract)
        targets = _read_fit_targets(
            root / COHORT / "development_rows.jsonl", set(fit_ids)
        )
        fit_target = np.asarray(
            [targets[identifier] for identifier in fit_ids], dtype=float
        )
        pipeline = build_historical_pipeline(contract, anchor.payload)
        pipeline.fit(fit_raw30, np.log(fit_target))
        pipeline_fit_count += 1
        preprocessor_fit_count += 1
        prediction = np.exp(pipeline.predict(query_raw30))
        if not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError(f"m0_v1_prediction_not_positive_finite:{fold_id}")
        pipeline_path = output / f"fold_{fold_id}_pipeline.joblib"
        joblib.dump(pipeline, pipeline_path)
        replay = joblib.load(pipeline_path)
        replay_prediction = np.exp(replay.predict(query_raw30))
        if not np.array_equal(prediction, replay_prediction):
            raise ValueError(f"m0_v1_serialized_pipeline_replay_mismatch:{fold_id}")
        predictions.extend(
            {
                "observation_id": identifier,
                "fold_id": fold_id,
                "prediction_price_vnd": float(value),
            }
            for identifier, value in zip(query_ids, prediction, strict=True)
        )
        folds.append(
            {
                "fold_id": fold_id,
                "fit_rows": len(fit_ids),
                "query_rows": len(query_ids),
                "fit_ids_sha256": _json_sha256(sorted(fit_ids)),
                "query_ids_sha256": _json_sha256(sorted(query_ids)),
                "fit_raw30_matrix_sha256": historical_matrix_hash(fit_raw30),
                "query_raw30_matrix_sha256": historical_matrix_hash(query_raw30),
                "encoded_feature_names_sha256": hashlib.sha256(
                    "\n".join(
                        str(name)
                        for name in replay.named_steps[
                            "preprocess"
                        ].get_feature_names_out()
                    ).encode("utf-8")
                ).hexdigest(),
                "encoded_feature_width": int(
                    replay.named_steps["preprocess"].transform(query_raw30).shape[1]
                ),
                "pipeline_path": pipeline_path.name,
                "pipeline_sha256": _sha256(pipeline_path),
                "prediction_replay_exact": True,
                "fit_targets_decoded": len(targets),
                "query_targets_decoded": 0,
            }
        )
    if pipeline_fit_count != 5 or preprocessor_fit_count != 5:
        raise ValueError("m0_v1_expected_five_pipeline_fits")
    if (
        len(predictions) != 8035
        or len({item["observation_id"] for item in predictions}) != 8035
    ):
        raise ValueError("m0_v1_oof_prediction_coverage_mismatch")
    prediction_path = output / "oof_predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in predictions:
            stream.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
    manifest = {
        "schema_version": "avm.round2-extension.m0-noref-fit-manifest.v1",
        "status": "FIVE_FOLD_OOF_FIT_COMPLETE",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "fit_authorization_bindings": bindings,
        "runtime": _versions(),
        "cohort_rows": 8035,
        "fold_count": len(folds),
        "raw_feature_count": 30,
        "folds": folds,
        "pipeline_fit_count": pipeline_fit_count,
        "preprocessor_fit_count": preprocessor_fit_count,
        "prediction_rows": len(predictions),
        "prediction_path": prediction_path.name,
        "prediction_sha256": _sha256(prediction_path),
        "heldout_targets_or_text_accessed": False,
        "query_targets_decoded": 0,
        "metrics_or_scoring_computed": False,
    }
    manifest_path = output / "fit_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--reviewer-gate", type=Path, required=True)
    parser.add_argument("--root-gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Validate exact fit gates and source pins without fitting or writing "
            "candidate output."
        ),
    )
    args = parser.parse_args()
    run_candidate(
        root=args.root,
        protocol_path=args.protocol,
        preflight_path=args.preflight,
        reviewer_gate_path=args.reviewer_gate,
        root_gate_path=args.root_gate,
        output=args.output,
        validate_only=args.validate_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
