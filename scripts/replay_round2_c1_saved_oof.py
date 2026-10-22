"""Replay frozen C1 and T00 fold states without fitting estimators."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from avm.modeling.historical_t00 import historical_matrix_hash

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(
    "reports/avm/autonomous_research_round2/run_20261012/branch_C/c1_relative_donor_iqr"
)
ATTEMPT = BASE / "candidate_attempt_001"
MANIFEST = ATTEMPT / "manifest.json"
T00_STATES = Path(
    "reports/avm/phase2_research_basis/run_20261011/oof/fold_states.joblib"
)
CONTROL_OOF = Path(
    "reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl"
)
CONTROL_AUDIT = Path(
    "reports/avm/phase2_research_basis/run_20261011/oof/fold_audit.json"
)
OUTPUT = BASE / "replay_attempt_001" / "saved_state_replay.json"


def sha(path: Path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    manifest = read_json(MANIFEST)
    if (
        sha(MANIFEST)
        != "ca2d11d7912fdd8712418a3b12c7239fb354bf4e2c1a438db28686933c686303"
    ):
        raise ValueError("c1_manifest_sha_mismatch")
    if sha(ATTEMPT / "candidate_fold_states.joblib") != manifest["fold_states_sha256"]:
        raise ValueError("c1_candidate_states_sha_mismatch")
    if (
        sha(T00_STATES)
        != "4c1ddd89d492aa2f31f831f800b73f9e8e1d27e3da0a159e58c5d2eb261091ee"
    ):
        raise ValueError("t00_fold_states_sha_mismatch")
    if sha(CONTROL_OOF) != manifest["control_oof_sha256"]:
        raise ValueError("t00_oof_sha_mismatch")

    candidate_states = joblib.load(ROOT / ATTEMPT / "candidate_fold_states.joblib")
    control_states = joblib.load(ROOT / T00_STATES)
    control_audit = read_json(CONTROL_AUDIT)
    candidate_oof = {
        str(row["observation_id"]): row
        for row in read_jsonl(ATTEMPT / "candidate_oof_predictions.jsonl")
    }
    control_oof = {str(row["observation_id"]): row for row in read_jsonl(CONTROL_OOF)}
    if len(candidate_oof) != 4072 or candidate_oof.keys() != control_oof.keys():
        raise ValueError("c1_replay_oof_id_mismatch")

    deltas_candidate: list[float] = []
    deltas_control: list[float] = []
    folds = []
    for fold in range(5):
        key = str(fold)
        cand = candidate_states[key]
        ctrl = control_states[key]
        cand_raw = np.asarray(cand["query_raw_matrix"], dtype=object)
        ctrl_raw = np.asarray(ctrl["query_raw_matrix"], dtype=object)
        if historical_matrix_hash(cand_raw) != cand["query_raw_matrix_sha256"]:
            raise ValueError(f"c1_query_raw_hash_mismatch:{fold}")
        expected_control_hash = control_audit["folds"][fold]["query_raw_matrix_sha256"]
        if historical_matrix_hash(ctrl_raw) != expected_control_hash:
            raise ValueError(f"t00_query_raw_hash_mismatch:{fold}")
        ids = list(map(str, cand["query_ids"]))
        if ids != list(map(str, ctrl["query_ids"])):
            raise ValueError(f"c1_t00_fold_ids_mismatch:{fold}")
        candidate_log = cand["pipeline"].predict(cand_raw)
        control_log = ctrl["pipeline"].predict(ctrl_raw)
        with np.errstate(over="ignore", invalid="ignore"):
            candidate_vnd = np.exp(candidate_log)
            control_vnd = np.exp(control_log)
        if not np.isfinite(candidate_vnd).all() or not np.isfinite(control_vnd).all():
            raise ValueError(f"c1_replay_nonfinite_prediction:{fold}")
        for oid, cand_vnd, ctrl_vnd in zip(
            ids, candidate_vnd, control_vnd, strict=True
        ):
            deltas_candidate.append(
                float(cand_vnd) - float(candidate_oof[oid]["prediction_vnd"])
            )
            deltas_control.append(
                float(ctrl_vnd) - float(control_oof[oid]["prediction_vnd"])
            )
        folds.append(
            {
                "fold": fold,
                "rows": len(ids),
                "candidate_raw_width": int(cand_raw.shape[1]),
                "control_raw_width": int(ctrl_raw.shape[1]),
                "candidate_query_raw_sha256": cand["query_raw_matrix_sha256"],
                "control_query_raw_sha256": expected_control_hash,
                "candidate_base_encoded_projection_fit_sha256": read_json(
                    ATTEMPT / "fold_audit.json"
                )["folds"][fold]["base_encoded_projection_fit_sha256"],
                "candidate_base_encoded_projection_query_sha256": read_json(
                    ATTEMPT / "fold_audit.json"
                )["folds"][fold]["base_encoded_projection_query_sha256"],
            }
        )

    result = {
        "schema_version": "avm.r2-c1-saved-state-replay.v1",
        "status": "SAVED_STATE_REPLAY_COMPLETE",
        "candidate_manifest_sha256": sha(MANIFEST),
        "candidate_oof_sha256": sha(ATTEMPT / "candidate_oof_predictions.jsonl"),
        "candidate_states_sha256": sha(ATTEMPT / "candidate_fold_states.joblib"),
        "control_oof_sha256": sha(CONTROL_OOF),
        "control_states_sha256": sha(T00_STATES),
        "estimator_fit_count": 0,
        "preprocessor_fit_count": 0,
        "prediction_rows": len(deltas_candidate),
        "candidate_exact_match": all(value == 0 for value in deltas_candidate),
        "candidate_max_absolute_delta_vnd": max(map(abs, deltas_candidate)),
        "control_exact_match": all(value == 0 for value in deltas_control),
        "control_max_absolute_delta_vnd": max(map(abs, deltas_control)),
        "folds": folds,
        "validation_or_test_targets_opened": False,
    }
    if not result["candidate_exact_match"] or not result["control_exact_match"]:
        raise ValueError("saved_state_replay_prediction_mismatch")
    destination = ROOT / OUTPUT
    destination.parent.mkdir(parents=True, exist_ok=False)
    destination.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
