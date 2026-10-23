"""Replay the frozen ExtraTrees/U1 pipeline on a fresh identity-disjoint split."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.run_apartment_pipeline_update import contract, lines, read, sha, write
from scripts.run_final_4model_round import (
    _assert_no_identity_overlap,
    _build_outer_query_matrices,
    _build_training_matrices,
    _historical_replay_geo_row,
    _identity_components,
)
from scripts.run_ppsqm_feature_models import dual_metrics, fit_predictor, inputs

OLD_RELATIVE = Path(
    "reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001"
)
STUDY_RELATIVE = Path("reports/avm/ppsqm_feature_study/run_20261019_001")
ARM = "U1_rooms_attributes"
FAMILY = "ExtraTreesRegressor"


def historical_labels(records, expected_ids):
    labels = {}
    for row in records:
        if row["version"] != "V2":
            continue
        oid, value = str(row["observation_id"]), float(row["target_vnd"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Historical targets must be positive and finite")
        if oid in labels and labels[oid] != value:
            raise ValueError("Conflicting historical target copies")
        labels[oid] = value
    if set(labels) != set(expected_ids):
        raise ValueError("Historical target coverage differs from query IDs")
    return labels


def load_historical_cohort(data_root: Path):
    old = data_root / OLD_RELATIVE
    study = data_root / STUDY_RELATIVE
    train = lines(old / "DEV_A/development_rows.jsonl")
    query = lines(old / "HISTORICAL_TEST/targetfree_inference_rows.jsonl")
    label_path = (
        old
        / "closeout_v2/sol_review/replay_geo_repair_v1/corrected_scored_predictions.jsonl"
    )
    labels = historical_labels(
        lines(label_path), [str(row["observation_id"]) for row in query]
    )
    test = [
        {
            **_historical_replay_geo_row(row),
            "asking_price_vnd": labels[row["observation_id"]],
        }
        for row in query
    ]
    rows = sorted(train + test, key=lambda row: str(row["observation_id"]))
    if len(rows) != 9071 or len({row["observation_id"] for row in rows}) != len(rows):
        raise ValueError(
            "Historical cohort must contain exactly 9071 unique observations"
        )
    prepared_path = (
        data_root
        / "reports/avm/apartment_pipeline_update/run_20261019_002/prepared.joblib"
    )
    prepared = joblib.load(prepared_path)
    covariates = pd.DataFrame.from_dict(prepared["normalized"], orient="index")
    covariates.index.name = "observation_id"
    frozen = read(study / "MODEL_CONFIGURATION_FROZEN.json")
    if frozen["arm"] != ARM or frozen["primary"] != FAMILY:
        raise ValueError("Historical model configuration differs from ExtraTrees/U1")
    sources = {
        str(path.relative_to(data_root)): sha(path)
        for path in (
            old / "DEV_A/development_rows.jsonl",
            old / "HISTORICAL_TEST/targetfree_inference_rows.jsonl",
            label_path,
            prepared_path,
            study / "MODEL_CONFIGURATION_FROZEN.json",
        )
    }
    return rows, covariates, frozen["configs"][FAMILY], sources


def freeze_manifest(rows, *, mode, timestamps=None, seed=42):
    ids = [str(row["observation_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Observation IDs must be unique")
    components = _identity_components(rows)
    members = {}
    for oid in ids:
        members.setdefault(components[oid], []).append(oid)
    if mode == "temporal":
        if timestamps is None or not set(ids) <= set(timestamps):
            raise ValueError("All historical observations require timestamp evidence")
        parsed = {oid: datetime.fromisoformat(timestamps[oid]) for oid in ids}
        if any(value.utcoffset() is None for value in parsed.values()):
            raise ValueError("Timestamp evidence must be timezone-aware")
        ordered = sorted(ids, key=lambda oid: (parsed[oid], oid))
        validation_start = parsed[ordered[int(len(ids) * 0.7)]]
        test_start = parsed[ordered[int(len(ids) * 0.85)]]
        if validation_start >= test_start:
            raise ValueError("Temporal partitions require distinct boundaries")
        raw = {
            "train": [oid for oid in ordered if parsed[oid] < validation_start],
            "validation": [
                oid for oid in ordered if validation_start <= parsed[oid] < test_start
            ],
            "test": [oid for oid in ordered if parsed[oid] >= test_start],
        }
        test_groups = {components[oid] for oid in raw["test"]}
        validation = [
            oid for oid in raw["validation"] if components[oid] not in test_groups
        ]
        later = test_groups | {components[oid] for oid in validation}
        partitions = {
            "train": [oid for oid in raw["train"] if components[oid] not in later],
            "validation": validation,
            "test": raw["test"],
        }
        details = {
            "validation_start": validation_start.isoformat(),
            "test_start": test_start.isoformat(),
            "purged_train": len(raw["train"]) - len(partitions["train"]),
            "purged_validation": len(raw["validation"]) - len(validation),
        }
    elif mode == "grouped":
        groups = sorted(members)
        np.random.default_rng(seed).shuffle(groups)
        partitions = {"train": [], "validation": [], "test": []}
        targets = {"train": 0.7, "validation": 0.15, "test": 0.15}
        for group in groups:
            part = max(
                partitions,
                key=lambda name: targets[name] * len(ids) - len(partitions[name]),
            )
            partitions[part].extend(members[group])
        details = {"seed": seed, "temporal_claim": False}
    else:
        raise ValueError("Unknown split mode")
    if any(not values for values in partitions.values()):
        raise ValueError("Split has an empty partition")
    return {
        "schema": "u1-frozen-split-v1",
        "mode": mode,
        "requested_shares": [0.7, 0.15, 0.15],
        "partitions": {key: sorted(value) for key, value in partitions.items()},
        **details,
    }


def run(data_root: Path, output: Path, mode: str, timestamp_map: Path | None):
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    rows, covariates, config, source_hashes = load_historical_cohort(data_root)
    timestamps = read(timestamp_map) if timestamp_map else None
    manifest = freeze_manifest(rows, mode=mode, timestamps=timestamps)
    manifest["source_sha256"] = source_hashes
    manifest["timestamp_map_sha256"] = sha(timestamp_map) if timestamp_map else None
    manifest["model"] = {
        "family": FAMILY,
        "arm": ARM,
        "params": config["params"],
        "seed": 42,
    }
    output.mkdir(parents=True)
    write(output / "split_manifest.json", manifest)
    byid = {str(row["observation_id"]): row for row in rows}
    partitions = {
        name: [byid[oid] for oid in ids] for name, ids in manifest["partitions"].items()
    }
    for first, second in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        _assert_no_identity_overlap(
            partitions[first], partitions[second], f"{first}_{second}"
        )
    c = contract()
    audits = {}

    def fit_and_score(fit_rows, query_rows, phase):
        fit_rows = sorted(fit_rows, key=lambda row: str(row["observation_id"]))
        fit_matrix, _, fit_audit = _build_training_matrices(
            fit_rows, c, include_profile=False, audit_path=None
        )
        query_matrix, _, query_audit = _build_outer_query_matrices(
            fit_rows,
            query_rows,
            c,
            include_profile=False,
            outer_fold=-1,
            audit_path=None,
        )
        fit_ids = [row["observation_id"] for row in fit_rows]
        query_ids = [row["observation_id"] for row in query_rows]
        model = fit_predictor(
            FAMILY,
            config,
            c,
            ARM,
            42,
            inputs(fit_matrix, fit_ids, c, ARM, covariates),
            fit_rows,
        )
        prediction = model.predict(inputs(query_matrix, query_ids, c, ARM, covariates))
        truth = np.array([row["asking_price_vnd"] for row in query_rows])
        area = np.array([row["area_m2"] for row in query_rows])
        audits[phase] = {"fit": fit_audit, "query": query_audit}
        pd.DataFrame(
            {
                "observation_id": query_ids,
                "prediction_ppsqm_vnd": prediction,
                "prediction_total_vnd": prediction * area,
                "target_total_vnd": truth,
            }
        ).to_csv(output / f"{phase}_predictions.csv", index=False)
        return dual_metrics(truth, area, prediction)

    validation = fit_and_score(
        partitions["train"], partitions["validation"], "validation"
    )
    write(output / "validation_metrics.json", validation)
    test = fit_and_score(
        partitions["train"] + partitions["validation"], partitions["test"], "test"
    )
    result = {
        "pipeline": "ExtraTrees/U1",
        "logical_features": 39,
        "target": "ln(VND/m2)",
        "config": manifest["model"],
        "split_sizes": {key: len(value) for key, value in partitions.items()},
        "manifest_sha256": sha(output / "split_manifest.json"),
        "validation": validation,
        "test": test,
        "test_evaluations": 1,
        "audits": audits,
    }
    write(output / "result.json", result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "audits"}, indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split-mode", choices=("temporal", "grouped"), required=True)
    parser.add_argument("--timestamp-map", type=Path)
    args = parser.parse_args()
    run(args.data_root, args.output, args.split_mode, args.timestamp_map)


if __name__ == "__main__":
    main()
