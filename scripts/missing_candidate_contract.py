"""TASK 05b: strict JSON and same-contract missing-strategy comparison."""

# Contract paths and field names are intentionally kept verbatim.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.missing_candidate import (  # noqa: E402
    BASE_NUMERIC_FIELDS,
    EXTERNAL_UNAVAILABLE_GEO_FIELDS,
    LIGHTGBM_LOG_CONFIG,
    FoldPreprocessor,
    _group_key,
    load_joined_data,
    regression_metrics,
    run_experiment,
    sha256_file,
    sha256_json,
)

TASK_ID = "TASK_05b_contract"
RUN_ID = "run_20261008T220000Z"
SOURCE_RUN = Path(
    "reports/avm/coordination_v115/luna_delivery/TASK_05_missing/run_20261008T183000Z"
)
EXPECTED_SOURCE_MANIFEST_SHA = (
    "625350af1f872f626f480edbe52760a3ce1547a3318e1656c6f51fd65aa7341a"
)
EXPECTED_FOLD_MANIFEST_SHA = (
    "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
)
REVIEW_PATH = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_review/review.json"
)
RESEARCH_NOTES_PATH = Path(
    "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json"
)

DEFAULTS = {
    "candidate": "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json",
    "candidate_manifest": "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/manifest.json",
    "core": "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/modeling_view.json",
    "cohort": "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json",
    "geo": "reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z/geo34_feature_overlay.json",
    "geo_modeling": "data/processed/national_geo/4cf6141f2206-vietnam-260916-geo-v4/modeling_dataset.json",
    "geo_report": "data/processed/national_geo/4cf6141f2206-vietnam-260916-geo-v4/report.json",
    "admin": "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/administrative_feature_overlay.json",
    "adapted": "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json",
    "baseline_manifest": "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/final_run_manifest.json",
    "baseline_lock": "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/selection_lock.json",
    "admin_legacy": "reports/avm/coordination_v115/admin_location_review/20261006T120217Z",
    "admin_temporal": "reference/administrative/temporal_v2",
    "pinned_inputs": "reports/avm/coordination_v115/p0_readiness/run_20261007T083000Z/pinned_inputs_complete.json",
    "input_export_map": "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json",
}

EXPECTED_HASHES = {
    "candidate": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "core": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
}


def _write_json(path: Path, payload: Any) -> None:
    text = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    path.write_text(text + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _strict_float(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _sanitize_legacy(value: Any, *, path: tuple[str, ...] = ()) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Unexpected non-finite value outside bounds: {path}")
        return value
    if isinstance(value, list):
        return [_sanitize_legacy(item, path=path + (str(index),)) for index, item in enumerate(value)]
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for key, item in value.items():
            if key == "bounds" and isinstance(item, dict):
                output[key] = _sanitize_bounds(item)
            else:
                output[key] = _sanitize_legacy(item, path=path + (key,))
        return output
    return value


def _sanitize_bounds(bounds: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, pair in bounds.items():
        if isinstance(pair, dict):
            lower = pair.get("lower")
            upper = pair.get("upper")
        else:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"Unexpected bound schema for {name}")
            lower, upper = pair
        lower_unbounded = not math.isfinite(float(lower))
        upper_unbounded = not math.isfinite(float(upper))
        if lower_unbounded and upper_unbounded:
            status = "both_unbounded"
        elif lower_unbounded:
            status = "lower_unbounded"
        elif upper_unbounded:
            status = "upper_unbounded"
        else:
            status = "bounded"
        output[name] = {
            "lower": None if lower_unbounded else float(lower),
            "upper": None if upper_unbounded else float(upper),
            "bound_is_unbounded": {
                "lower": lower_unbounded,
                "upper": upper_unbounded,
            },
            "status": status,
        }
    return output


def _strict_load(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-strict JSON constant {value} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def _reviewed_output_hashes(review: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for label, relative_dir in review["runs"].items():
        directory = ROOT / relative_dir
        manifest_path = directory / "manifest.json"
        manifest_hash = sha256_file(manifest_path)
        expected_manifest = review["output_hash_validation"][label]["manifest_sha256"]
        if manifest_hash != expected_manifest:
            raise RuntimeError(f"Reviewed manifest hash mismatch: {label}")
        manifest = _strict_load(manifest_path)
        outputs = manifest.get("outputs", {})
        if isinstance(outputs, dict):
            entries = [(name, expected) for name, expected in outputs.items()]
        else:
            entries = [(Path(item["path"]).name, item["sha256"]) for item in outputs]
        failures = []
        for name, expected in entries:
            path = directory / name
            if not path.exists():
                failures.append({"path": str(path), "error": "missing"})
                continue
            actual = sha256_file(path)
            if actual != expected:
                failures.append({"path": str(path), "expected": expected, "actual": actual})
        if failures:
            raise RuntimeError(f"Reviewed output hash failures: {label}: {failures[:2]}")
        result[label] = {
            "directory": str(directory),
            "manifest_sha256": manifest_hash,
            "output_count": len(entries),
            "failures": [],
        }
    return result


def _verify_inputs(args: argparse.Namespace, review: dict[str, Any]) -> dict[str, Any]:
    paths = {
        "candidate": args.candidate,
        "candidate_manifest": args.candidate_manifest,
        "core": args.core,
        "cohort": args.cohort,
        "geo": args.geo,
        "geo_modeling": args.geo_modeling,
        "geo_report": args.geo_report,
        "admin": args.admin,
        "adapted": args.adapted,
        "baseline_manifest": args.baseline_manifest,
        "baseline_lock": args.baseline_lock,
        "pinned_inputs": args.pinned_inputs,
        "input_export_map": args.input_export_map,
        "review": args.review,
        "research_notes": args.research_notes,
    }
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    for name, expected in EXPECTED_HASHES.items():
        if hashes[name] != expected:
            raise RuntimeError(f"Pinned hash mismatch: {name}")
    export_map = _strict_load(args.input_export_map)
    selected_keys = [
        "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/project_candidates_frozen.json",
        "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/quality_listing.json",
        "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/quality_observation.json",
    ]
    export_checks = []
    for key in selected_keys:
        entry = export_map["exports"][key]
        path = ROOT / entry["export_path"]
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise RuntimeError(f"Pinned export hash mismatch: {key}")
        export_checks.append({"key": key, "path": entry["export_path"], "sha256": actual})
    reviewed = _reviewed_output_hashes(review)
    return {
        "sha256": hashes,
        "expected_sha256": EXPECTED_HASHES,
        "pinned_export_checks": export_checks,
        "reviewed_runs": reviewed,
        "review_sha256": hashes["review"],
        "research_notes_sha256": hashes["research_notes"],
        "directories_exist": {
            "admin_legacy": args.admin_legacy.is_dir(),
            "admin_temporal": args.admin_temporal.is_dir(),
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    for name, default in DEFAULTS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, default=Path(default))
    parser.add_argument("--review", type=Path, default=REVIEW_PATH)
    parser.add_argument("--research-notes", type=Path, default=RESEARCH_NOTES_PATH)
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _load_source(source_run: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_path = source_run / "manifest.json"
    if sha256_file(manifest_path) != EXPECTED_SOURCE_MANIFEST_SHA:
        raise RuntimeError("Source TASK 05 manifest hash changed")
    manifest = _strict_load(manifest_path)
    for name, expected in manifest["outputs"].items():
        if sha256_file(source_run / name) != expected:
            raise RuntimeError(f"Source TASK 05 output changed: {name}")
    registry = json.loads((source_run / "strategy_registry.json").read_text(encoding="utf-8"))
    oof = _strict_load(source_run / "train_oof_predictions.json")["rows"]
    validation = _strict_load(source_run / "validation_predictions.json")["rows"]
    return registry, oof, validation


def _find_experiment(registry: dict[str, Any], strategy: str, bundle: str) -> dict[str, Any]:
    for experiment in registry["experiments"]:
        if experiment["strategy"] == strategy and experiment["bundle"] == bundle:
            return experiment
    raise KeyError((strategy, bundle))


def _annotate(rows: list[dict[str, Any]], experiment_id: str, variant: str) -> list[dict[str, Any]]:
    return [
        {
            **row,
            "experiment_id": experiment_id,
            "contract_variant": variant,
        }
        for row in rows
    ]


def _row_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return regression_metrics(
        [row["target_asking_price_vnd"] for row in rows],
        [row["prediction_asking_price_vnd"] for row in rows],
    )


def _prediction_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        if row["observation_id"] in result:
            raise ValueError(f"Duplicate prediction ID: {row['observation_id']}")
        result[row["observation_id"]] = row
    return result


def _support_label(preprocessor: FoldPreprocessor, row: dict[str, Any]) -> dict[str, Any]:
    for level in ("project", "current_ward", "legacy_district", "city"):
        key = _group_key(row, level)
        per_field = preprocessor.hierarchy_stats.get(level, {}).get(key)
        if per_field:
            support = max(value[1] for value in per_field.values())
            return {"level": level, "support_unique_clusters": support}
    return {"level": "global", "support_unique_clusters": 0}


def _build_support_labels(data: Any, fold_manifest: dict[str, Any], bundle: str) -> dict[str, dict[str, Any]]:
    rows_by_id = {row["observation_id"]: row for row in data.rows}
    numeric_fields = data.numeric_by_bundle[bundle]
    labels: dict[str, dict[str, Any]] = {}
    for fold in fold_manifest["folds"]:
        fit_rows = [rows_by_id[item] for item in fold["fit_ids"]]
        oof_rows = [rows_by_id[item] for item in fold["oof_ids"]]
        preprocessor = FoldPreprocessor(
            "M2", numeric_fields, seed=42, include_reason_status=True
        ).fit(fit_rows)
        for row in oof_rows:
            labels[row["observation_id"]] = _support_label(preprocessor, row)
    full = FoldPreprocessor(
        "M2", numeric_fields, seed=42, include_reason_status=True
    ).fit(data.rows_for_ids(data.train_ids))
    for row in data.rows_for_ids(data.validation_ids):
        labels[row["observation_id"]] = _support_label(full, row)
    return labels


def _cluster_bootstrap_delta(
    rows: list[dict[str, Any]],
    m1: list[dict[str, Any]],
    m2: list[dict[str, Any]],
    seed: int = 42,
    iterations: int = 200,
) -> dict[str, Any]:
    m1_by_id = _prediction_map(m1)
    m2_by_id = _prediction_map(m2)
    ids = [row["observation_id"] for row in rows]
    if set(ids) != set(m1_by_id) or set(ids) != set(m2_by_id):
        raise ValueError("M1/M2 prediction IDs do not match slice rows")
    clusters = sorted({str(row["property_cluster_id"]) for row in rows})
    by_cluster: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_cluster[str(row["property_cluster_id"])].append(index)
    target = np.asarray([m1_by_id[item]["target_asking_price_vnd"] for item in ids])
    p1 = np.asarray([m1_by_id[item]["prediction_asking_price_vnd"] for item in ids])
    p2 = np.asarray([m2_by_id[item]["prediction_asking_price_vnd"] for item in ids])
    metrics = ("mape_pct", "mae_vnd", "p90_ape_pct", "p95_ape_pct", "p99_ape_pct")
    samples = {name: [] for name in metrics}
    rng = np.random.default_rng(seed)
    for _ in range(iterations):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = [index for cluster in sampled for index in by_cluster[cluster]]
        first = regression_metrics(target[indices], p1[indices])
        second = regression_metrics(target[indices], p2[indices])
        for name in metrics:
            samples[name].append(second[name] - first[name])
    first_point = regression_metrics(target, p1)
    second_point = regression_metrics(target, p2)
    return {
        "N": len(ids),
        "clusters": len(clusters),
        "iterations": iterations,
        "seed": seed,
        "M1_point": first_point,
        "M2_point": second_point,
        "delta_M2_minus_M1": {
            name: {
                "mean": float(np.mean(values)),
                "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
            }
            for name, values in samples.items()
        },
    }


def _slice_bootstrap(
    data: Any,
    m1: list[dict[str, Any]],
    m2: list[dict[str, Any]],
    split: str,
    bundle: str,
    support_labels: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = data.rows_for_ids(data.train_ids if split == "train_oof" else data.validation_ids)
    by_id = {row["observation_id"]: row for row in rows}
    m1_by_id = _prediction_map(m1)
    groupings: dict[str, dict[str, list[str]]] = {"all": {"all": list(by_id)}}
    geo_groups: dict[str, list[str]] = defaultdict(list)
    city_groups: dict[str, list[str]] = defaultdict(list)
    support_groups: dict[str, list[str]] = defaultdict(list)
    for observation_id, row in by_id.items():
        geo_groups["geo_present" if row.get("strict_listing_geo") else "geo_missing"].append(observation_id)
        city_groups[str(row.get("city") or "UNKNOWN")].append(observation_id)
        support_groups[support_labels[observation_id]["level"]].append(observation_id)
    groupings["geo_status"] = dict(geo_groups)
    groupings["city"] = dict(city_groups)
    groupings["support"] = dict(support_groups)
    output = []
    for slice_type, groups in groupings.items():
        for slice_name, ids in sorted(groups.items()):
            rows_slice = [by_id[item] for item in ids]
            m1_slice = [m1_by_id[item] for item in ids]
            m2_by_id = _prediction_map(m2)
            m2_slice = [m2_by_id[item] for item in ids]
            metrics = _cluster_bootstrap_delta(rows_slice, m1_slice, m2_slice)
            output.append(
                {
                    "split": split,
                    "bundle": bundle,
                    "slice_type": slice_type,
                    "slice_name": slice_name,
                    **metrics,
                }
            )
    return output


def _effect_row(
    name: str,
    split: str,
    bundle: str,
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
) -> dict[str, Any]:
    first_map = _prediction_map(first)
    second_map = _prediction_map(second)
    if set(first_map) != set(second_map):
        raise ValueError(f"Effect ID mismatch: {name}")
    first_metrics = _row_metrics(first)
    second_metrics = _row_metrics(second)
    return {
        "effect": name,
        "split": split,
        "bundle": bundle,
        "first_metrics": first_metrics,
        "second_metrics": second_metrics,
        "delta_second_minus_first": {
            key: second_metrics[key] - first_metrics[key]
            for key in ("mape_pct", "mae_vnd", "p90_ape_pct", "p95_ape_pct", "p99_ape_pct")
        },
    }


def main() -> int:
    args = _parser().parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    started = datetime.now(UTC).isoformat()
    review = _strict_load(args.review)
    input_validation = _verify_inputs(args, review)
    source_registry, source_oof, source_validation = _load_source(args.source_run)
    data = load_joined_data(
        candidate_path=args.candidate,
        core_view_path=args.core,
        cohort_path=args.cohort,
        geo_overlay_path=args.geo,
        admin_overlay_path=args.admin,
    )
    fold_manifest = _strict_load(args.source_run / "fold_manifest.json")
    if sha256_file(args.source_run / "fold_manifest.json") != EXPECTED_FOLD_MANIFEST_SHA:
        raise RuntimeError("Shared fold manifest hash mismatch")
    write_json = _write_json
    write_json(output_dir / "fold_manifest.json", fold_manifest)

    new_results = {}
    for bundle in ("baseline", "geo34"):
        new_results[("M0_common", bundle)] = run_experiment(
            strategy="M0",
            bundle=bundle,
            data=data,
            fold_manifest=fold_manifest,
            seed=args.seed,
            include_reason_status=True,
            experiment_id_suffix="__common_contract",
        )
        new_results[("M1_flag_only", bundle)] = run_experiment(
            strategy="M1",
            bundle=bundle,
            data=data,
            fold_manifest=fold_manifest,
            seed=args.seed,
            include_reason_status=False,
            experiment_id_suffix="__flag_only_control",
        )

    prediction_sets: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    for bundle in ("baseline", "geo34"):
        m0_old = [row for row in source_oof if row["strategy"] == "M0" and row["bundle"] == bundle]
        m1_old = [row for row in source_oof if row["strategy"] == "M1" and row["bundle"] == bundle]
        m2_old = [row for row in source_oof if row["strategy"] == "M2" and row["bundle"] == bundle]
        v0_old = [row for row in source_validation if row["strategy"] == "M0" and row["bundle"] == bundle]
        v1_old = [row for row in source_validation if row["strategy"] == "M1" and row["bundle"] == bundle]
        v2_old = [row for row in source_validation if row["strategy"] == "M2" and row["bundle"] == bundle]
        common = new_results[("M0_common", bundle)]
        flag_only = new_results[("M1_flag_only", bundle)]
        prediction_sets[bundle] = {
            "M0_common": {
                "train_oof": _annotate(common.oof_predictions, f"M0_common__{bundle}", "same_contract"),
                "validation": _annotate(common.validation_predictions, f"M0_common__{bundle}", "same_contract"),
            },
            "M1_common": {
                "train_oof": _annotate(m1_old, f"M1_common__{bundle}", "same_contract"),
                "validation": _annotate(v1_old, f"M1_common__{bundle}", "same_contract"),
            },
            "M2_common": {
                "train_oof": _annotate(m2_old, f"M2_common__{bundle}", "same_contract"),
                "validation": _annotate(v2_old, f"M2_common__{bundle}", "same_contract"),
            },
            "M0_flag_only": {
                "train_oof": _annotate(m0_old, f"M0_flag_only__{bundle}", "metadata_control"),
                "validation": _annotate(v0_old, f"M0_flag_only__{bundle}", "metadata_control"),
            },
            "M1_flag_only": {
                "train_oof": _annotate(flag_only.oof_predictions, f"M1_flag_only__{bundle}", "metadata_control"),
                "validation": _annotate(flag_only.validation_predictions, f"M1_flag_only__{bundle}", "metadata_control"),
            },
        }

    feature_contracts = {}
    for bundle in ("baseline", "geo34"):
        m1_source = _find_experiment(source_registry, "M1", bundle)
        m2_source = _find_experiment(source_registry, "M2", bundle)
        m0_common = new_results[("M0_common", bundle)].registry
        if m0_common["feature_names"] != m1_source["feature_names"]:
            raise RuntimeError(f"Same-contract M0/M1 feature list mismatch: {bundle}")
        if m1_source["feature_names"] != m2_source["feature_names"]:
            raise RuntimeError(f"Same-contract M1/M2 feature list mismatch: {bundle}")
        feature_contracts[bundle] = {
            "raw_numeric_fields": list(data.numeric_by_bundle[bundle]),
            "raw_categorical_fields": ["city", "district"],
            "encoded_feature_count": len(m0_common["feature_names"]),
            "encoded_feature_names": m0_common["feature_names"],
            "encoded_feature_names_sha256": sha256_json(m0_common["feature_names"]),
            "same_contract_strategies": ["M0_common", "M1_common", "M2_common"],
            "old_m0_flag_only_feature_count": len(_find_experiment(source_registry, "M0", bundle)["feature_names"]),
            "old_m0_is_not_comparable_to_same_contract": True,
        }

    missing_flag_fields = [
        f"{field}__missing" for field in data.numeric_by_bundle["geo34"]
    ]
    reason_status_fields = [
        f"{field}__missing_reason" for field in data.numeric_by_bundle["geo34"]
    ] + [f"{field}__status" for field in data.numeric_by_bundle["geo34"]]
    zero_policy = {}
    for bundle, fields in data.numeric_by_bundle.items():
        zero_policy[bundle] = {
            field: {
                "observed_zero_count": sum(
                    1
                    for row in data.rows_for_ids(data.train_ids + data.validation_ids)
                    if (row.get(field) if field in BASE_NUMERIC_FIELDS else row.get("geo_features", {}).get(field)) == 0
                ),
                "missing_count": sum(
                    1
                    for row in data.rows_for_ids(data.train_ids + data.validation_ids)
                    if (row.get(field) if field in BASE_NUMERIC_FIELDS else row.get("geo_features", {}).get(field)) is None
                ),
                "zero_is_not_missing": True,
            }
            for field in fields
        }

    support_labels = {
        bundle: _build_support_labels(data, fold_manifest, bundle)
        for bundle in ("baseline", "geo34")
    }
    paired_rows = []
    effects = []
    leaderboard = []
    for bundle in ("baseline", "geo34"):
        sets = prediction_sets[bundle]
        for split in ("train_oof", "validation"):
            m0_common = sets["M0_common"][split]
            m1_common = sets["M1_common"][split]
            m2_common = sets["M2_common"][split]
            m0_flag = sets["M0_flag_only"][split]
            m1_flag = sets["M1_flag_only"][split]
            for experiment_id, rows in (
                ("M0_common", m0_common),
                ("M1_common", m1_common),
                ("M2_common", m2_common),
                ("M0_flag_only", m0_flag),
                ("M1_flag_only", m1_flag),
            ):
                metrics = _row_metrics(rows)
                leaderboard.append(
                    {
                        "experiment_id": f"{experiment_id}__{bundle}",
                        "bundle": bundle,
                        "split": split,
                        "contract_variant": "same_contract" if experiment_id.endswith("common") else "metadata_control",
                        **metrics,
                        "test_target_used": False,
                    }
                )
            paired_rows.extend(
                _slice_bootstrap(
                    data,
                    m1_common,
                    m2_common,
                    split,
                    bundle,
                    support_labels[bundle],
                )
            )
            effects.extend(
                [
                    _effect_row("metadata_effect_M0", split, bundle, m0_flag, m0_common),
                    _effect_row("metadata_effect_M1", split, bundle, m1_flag, m1_common),
                    _effect_row("imputation_effect_flag_only", split, bundle, m0_flag, m1_flag),
                    _effect_row("imputation_effect_shared_metadata", split, bundle, m0_common, m1_common),
                    _effect_row("M2_minus_M1_same_contract", split, bundle, m1_common, m2_common),
                ]
            )

    strict_registry = {
        "schema_version": "task05b-strategy-registry-v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "diagnostic_candidate_only",
        "serialization": {
            "json_allow_nan": False,
            "nonfinite_bound_policy": "null_plus_bound_is_unbounded_and_status",
            "literal_infinity_allowed": False,
        },
        "source_run": {
            "path": str(args.source_run),
            "manifest_sha256": EXPECTED_SOURCE_MANIFEST_SHA,
            "m3_m5_rerun": False,
        },
        "model": {"family": "lightgbm_log", "config": LIGHTGBM_LOG_CONFIG},
        "same_contract": {
            "strategies": ["M0_common", "M1_common", "M2_common"],
            "feature_contracts": feature_contracts,
            "raw_numeric_fields": list(data.numeric_by_bundle["geo34"]),
            "raw_categorical_fields": ["city", "district"],
            "missing_flag_fields": missing_flag_fields,
            "reason_status_fields": reason_status_fields,
        },
        "metadata_controls": {
            "M0_flag_only": "source run M0; flags without reason/status",
            "M0_common": "new run; flags plus reason/status",
            "M1_flag_only": "new run; native NaN plus flags without reason/status",
            "M1_common": "source run M1; native NaN plus flags and reason/status",
            "effect_decomposition": "metadata and imputer effects are reported separately",
        },
        "feature_bundles": feature_contracts,
        "same_contract_experiments": [
            {
                "experiment_id": f"{name}__{bundle}",
                "bundle": bundle,
                "strategy": name,
                "feature_names_sha256": feature_contracts[bundle]["encoded_feature_names_sha256"],
                "validation_metrics": _row_metrics(prediction_sets[bundle][name]["validation"]),
                "oof_metrics": _row_metrics(prediction_sets[bundle][name]["train_oof"]),
                "runtime_seconds": (
                    new_results[("M0_common", bundle)].registry["runtime_seconds"]
                    if name == "M0_common"
                    else _find_experiment(source_registry, name[0:2], bundle)["runtime_seconds"]
                ),
            }
            for bundle in ("baseline", "geo34")
            for name in ("M0_common", "M1_common", "M2_common")
        ],
        "legacy_experiments_strict": _sanitize_legacy(source_registry["experiments"]),
        "support_definition": {
            "group": "property_cluster_id",
            "m2_hierarchy": ["project", "current_ward", "legacy_district", "city", "global"],
            "minimum_unique_clusters": 5,
        },
    }

    feature_preprocessing_contract = {
        "schema_version": "task05b-feature-preprocessing-contract-v1",
        "same_raw_fields": True,
        "same_missing_indicator_schema": True,
        "raw_numeric_fields": list(data.numeric_by_bundle["geo34"]),
        "raw_categorical_fields": ["city", "district"],
        "metadata": {
            "missing_reason_source": "field-specific source/geo status; categorical UNKNOWN",
            "status_source": "field_status or geo_status_by_field",
            "fields": reason_status_fields,
        },
        "missing_flags": missing_flag_fields,
        "zero_nan_policy": zero_policy,
        "impute_exclusions": ["latitude", "longitude", "unresolved_ward_ids", "asking_price_vnd", *EXTERNAL_UNAVAILABLE_GEO_FIELDS],
        "fold_fit": {
            "fold_manifest_sha256": EXPECTED_FOLD_MANIFEST_SHA,
            "imputer_scaler_encoder_group_stats_fit_inside_fold": True,
            "validation_apply_train_fit_state_only": True,
            "test_target_loaded": False,
        },
        "controls": {
            "M0_flag_only": {"imputer": "global_median", "metadata": False},
            "M0_common": {"imputer": "global_median", "metadata": True},
            "M1_flag_only": {"imputer": "native_nan", "metadata": False},
            "M1_common": {"imputer": "native_nan", "metadata": True},
            "M2_common": {"imputer": "hierarchy_median", "metadata": True},
        },
        "schema_stability": {
            "missing_flag_fields_are_fixed_by_raw_field": True,
            "reason_status_fields_are_fixed_by_raw_field": True,
            "categorical_unknown_policy": True,
            "valid_zero_remains_observed": True,
        },
    }
    model_contract = {
        "schema_version": "task05b-model-contract-v1",
        "family": "lightgbm_log",
        "target": "asking_price_vnd",
        "target_transform": "natural_log",
        "inverse_transform": "exp_and_floor_1_vnd",
        "config": LIGHTGBM_LOG_CONFIG,
        "seed": args.seed,
        "budget_shared_across_experiments": True,
        "target_derived_reference": "none",
        "test_target_used": False,
    }

    checks = {
        "schema_version": "task05b-checks-v1",
        "source_run_manifest_unchanged": True,
        "source_run_manifest_sha256": EXPECTED_SOURCE_MANIFEST_SHA,
        "reviewed_output_hashes_pass": all(not item["failures"] for item in input_validation["reviewed_runs"].values()),
        "input_hashes_match": True,
        "candidate_observations": data.input_counts["candidate_observations"],
        "core_observations": data.input_counts["core_view_observations"],
        "train_rows": len(data.train_ids),
        "validation_rows": len(data.validation_ids),
        "test_rows_excluded": len(data.test_ids),
        "test_target_accessed": False,
        "test_targets_scrubbed_before_model_plane": all(
            row.get("asking_price_vnd") is None
            for row in data.rows
            if row["observation_id"] in set(data.test_ids)
        ),
        "fold_manifest_sha256": EXPECTED_FOLD_MANIFEST_SHA,
        "same_contract_feature_lists_equal_M0_M1_M2": all(
            len(contract["encoded_feature_names"]) == contract["encoded_feature_count"]
            for contract in feature_contracts.values()
        ),
        "same_contract_encoded_counts": {
            bundle: contract["encoded_feature_count"]
            for bundle, contract in feature_contracts.items()
        },
        "missing_flag_schema_stable": len(missing_flag_fields) == len(set(missing_flag_fields)),
        "reason_status_schema_stable": len(reason_status_fields) == len(set(reason_status_fields)),
        "valid_zero_separate_from_nan": all(
            item["zero_is_not_missing"]
            for bundle in zero_policy.values()
            for item in bundle.values()
        ),
        "same_contract_prediction_id_parity": all(
            len(prediction_sets[bundle][name][split])
            == (4072 if split == "train_oof" else 949)
            for bundle in prediction_sets
            for name in ("M0_common", "M1_common", "M2_common")
            for split in ("train_oof", "validation")
        ),
        "m3_m5_rerun": False,
        "official_model_changed": False,
    }

    limitations = [
        "Run 05 cũ được giữ nguyên; M3-M5 không chạy lại vì prediction contract không đổi.",
        "M2 và M1 chênh lệch nhỏ; paired CI và slice CI là bằng chứng chẩn đoán, không phải quyết định adoption.",
        "M0 cũ 177 encoded fields không được so trực tiếp với M1/M2 323 fields; same-contract M0_common được dùng cho so sánh chính.",
        "OOF/validation là chẩn đoán trên snapshot đã phát triển; test target không được dùng.",
        "Research notes là nguồn giả thuyết, không đảm bảo hiệu quả tại Việt Nam.",
    ]

    write_json(output_dir / "same_contract_predictions.json", {"schema_version": "task05b-predictions-v1", "predictions": prediction_sets})
    write_json(
        output_dir / "control_predictions.json",
        {
            "schema_version": "task05b-control-predictions-v1",
            "controls": {
                bundle: {
                    name: prediction_sets[bundle][name]
                    for name in ("M0_flag_only", "M0_common", "M1_flag_only", "M1_common")
                }
                for bundle in prediction_sets
            },
        },
    )
    write_json(output_dir / "strategy_registry.json", strict_registry)
    write_json(output_dir / "feature_contract.json", {"schema_version": "task05b-feature-contract-v1", "bundles": feature_contracts, "same_contract": feature_preprocessing_contract})
    write_json(output_dir / "preprocessing_contract.json", feature_preprocessing_contract)
    write_json(output_dir / "model_contract.json", model_contract)
    write_json(output_dir / "paired_bootstrap.json", {"schema_version": "task05b-paired-bootstrap-v1", "comparison": "M2_minus_M1", "rows": paired_rows})
    write_json(output_dir / "effect_decomposition.json", {"schema_version": "task05b-effect-decomposition-v1", "rows": effects})
    _write_csv(output_dir / "leaderboard.csv", leaderboard)
    write_json(output_dir / "input_validation.json", input_validation)
    write_json(output_dir / "checks.json", checks)
    (output_dir / "changes.txt").write_text(
        "Added strict TASK 05b contract/benchmark artifact generation.\n"
        "M0/M1 controls separate reason/status metadata from imputer effects.\n"
        "M3-M5 predictions were reused from the pinned TASK 05 run; no locked pipeline or baseline changed.\n",
        encoding="utf-8",
    )
    (output_dir / "limitations.txt").write_text(
        "\n".join(f"- {item}" for item in limitations) + "\n", encoding="utf-8"
    )
    (output_dir / "checks.txt").write_text(
        "Strict JSON, input/output hashes, fold parity, ID/split/provenance and no-test-target checks are in checks.json.\n",
        encoding="utf-8",
    )
    summary = {
        "schema_version": "task05b-summary-v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "diagnostic_candidate_only",
        "headline": "Strict JSON và same-contract M0/M1/M2 benchmark; chưa thay model chính thức.",
        "source_run": str(args.source_run),
        "leaderboard_path": "leaderboard.csv",
        "paired_bootstrap_path": "paired_bootstrap.json",
        "effect_decomposition_path": "effect_decomposition.json",
        "checks_path": "checks.json",
        "test_target_used": False,
        "official_model_changed": False,
    }
    write_json(output_dir / "summary.json", summary)
    outputs = {}
    for path in sorted(output_dir.iterdir()):
        if path.name == "manifest.json":
            continue
        outputs[path.name] = sha256_file(path)
    manifest = {
        "schema_version": "task05b-manifest-v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "diagnostic_candidate_only",
        "created_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": time.perf_counter() - start,
        "inputs": input_validation,
        "source_run_manifest_sha256": EXPECTED_SOURCE_MANIFEST_SHA,
        "fold_manifest_sha256": EXPECTED_FOLD_MANIFEST_SHA,
        "outputs": outputs,
        "counts": {
            "candidate_observations": data.input_counts["candidate_observations"],
            "core_view_observations": data.input_counts["core_view_observations"],
            "train": len(data.train_ids),
            "validation": len(data.validation_ids),
            "test_excluded": len(data.test_ids),
            "same_contract_experiments": 6,
            "control_experiments": 8,
        },
        "test_target_used": False,
        "official_model_changed": False,
    }
    _write_json(output_dir / "manifest.json", manifest)
    _strict_load(output_dir / "strategy_registry.json")
    print(json.dumps({"status": "ok", "output_dir": str(output_dir), "manifest": str(output_dir / "manifest.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
