"""Corrected-T00 group-OOF reference audit helpers (diagnostics only)."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.data.lineage import load_anchor, verify_anchor
from avm.modeling.features.contracts import (
    adapt_corrected_t00_rows,
    feature_contract,
)
from avm.modeling.historical_t00 import (
    build_fit_matrix,
    build_scope_matrices,
    historical_matrix_hash,
)
from avm.modeling.models import build_historical_pipeline, positive_target
from avm.modeling.preprocessing import fit_transform_scope
from avm.modeling.reference_features import ReferenceIndex, representative_rows
from avm.modeling.splits import load_split_manifest, require_group_isolation


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_ids(values: list[str] | set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, values))).encode()).hexdigest()


def sha256_canonical_ids(values: list[str] | set[str]) -> str:
    encoded = json.dumps(sorted(map(str, values)), separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError(f"Expected object with records array: {path}")
    return records


def _cell_key(row: dict[str, Any], level: str) -> Any:
    def cat(value: Any) -> str | None:
        if (
            value is None
            or str(value).strip() == ""
            or str(value).strip().casefold() == "unknown"
        ):
            return None
        return str(value)

    if level == "project":
        return cat(row.get("project_id"))
    if level == "city_district":
        city, district = cat(row.get("city")), cat(row.get("district"))
        return (city, district) if city is not None and district is not None else None
    if level == "city":
        return cat(row.get("city"))
    if level == "global":
        return "__global__"
    raise ValueError(f"Unknown reference level: {level}")


def _donor_buckets(
    fit_rows: list[dict[str, Any]],
) -> dict[str, dict[Any, list[dict[str, Any]]]]:
    buckets: dict[str, dict[Any, list[dict[str, Any]]]] = {
        level: defaultdict(list)
        for level in ("project", "city_district", "city", "global")
    }
    for row in representative_rows(fit_rows):
        for level in buckets:
            key = _cell_key(row, level)
            if key is not None:
                buckets[level][key].append(row)
    return buckets


def _selected_donors(
    query: dict[str, Any],
    reference: dict[str, Any],
    buckets: dict[str, dict[Any, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    level = reference.get("fallback_level")
    if level is None:
        return []
    donors = buckets[level].get(_cell_key(query, level), [])
    if len(donors) != int(reference["support_cluster_count"]):
        raise ValueError("donor_pool_support_mismatch")
    return donors


def run_corrected_t00_oof(
    *, repo_root: Path, anchor_path: Path, output_dir: Path
) -> dict[str, Any]:
    """Fit only frozen outer GroupKFold T00 models on train rows and publish OOF."""
    anchor = load_anchor(anchor_path, repo_root=repo_root)
    verification = verify_anchor(anchor)
    if anchor.payload["anchor"].get("kind") != "corrected_fixed_baseline":
        raise ValueError("2B requires the corrected fixed T00 anchor")

    dataset_path = anchor.path_for("dataset", "path")
    geo_path = anchor.path_for("dataset", "strict_geo_path")
    split_path = anchor.path_for("splits", "fold_path")
    split = load_split_manifest(
        split_path,
        expected_sha256=anchor.payload["splits"]["fold_sha256"],
    )
    if (
        split.sha256
        != "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856"
    ):
        raise ValueError("Unexpected corrected-T00 outer fold manifest")

    raw_all = _load_records(dataset_path)
    train_raw = [row for row in raw_all if row.get("partition") == "train"]
    expected = int(anchor.payload["dataset"]["train_rows"])
    if len(train_raw) != expected or expected != 4072:
        raise ValueError(f"Corrected T00 train cohort mismatch: {len(train_raw)}")
    train_ids = [str(row["observation_id"]) for row in train_raw]
    if len(train_ids) != len(set(train_ids)):
        raise ValueError("Duplicate train observation IDs")
    expected_id_hash = str(split.payload["train_ids_sha256"])
    if sha256_canonical_ids(train_ids) != expected_id_hash:
        raise ValueError("Frozen outer fold train ID hash mismatch")

    geo_all = _load_records(geo_path)
    train_id_set = set(train_ids)
    train_geo = [
        row for row in geo_all if str(row.get("observation_id")) in train_id_set
    ]
    adapted = adapt_corrected_t00_rows(
        train_raw,
        train_geo,
        expected_partition_counts={"train": expected, "validation": 0, "test": 0},
    )
    rows = list(adapted.rows)
    target_by_id = {
        str(row["observation_id"]): float(row["asking_price_vnd"]) for row in train_raw
    }
    rows_by_id = {str(row["observation_id"]): row for row in rows}
    for observation_id, row in rows_by_id.items():
        row["asking_price_vnd"] = target_by_id[observation_id]
    contract = feature_contract(anchor.payload)

    fold_specs = split.payload.get("folds")
    if not isinstance(fold_specs, list) or len(fold_specs) != 5:
        raise ValueError("Expected five frozen outer folds")
    oof_seen: list[str] = []
    output_rows: list[dict[str, Any]] = []
    fold_audits: list[dict[str, Any]] = []
    fitted_states: dict[str, Any] = {}

    for fold_spec in fold_specs:
        fold_id = int(fold_spec["fold"])
        fit_ids = [str(value) for value in fold_spec["fit_ids"]]
        query_ids = [str(value) for value in fold_spec["oof_ids"]]
        if sha256_canonical_ids(fit_ids) != fold_spec["fit_ids_sha256"]:
            raise ValueError(f"Fold {fold_id} fit ID hash mismatch")
        if sha256_canonical_ids(query_ids) != fold_spec["oof_ids_sha256"]:
            raise ValueError(f"Fold {fold_id} OOF ID hash mismatch")
        if set(fit_ids) & set(query_ids):
            raise ValueError(f"Fold {fold_id} fit/query IDs overlap")
        if not (set(fit_ids) | set(query_ids)).issubset(train_id_set):
            raise ValueError(f"Fold {fold_id} contains IDs outside train cohort")
        fit_rows = [rows_by_id[value] for value in fit_ids]
        query_rows = []
        for value in query_ids:
            query_row = dict(rows_by_id[value])
            query_row.pop("asking_price_vnd", None)
            query_rows.append(query_row)
        isolation = require_group_isolation(fit_rows, query_rows)
        matrices = build_scope_matrices(fit_rows, query_rows, anchor=anchor)
        if not matrices.isolation["passed"] or not isolation["passed"]:
            raise ValueError(f"Fold {fold_id} has fit/query group overlap")

        pipeline = build_historical_pipeline(contract, anchor.payload)
        transformed_fit, transformed_query = fit_transform_scope(
            pipeline.named_steps["preprocess"],
            matrices.fit.matrix,
            matrices.query.matrix,
        )
        fit_target = np.log(positive_target(fit_rows))
        pipeline.named_steps["model"].fit(transformed_fit, fit_target)
        prediction = np.exp(pipeline.named_steps["model"].predict(transformed_query))
        if not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError(f"Fold {fold_id} has invalid predictions")

        donors_by_level = _donor_buckets(fit_rows)
        for row, reference, value in zip(
            query_rows, matrices.query.references, prediction, strict=True
        ):
            obs_id = str(row["observation_id"])
            cluster_id = str(row["property_cluster_id"])
            donors = _selected_donors(row, reference, donors_by_level)
            donor_cluster_ids = {str(donor["property_cluster_id"]) for donor in donors}
            if cluster_id in donor_cluster_ids:
                raise ValueError("query_cluster_in_reference_donor_pool")
            area = float(row["area_m2"])
            reference_ppsqm = float(reference["reference_ppsqm"])
            baseline = area * reference_ppsqm
            result = {
                "observation_id": obs_id,
                "property_cluster_id": cluster_id,
                "fold": fold_id,
                "city": row.get("city"),
                "district": row.get("district"),
                "project_id": row.get("project_id"),
                "area_m2": area,
                "bedrooms": row.get("bedrooms"),
                "reference_ppsqm": reference_ppsqm,
                "R_vnd": baseline,
                "fallback_level": reference["fallback_level"],
                "support_cluster_count": int(reference["support_cluster_count"]),
                "target_vnd": target_by_id[obs_id],
                "prediction_vnd": float(value),
                "fit_observation_count": len(fit_rows),
                "fit_cluster_count": len(
                    {str(item["property_cluster_id"]) for item in fit_rows}
                ),
                "allowed_donor_cluster_count": len(donor_cluster_ids),
                "query_cluster_excluded": True,
                "donor_overlap_count": 0,
                "reference_donor_cluster_ids_sha256": sha256_ids(donor_cluster_ids),
            }
            output_rows.append(result)

        model_fit_cluster_ids = {str(item["property_cluster_id"]) for item in fit_rows}
        query_cluster_ids = {str(item["property_cluster_id"]) for item in query_rows}
        if model_fit_cluster_ids & query_cluster_ids:
            raise ValueError("query_cluster_in_model_or_preprocessor_fit_pool")
        encoded_names = [
            str(name)
            for name in pipeline.named_steps["preprocess"].get_feature_names_out()
        ]
        fold_audits.append(
            {
                "fold": fold_id,
                "fit_observation_count": len(fit_rows),
                "fit_cluster_count": len(model_fit_cluster_ids),
                "query_observation_count": len(query_rows),
                "query_cluster_count": len(query_cluster_ids),
                "fit_observation_ids_sha256": sha256_canonical_ids(fit_ids),
                "query_observation_ids_sha256": sha256_canonical_ids(query_ids),
                "fit_cluster_ids_sha256": sha256_ids(model_fit_cluster_ids),
                "query_cluster_ids_sha256": sha256_ids(query_cluster_ids),
                "fit_query_cluster_overlap_count": 0,
                "max_reference_donor_overlap_count": 0,
                "query_clusters_excluded_from_model_preprocessor_reference": True,
                "fit_raw_matrix_sha256": historical_matrix_hash(matrices.fit.matrix),
                "query_raw_matrix_sha256": historical_matrix_hash(
                    matrices.query.matrix
                ),
                "fit_encoded_matrix_sha256": historical_matrix_hash(transformed_fit),
                "query_encoded_matrix_sha256": historical_matrix_hash(
                    transformed_query
                ),
                "encoded_feature_names_sha256": hashlib.sha256(
                    json.dumps(
                        encoded_names, ensure_ascii=False, separators=(",", ":")
                    ).encode()
                ).hexdigest(),
                "reference_donor_pool_cluster_ids_sha256": sha256_ids(
                    {str(item["property_cluster_id"]) for item in fit_rows}
                ),
                "reference_donor_pool_cluster_count": len(
                    {str(item["property_cluster_id"]) for item in fit_rows}
                ),
            }
        )
        fitted_states[str(fold_id)] = {
            "pipeline": pipeline,
            "feature_contract": contract,
            "query_raw_matrix": matrices.query.matrix,
            "query_ids": query_ids,
            "query_references": list(matrices.query.references),
            "encoded_names": encoded_names,
        }
        oof_seen.extend(query_ids)

    if (
        len(oof_seen) != expected
        or len(set(oof_seen)) != expected
        or set(oof_seen) != train_id_set
    ):
        raise ValueError("OOF coverage is not exactly 4,072 unique train observations")
    output_rows.sort(key=lambda row: row["observation_id"])
    output_dir.mkdir(parents=True, exist_ok=True)
    oof_path = output_dir / "oof_predictions.jsonl"
    with oof_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    fold_path_out = output_dir / "fold_audit.json"
    _json_write(
        fold_path_out,
        {
            "schema_version": "phase2-corrected-t00-oof-fold-audit.v1",
            "anchor_id": anchor.anchor_id,
            "outer_fold_manifest_sha256": split.sha256,
            "folds": fold_audits,
        },
    )
    state_path = output_dir / "fold_states.joblib"
    joblib.dump(fitted_states, state_path, compress=3)
    manifest = {
        "schema_version": "phase2-corrected-t00-oof-manifest.v1",
        "anchor_id": anchor.anchor_id,
        "anchor_verification": {
            "status": verification.verification_status,
            "checked_pins": len(verification.checked),
            "optional_unpinned_paths": list(verification.unpinned_optional_paths),
        },
        "scope": (
            "exact corrected-T00 train-only frozen GroupKFold OOF; "
            "validation/test excluded"
        ),
        "train_observation_count": len(output_rows),
        "train_observation_ids_sha256": sha256_canonical_ids(train_ids),
        "outer_fold_manifest_path": str(split_path.relative_to(repo_root)),
        "outer_fold_manifest_sha256": split.sha256,
        "fold_count": len(fold_audits),
        "oof_predictions_path": oof_path.name,
        "oof_predictions_sha256": sha256_file(oof_path),
        "fold_audit_path": fold_path_out.name,
        "fold_audit_sha256": sha256_file(fold_path_out),
        "fold_states_path": state_path.name,
        "fold_states_sha256": sha256_file(state_path),
        "dataset_sha256": anchor.payload["dataset"]["sha256"],
        "geo_overlay_sha256": anchor.payload["dataset"]["strict_geo_sha256"],
        "reference_code_sha256": anchor.payload["reference"]["sha256"],
        "preprocessing_code_sha256": anchor.payload["preprocessing"]["sha256"],
        "model_config": anchor.payload["model"],
        "seven_field_policy": adapted.audit["seven_field_policy"],
        "validation_rows_used": 0,
        "test_rows_used": 0,
        "fit_count": len(fold_audits),
    }
    _json_write(output_dir / "manifest.json", manifest)
    return manifest


def read_oof(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def metrics_for_rows(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    target = np.asarray([float(row["target_vnd"]) for row in rows])
    prediction = np.asarray([float(row[prediction_key]) for row in rows])
    error = prediction - target
    ape = np.abs(error) / target
    signed_pct = error / target * 100.0
    return {
        "n": len(rows),
        "mae_vnd": float(np.mean(np.abs(error))),
        "mdape_pct": float(np.median(ape) * 100),
        "mape_pct": float(np.mean(ape) * 100),
        "signed_bias_pct": float(np.mean(signed_pct)),
        "p90_ape_pct": _percentile((ape * 100).tolist(), 90),
        "p95_ape_pct": _percentile((ape * 100).tolist(), 95),
        "within20_pct": float(np.mean(ape <= 0.2) * 100),
    }


def reference_dependence_tables(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute retrospective A–D descriptive tables; no inference features."""
    bins = (
        ("<5%", 0.0, 0.05),
        ("5-10%", 0.05, 0.10),
        ("10-20%", 0.10, 0.20),
        ("20-30%", 0.20, 0.30),
        (">30%", 0.30, math.inf),
    )
    for row in rows:
        r, f, y = (
            float(row["R_vnd"]),
            float(row["prediction_vnd"]),
            float(row["target_vnd"]),
        )
        row["reference_ape"] = abs(r - y) / y
        row["final_ape"] = abs(f - y) / y
        row["delta_ape"] = row["final_ape"] - row["reference_ape"]
        row["reference_signed_pct"] = (r - y) / y * 100.0
        row["final_signed_pct"] = (f - y) / y * 100.0
        row["log_adjustment"] = math.log(f / r)
        row["improves_reference"] = row["delta_ape"] < -1e-12
        row["worsens_reference"] = row["delta_ape"] > 1e-12
        row["unchanged_reference"] = abs(row["delta_ape"]) <= 1e-12
        log_r, adjustment = math.log(r / y), math.log(f / r)
        log_f = math.log(f / y)
        row["corrects_toward_target"] = log_r * adjustment < 0
        row["corrects_right_direction_insufficient"] = (
            log_r * adjustment < 0 and log_r * log_f > 0 and abs(log_f) < abs(log_r)
        )
        row["crosses_target"] = log_r * log_f < 0
        row["overcorrects_past_original_miss"] = log_r * adjustment < 0 and abs(
            log_f
        ) > abs(log_r)
        row["reference_accurate_changed_unnecessarily"] = (
            row["reference_ape"] <= 0.05
            and abs(adjustment) > math.log(1.02)
            and row["final_ape"] >= row["reference_ape"]
        )

    def summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        ref_rows = [{**row, "reference_vnd": row["R_vnd"]} for row in subset]
        final_rows = [{**row, "final_vnd": row["prediction_vnd"]} for row in subset]
        return {
            "n": len(subset),
            "cluster_count": len({row["property_cluster_id"] for row in subset}),
            "reference": metrics_for_rows(ref_rows, "reference_vnd"),
            "final": metrics_for_rows(final_rows, "final_vnd"),
            "mean_log_adjustment": float(np.mean([r["log_adjustment"] for r in subset]))
            if subset
            else None,
            "median_log_adjustment": float(
                np.median([r["log_adjustment"] for r in subset])
            )
            if subset
            else None,
            "p90_abs_log_adjustment": _percentile(
                [abs(float(r["log_adjustment"])) for r in subset], 90
            ),
            "p95_abs_log_adjustment": _percentile(
                [abs(float(r["log_adjustment"])) for r in subset], 95
            ),
            "improvement_rate_pct": float(
                np.mean([r["improves_reference"] for r in subset]) * 100
            )
            if subset
            else None,
            "worsening_rate_pct": float(
                np.mean([r["worsens_reference"] for r in subset]) * 100
            )
            if subset
            else None,
        }

    quality_table = {}
    for label, lower, upper in bins:
        subset = [row for row in rows if lower <= row["reference_ape"] < upper]
        summary = summarize(subset)
        summary["improvement_rate_pct"] = (
            float(np.mean([r["improves_reference"] for r in subset]) * 100)
            if subset
            else None
        )
        summary["worsening_rate_pct"] = (
            float(np.mean([r["worsens_reference"] for r in subset]) * 100)
            if subset
            else None
        )
        quality_table[label] = summary

    correction_flags = (
        "improves_reference",
        "worsens_reference",
        "unchanged_reference",
        "corrects_toward_target",
        "corrects_right_direction_insufficient",
        "overcorrects_past_original_miss",
        "reference_accurate_changed_unnecessarily",
    )
    corrections = {}
    total_ape = sum(float(row["final_ape"]) for row in rows)
    for flag in correction_flags:
        subset = [row for row in rows if row[flag]]
        corrections[flag] = {
            "n": len(subset),
            "rate_pct": 100 * len(subset) / len(rows) if rows else None,
            "clusters": len({row["property_cluster_id"] for row in subset}),
            "mean_reference_ape_pct": 100
            * float(np.mean([r["reference_ape"] for r in subset]))
            if subset
            else None,
            "mean_final_ape_pct": 100 * float(np.mean([r["final_ape"] for r in subset]))
            if subset
            else None,
            "sum_final_ape_share_pct": 100
            * sum(float(r["final_ape"]) for r in subset)
            / total_ape
            if total_ape
            else None,
            "mean_log_adjustment": float(np.mean([r["log_adjustment"] for r in subset]))
            if subset
            else None,
            "median_log_adjustment": float(
                np.median([r["log_adjustment"] for r in subset])
            )
            if subset
            else None,
        }

    def grouped(group_key: str) -> dict[str, Any]:
        result = {}
        names = sorted({str(row.get(group_key) or "UNKNOWN") for row in rows})
        for name in names:
            subset = [
                row for row in rows if str(row.get(group_key) or "UNKNOWN") == name
            ]
            result[name] = summarize(subset)
        return result

    support_bins = (
        ("1", 1, 1),
        ("2", 2, 2),
        ("3-5", 3, 5),
        ("6-10", 6, 10),
        (">10", 11, math.inf),
    )
    support_table = {}
    for label, low, high in support_bins:
        subset = [r for r in rows if low <= int(r["support_cluster_count"]) <= high]
        support_table[label] = summarize(subset)
    return {
        "overall": {
            "reference": metrics_for_rows(
                [{**r, "reference_vnd": r["R_vnd"]} for r in rows], "reference_vnd"
            ),
            "final": metrics_for_rows(
                [{**r, "final_vnd": r["prediction_vnd"]} for r in rows], "final_vnd"
            ),
            "mean_log_adjustment": float(np.mean([r["log_adjustment"] for r in rows])),
            "median_log_adjustment": float(
                np.median([r["log_adjustment"] for r in rows])
            ),
            "p90_abs_log_adjustment": _percentile(
                [abs(float(r["log_adjustment"])) for r in rows], 90
            ),
            "p95_abs_log_adjustment": _percentile(
                [abs(float(r["log_adjustment"])) for r in rows], 95
            ),
            "mean_delta_ape_pp": 100 * float(np.mean([r["delta_ape"] for r in rows])),
            "improvement_rate_pct": 100
            * float(np.mean([r["improves_reference"] for r in rows])),
            "worsening_rate_pct": 100
            * float(np.mean([r["worsens_reference"] for r in rows])),
            "within20_reference_pct": 100
            * float(np.mean([r["reference_ape"] <= 0.2 for r in rows])),
            "unchanged_reference_rate_pct": 100
            * float(np.mean([r["unchanged_reference"] for r in rows])),
        },
        "correction_flags": corrections,
        "reference_quality_bins": quality_table,
        "fallback": grouped("fallback_level"),
        "support_bins": support_table,
        "support_value_counts": grouped("support_cluster_count"),
        "classification_conventions": {
            "signed_error": "(prediction-target)/target; positive means overprediction",
            "improve_worsen_tolerance": "1e-12 APE absolute difference",
            "very_accurate_reference": "reference APE <= 5%",
            "changed_unnecessarily": (
                "reference APE <= 5%, |log(F/R)| > log(1.02), "
                "and final APE >= reference APE"
            ),
            "changed_unnecessarily_threshold_sensitivity": {
                f"{int(threshold * 100)}%": {
                    "n": sum(
                        row["reference_ape"] <= 0.05
                        and abs(row["log_adjustment"]) > math.log1p(threshold)
                        and row["final_ape"] >= row["reference_ape"]
                        for row in rows
                    ),
                    "rate_of_all_oof_pct": 100
                    * sum(
                        row["reference_ape"] <= 0.05
                        and abs(row["log_adjustment"]) > math.log1p(threshold)
                        and row["final_ape"] >= row["reference_ape"]
                        for row in rows
                    )
                    / len(rows),
                }
                for threshold in (0.01, 0.02, 0.05)
            },
            "reference_quality_bin_boundaries": (
                "<5 is [0, .05); 5-10 is [.05, .10); 10-20 is [.10, .20); "
                "20-30 is [.20, .30); >30 is [.30, infinity). Exact 5% "
                "is in 5-10 but counts as very accurate in the <=5% flag."
            ),
            "changed_unnecessarily_2pct_threshold": (
                "exploratory only; 1%, 2%, 5% sensitivity counts are reported"
            ),
            "categorization": (
                "overlapping retrospective flags; denominators are all OOF rows; "
                "group MAPE shares can overlap"
            ),
            "reference_error_use": "retrospective audit only; never an inference input",
        },
    }


def _valid_listing_coordinate(
    record: dict[str, Any] | None,
) -> tuple[float, float] | None:
    if not isinstance(record, dict):
        return None
    coordinate = record.get("geo_coordinate") or {}
    if (
        coordinate.get("coordinate_quality") != "valid"
        or coordinate.get("coordinate_resolution_status") != "listing_valid"
        or coordinate.get("geo_coordinate_source") != "listing_valid"
    ):
        return None
    try:
        lat, lon = float(coordinate["latitude"]), float(coordinate["longitude"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def _haversine_km(left: tuple[float, float], right: tuple[float, float]) -> float:
    lat1, lon1 = map(math.radians, left)
    lat2, lon2 = map(math.radians, right)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    value = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1.0, value)))


def enrich_donor_reliability(
    *, repo_root: Path, anchor_path: Path, oof_dir: Path, output_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reconstruct each OOF row's exact fold-safe selected reference donor cell."""
    anchor = load_anchor(anchor_path, repo_root=repo_root)
    verify_anchor(anchor)
    raw = _load_records(anchor.path_for("dataset", "path"))
    train_raw = [item for item in raw if item.get("partition") == "train"]
    train_ids = {str(row["observation_id"]) for row in train_raw}
    adapted = adapt_corrected_t00_rows(
        train_raw,
        [
            row
            for row in _load_records(anchor.path_for("dataset", "strict_geo_path"))
            if str(row.get("observation_id")) in train_ids
        ],
        expected_partition_counts={"train": len(train_ids), "validation": 0, "test": 0},
    )
    fit_rows_by_id = {str(row["observation_id"]): row for row in adapted.rows}
    target_by_id = {
        str(row["observation_id"]): float(row["asking_price_vnd"]) for row in train_raw
    }
    for key, row in fit_rows_by_id.items():
        row["asking_price_vnd"] = target_by_id[key]
    geo_records = _load_records(anchor.path_for("dataset", "strict_geo_path"))
    geo_by_id = {str(row.get("observation_id")): row for row in geo_records}
    split = load_split_manifest(
        anchor.path_for("splits", "fold_path"),
        expected_sha256=anchor.payload["splits"]["fold_sha256"],
    )
    oof_rows = read_oof(oof_dir / "oof_predictions.jsonl")
    fold_by_id = {str(row["observation_id"]): int(row["fold"]) for row in oof_rows}
    fit_rows_per_fold: dict[int, list[dict[str, Any]]] = {}
    donor_buckets_per_fold: dict[int, dict[str, dict[Any, list[dict[str, Any]]]]] = {}
    reference_index_per_fold: dict[int, ReferenceIndex] = {}
    inner_audits: dict[int, dict[str, Any]] = {}
    for fold_spec in split.payload["folds"]:
        fold_id = int(fold_spec["fold"])
        fit_rows = [fit_rows_by_id[str(obs_id)] for obs_id in fold_spec["fit_ids"]]
        fit_rows_per_fold[fold_id] = fit_rows
        donor_buckets_per_fold[fold_id] = _donor_buckets(fit_rows)
        reference_index_per_fold[fold_id] = ReferenceIndex(
            fit_rows, smoothing_strength=0.0
        )
        inner_bundle = build_fit_matrix(fit_rows, feature_contract(anchor.payload))
        inner_refs = list(inner_bundle.references)
        if not inner_refs or any(
            int(reference.get("oof_cluster_overlap_count", -1)) != 0
            for reference in inner_refs
        ):
            raise ValueError(
                f"Nested reference OOF cluster overlap in outer fold {fold_id}"
            )
        inner_groups: dict[int, dict[str, Any]] = {}
        for reference in inner_refs:
            inner_fold = int(reference["oof_fold"])
            group = inner_groups.setdefault(
                inner_fold,
                {
                    "oof_rows": 0,
                    "reference_cluster_counts": set(),
                    "heldout_cluster_counts": set(),
                    "overlap_count_max": 0,
                },
            )
            group["oof_rows"] += 1
            group["reference_cluster_counts"].add(
                int(reference["oof_reference_cluster_count"])
            )
            group["heldout_cluster_counts"].add(
                int(reference["oof_heldout_cluster_count"])
            )
            group["overlap_count_max"] = max(
                group["overlap_count_max"],
                int(reference["oof_cluster_overlap_count"]),
            )
        inner_audits[fold_id] = {
            "training_matrix_row_count": len(inner_refs),
            "inner_fold_count": len(inner_groups),
            "inner_folds": {
                str(inner_fold): {
                    "oof_rows": group["oof_rows"],
                    "reference_cluster_counts": sorted(
                        group["reference_cluster_counts"]
                    ),
                    "heldout_cluster_counts": sorted(group["heldout_cluster_counts"]),
                    "cluster_overlap_count_max": group["overlap_count_max"],
                }
                for inner_fold, group in sorted(inner_groups.items())
            },
            "all_training_query_clusters_excluded_from_reference_pool": True,
        }

    enriched: list[dict[str, Any]] = []
    overlap_checks = 0
    coordinate_pairs = 0
    for row in oof_rows:
        obs_id = str(row["observation_id"])
        fold = fold_by_id[obs_id]
        query = fit_rows_by_id[obs_id]
        reference_ape = abs(float(row["R_vnd"]) - float(row["target_vnd"])) / float(
            row["target_vnd"]
        )
        absolute_log_adjustment = abs(
            math.log(float(row["prediction_vnd"]) / float(row["R_vnd"]))
        )
        fit_rows = fit_rows_per_fold[fold]
        buckets = donor_buckets_per_fold[fold]
        donors = buckets[str(row["fallback_level"])].get(
            _cell_key(query, str(row["fallback_level"])), []
        )
        donor_clusters = {str(donor["property_cluster_id"]) for donor in donors}
        if str(row["property_cluster_id"]) in donor_clusters:
            raise ValueError(f"OOF query donor leakage: {obs_id}")
        overlap_checks += int(str(row["property_cluster_id"]) in donor_clusters)
        if len(donors) != int(row["support_cluster_count"]):
            raise ValueError(f"OOF donor count differs from support: {obs_id}")
        if sha256_ids(donor_clusters) != row["reference_donor_cluster_ids_sha256"]:
            raise ValueError(
                f"Donor-cluster hash differs from OOF manifest row: {obs_id}"
            )
        reference_index = reference_index_per_fold[fold]
        if str(query["property_cluster_id"]) in reference_index.cluster_ids:
            raise ValueError(
                f"Query cluster remains in ReferenceIndex fit pool: {obs_id}"
            )
        reproduced_reference = reference_index.transform([query])[0]
        if (
            reproduced_reference["fallback_level"] != row["fallback_level"]
            or int(reproduced_reference["support_cluster_count"])
            != int(row["support_cluster_count"])
            or not math.isclose(
                float(reproduced_reference["reference_ppsqm"]),
                float(row["reference_ppsqm"]),
                rel_tol=1e-12,
                abs_tol=1e-8,
            )
        ):
            raise ValueError(f"ReferenceIndex query replay mismatch: {obs_id}")
        level = str(row["fallback_level"])
        key = _cell_key(query, level)
        comparable_donors = [
            comparable
            for comparable in reference_index.comparables
            if (
                level == "project"
                and comparable.project_id == key
                or level == "city_district"
                and (comparable.city, comparable.district) == key
                or level == "city"
                and comparable.city == key
                or level == "global"
            )
        ]
        comparable_clusters = {
            str(item.property_cluster_id) for item in comparable_donors
        }
        if comparable_clusters != donor_clusters:
            raise ValueError(f"ReferenceIndex donor membership mismatch: {obs_id}")
        prices = np.asarray(
            [
                float(donor["asking_price_vnd"]) / float(donor["area_m2"])
                for donor in donors
            ],
            dtype=float,
        )
        reference = float(row["reference_ppsqm"])
        if not math.isclose(
            float(np.median(prices)), reference, rel_tol=1e-12, abs_tol=1e-8
        ):
            raise ValueError(
                f"OOF donor median differs from locked reference: {obs_id}"
            )
        area = float(query["area_m2"])
        area_log_distances = [
            abs(math.log(float(donor["area_m2"]) / area))
            for donor in donors
            if donor.get("area_m2") is not None and float(donor["area_m2"]) > 0
        ]
        try:
            query_bedrooms = float(query["bedrooms"])
        except (TypeError, ValueError):
            query_bedrooms = None
        bedroom_distances = []
        if query_bedrooms is not None:
            for donor in donors:
                try:
                    bedroom_distances.append(
                        abs(float(donor["bedrooms"]) - query_bedrooms)
                    )
                except (TypeError, ValueError):
                    pass
        query_project = query.get("project_id")
        same_project_share = (
            sum(donor.get("project_id") == query_project for donor in donors)
            / len(donors)
            if donors and query_project not in (None, "")
            else None
        )
        query_coord = _valid_listing_coordinate(geo_by_id.get(obs_id))
        pair_distances = []
        if query_coord is not None:
            for donor in donors:
                coord = _valid_listing_coordinate(
                    geo_by_id.get(str(donor["observation_id"]))
                )
                if coord is not None:
                    pair_distances.append(_haversine_km(query_coord, coord))
        coordinate_pairs += len(pair_distances)
        mad = (
            float(np.median(np.abs(prices - np.median(prices))))
            if len(prices)
            else None
        )
        q25, q75 = np.percentile(prices, [25, 75]) if len(prices) else (None, None)
        enriched.append(
            {
                **row,
                "reference_ape": reference_ape,
                "log_adjustment": math.log(
                    float(row["prediction_vnd"]) / float(row["R_vnd"])
                ),
                "abs_log_adjustment": absolute_log_adjustment,
                "donor_ppsqm_median": reference,
                "donor_ppsqm_mad": mad,
                "donor_ppsqm_iqr": float(q75 - q25) if len(prices) else None,
                "donor_ppsqm_min": float(np.min(prices)) if len(prices) else None,
                "donor_ppsqm_max": float(np.max(prices)) if len(prices) else None,
                "donor_ppsqm_range_over_median": float(
                    (np.max(prices) - np.min(prices)) / reference
                )
                if len(prices)
                else None,
                "donor_area_abs_log_ratio_median": float(np.median(area_log_distances))
                if area_log_distances
                else None,
                "donor_area_within_10pct_share": float(
                    np.mean(np.asarray(area_log_distances) <= math.log(1.1))
                )
                if area_log_distances
                else None,
                "donor_bedroom_abs_difference_median": float(
                    np.median(bedroom_distances)
                )
                if bedroom_distances
                else None,
                "donor_bedroom_exact_match_share": float(
                    np.mean(np.asarray(bedroom_distances) == 0)
                )
                if bedroom_distances
                else None,
                "donor_same_project_share": same_project_share,
                "donor_valid_pairwise_geodistance_count": len(pair_distances),
                "donor_geodistance_coverage": len(pair_distances) / len(donors)
                if donors
                else None,
                "donor_pairwise_geodistance_median_km": float(np.median(pair_distances))
                if pair_distances
                else None,
                "donor_nearest_geodistance_km": float(np.min(pair_distances))
                if pair_distances
                else None,
                "donor_geodistance_coordinate_policy": (
                    "valid + listing_valid + listing_valid source only"
                ),
            }
        )
    if overlap_checks:
        raise ValueError("Donor overlap was detected in enriched OOF audit")
    output_dir.mkdir(parents=True, exist_ok=True)
    inner_audit_path = output_dir / "nested_reference_audit.json"
    _json_write(
        inner_audit_path,
        {
            "schema_version": "phase2-nested-reference-oof-audit.v1",
            "shared_oof_manifest_sha256": sha256_file(oof_dir / "manifest.json"),
            "shared_fold_audit_sha256": sha256_file(oof_dir / "fold_audit.json"),
            "outer_folds": {
                str(fold): audit for fold, audit in sorted(inner_audits.items())
            },
            "all_inner_query_clusters_excluded_from_reference_donor_pools": True,
        },
    )
    rows_path = output_dir / "oof_donor_reliability.jsonl"
    with rows_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in enriched:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    numeric_candidates = (
        "donor_ppsqm_mad",
        "donor_ppsqm_iqr",
        "donor_ppsqm_range_over_median",
        "donor_area_abs_log_ratio_median",
        "donor_area_within_10pct_share",
        "donor_bedroom_abs_difference_median",
        "donor_bedroom_exact_match_share",
        "donor_same_project_share",
        "donor_pairwise_geodistance_median_km",
        "donor_geodistance_coverage",
    )
    from scipy.stats import spearmanr

    correlations = {}
    for candidate in numeric_candidates:
        subset = [row for row in enriched if row.get(candidate) is not None]
        if len(subset) < 3:
            correlations[candidate] = {
                "n": len(subset),
                "reference_ape_rho": None,
                "abs_log_adjustment_rho": None,
            }
            continue
        x = [float(row[candidate]) for row in subset]
        y_ref = [float(row["reference_ape"]) for row in subset]
        y_adj = [abs(float(row["log_adjustment"])) for row in subset]
        ref_rho = spearmanr(x, y_ref).statistic
        adj_rho = spearmanr(x, y_adj).statistic
        correlations[candidate] = {
            "n": len(subset),
            "reference_ape_spearman_rho": float(ref_rho)
            if math.isfinite(ref_rho)
            else None,
            "abs_log_adjustment_spearman_rho": float(adj_rho)
            if math.isfinite(adj_rho)
            else None,
        }
    report = {
        "scope": "fold-safe outer OOF selected reference donor cells only",
        "n": len(enriched),
        "exact_donor_pool_checks": {
            "selected_cell_count_equals_support_for_all_rows": True,
            "median_ppsqm_matches_locked_reference_for_all_rows": True,
            "query_cluster_overlap_count": overlap_checks,
            "representative_policy": (
                "reference_features.representative_rows lexicographic "
                "(source_listing_id, observation_id) per cluster"
            ),
        },
        "nested_reference_audit_path": inner_audit_path.name,
        "nested_reference_audit_sha256": sha256_file(inner_audit_path),
        "geodistance_provenance": {
            "source": anchor.payload["dataset"]["strict_geo_path"],
            "coordinate_acceptance": (
                "coordinate_quality=valid; coordinate_resolution_status="
                "listing_valid; geo_coordinate_source=listing_valid; "
                "finite in-range lat/lon"
            ),
            "valid_pair_count": coordinate_pairs,
            "no_model_distance_proxy_substitution": True,
        },
        "correlations_descriptive_only": correlations,
        "limitations": [
            "Donor pool is the selected cell; broader parent cells are not mixed in.",
            "Spearman summaries are retrospective and unadjusted for city, project, "
            "area, or source confounding.",
            "Geodistance needs listing-valid provenance on both ends; "
            "no proxy is imputed.",
        ],
        "row_artifact": rows_path.name,
        "row_artifact_sha256": sha256_file(rows_path),
    }
    _json_write(output_dir / "donor_reliability_summary.json", report)
    return enriched, report


def compute_reference_perturbation(
    *, oof_dir: Path, output_dir: Path
) -> dict[str, Any]:
    """Apply coherent +/- reference log changes to saved fold-fitted states."""
    oof = read_oof(oof_dir / "oof_predictions.jsonl")
    by_id = {str(row["observation_id"]): row for row in oof}
    states = joblib.load(oof_dir / "fold_states.joblib")
    scenarios = {
        label: factor
        for label, factor in (
            ("minus10pct", 0.90),
            ("minus5pct", 0.95),
            ("plus5pct", 1.05),
            ("plus10pct", 1.10),
        )
    }
    outputs: dict[str, dict[str, float]] = defaultdict(dict)
    from avm.modeling.features.contracts import feature_contract

    # Numeric positions are pinned by the anchor contract.
    anchor = load_anchor(
        Path("configs/anchors/corrected_t00_20261010.toml"), repo_root=Path.cwd()
    )
    contract = feature_contract(anchor.payload)
    i_ppsqm = contract.numeric_columns.index("reference_ppsqm_log")
    i_total = contract.numeric_columns.index("area_times_reference_price_log")
    for fold_key, state in states.items():
        pipeline = state["pipeline"]
        raw = np.asarray(state["query_raw_matrix"], dtype=object)
        ids = list(map(str, state["query_ids"]))
        base_encoded = pipeline.named_steps["preprocess"].transform(raw)
        base_log_prediction = pipeline.named_steps["model"].predict(base_encoded)
        base_prediction = np.exp(base_log_prediction)
        for obs_id, prediction in zip(ids, base_prediction, strict=True):
            recorded = float(by_id[obs_id]["prediction_vnd"])
            if not math.isclose(
                float(prediction), recorded, rel_tol=1e-10, abs_tol=1e-6
            ):
                raise ValueError(f"Saved state base prediction mismatch for {obs_id}")
        for label, factor in scenarios.items():
            changed = raw.copy()
            shift = math.log(factor)
            changed[:, i_ppsqm] = [
                (float(value) + shift)
                if value is not None and math.isfinite(float(value))
                else value
                for value in changed[:, i_ppsqm]
            ]
            changed[:, i_total] = [
                (float(value) + shift)
                if value is not None and math.isfinite(float(value))
                else value
                for value in changed[:, i_total]
            ]
            encoded = pipeline.named_steps["preprocess"].transform(changed)
            pred = np.exp(pipeline.named_steps["model"].predict(encoded))
            if not np.isfinite(pred).all() or (pred <= 0).any():
                raise ValueError(
                    f"Invalid perturbed predictions for {label}, fold {fold_key}"
                )
            for obs_id, value in zip(ids, pred, strict=True):
                outputs[obs_id][label] = float(value)
    rows = []
    for obs_id, base in by_id.items():
        result = {
            "observation_id": obs_id,
            "fold": base["fold"],
            "fallback_level": base["fallback_level"],
            "support_cluster_count": base["support_cluster_count"],
            "baseline_prediction_vnd": base["prediction_vnd"],
        }
        for label, factor in scenarios.items():
            pred = outputs[obs_id][label]
            result[f"{label}_prediction_vnd"] = pred
            result[f"{label}_elasticity"] = math.log(
                pred / float(base["prediction_vnd"])
            ) / math.log(factor)
        rows.append(result)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / "oof_reference_perturbation.jsonl"
    with rows_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    overall = {}
    for label in scenarios:
        values = [float(row[f"{label}_elasticity"]) for row in rows]
        overall[label] = {
            "n": len(values),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p10": _percentile(values, 10),
            "p90": _percentile(values, 90),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    by_group = {}
    for group in ("fallback_level", "support_cluster_count"):
        values_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            values_by_group[str(row[group])].append(row)
        by_group[group] = {
            key: {
                label: {
                    "n": len(subset),
                    "mean": float(np.mean([r[f"{label}_elasticity"] for r in subset])),
                    "median": float(
                        np.median([r[f"{label}_elasticity"] for r in subset])
                    ),
                    "p10": _percentile([r[f"{label}_elasticity"] for r in subset], 10),
                    "p90": _percentile([r[f"{label}_elasticity"] for r in subset], 90),
                }
                for label in scenarios
            }
            for key, subset in sorted(values_by_group.items())
        }
    report = {
        "definition": "E_i(k)=[log(F_i(kR))-log(F_i(R))]/log(k)",
        "scenarios": scenarios,
        "coherent_transform": (
            "add log(k) to reference_ppsqm_log and "
            "area_times_reference_price_log; hold all else fixed; run the "
            "fold-fitted preprocessor and model"
        ),
        "baseline_prediction_match": True,
        "n": len(rows),
        "overall": overall,
        "by_fallback_and_support": by_group,
        "row_artifact": rows_path.name,
        "row_artifact_sha256": sha256_file(rows_path),
    }
    _json_write(output_dir / "reference_perturbation_summary.json", report)
    return report


def _encoded_to_logical(name: str, logical_order: list[str]) -> str:
    if name.startswith("district_missing__"):
        return "district_missing"
    import re

    match = re.search(r"x(\d+)", name)
    if not match:
        raise ValueError(f"Cannot map encoded feature to logical column: {name}")
    index = int(match.group(1))
    if index >= len(logical_order):
        raise ValueError(f"Encoded logical index out of range: {name}")
    return logical_order[index]


def compute_oof_grouped_shap(*, oof_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Compute fold-specific TreeSHAP contributions from saved OOF models only."""
    states = joblib.load(oof_dir / "fold_states.joblib")
    anchor = load_anchor(
        Path("configs/anchors/corrected_t00_20261010.toml"), repo_root=Path.cwd()
    )
    logical = list(feature_contract(anchor.payload).logical_order)
    from avm.modeling.geo_features_v3 import LOCATION_FIELDS, POI_FIELDS

    reference_fields = {
        "reference_ppsqm_log",
        "reference_support_clusters_log1p",
        "area_times_reference_price_log",
        "reference_fallback_level",
    }
    structural_fields = {"area_log", "bedrooms", "bathrooms"}
    geo_fields = set(LOCATION_FIELDS) | set(POI_FIELDS)
    cat_project_fields = {
        "project_cluster_count_log1p",
        "district",
        "city",
        "listing_floor",
        "listing_furniture",
        "listing_legal_status_claim",
        "listing_house_orientation",
        "listing_balcony_orientation",
        "district_missing",
        "area_basis",
        "project_id",
        "listing_building_tower",
    }
    groups: dict[str, set[str]] = {
        "reference": reference_fields,
        "structural": structural_fields,
        "GEO": geo_fields,
        "categorical_project": cat_project_fields,
        "missing_reliability": {
            "district_missing",
            "reference_support_clusters_log1p",
            "reference_fallback_level",
        },
    }
    if set.union(*groups.values()) != set(logical):
        raise ValueError("SHAP groups do not cover the complete logical feature set")
    core_blocks = [reference_fields, structural_fields, geo_fields, cat_project_fields]
    if set.union(*core_blocks) != set(logical):
        raise ValueError("Primary SHAP blocks must cover every logical feature")
    if any(
        left & right
        for index, left in enumerate(core_blocks)
        for right in core_blocks[index + 1 :]
    ):
        raise ValueError("Core SHAP blocks must be disjoint")
    group_phi_logical: dict[str, list[float]] = {name: [] for name in groups}
    logical_abs_sum: dict[str, float] = defaultdict(float)
    encoded_abs_sum: dict[str, float] = defaultdict(float)
    encoded_feature_sets: dict[str, set[str]] = {name: set() for name in groups}
    row_records = []
    additive_max_abs = 0.0
    for fold_key, state in states.items():
        pipeline = state["pipeline"]
        raw = np.asarray(state["query_raw_matrix"], dtype=object)
        encoded = pipeline.named_steps["preprocess"].transform(raw)
        names = list(state["encoded_names"])
        phi_all = pipeline.named_steps["model"].predict(encoded, pred_contrib=True)
        phi = np.asarray(phi_all[:, :-1], dtype=float)
        base = np.asarray(phi_all[:, -1], dtype=float)
        prediction_log = pipeline.named_steps["model"].predict(encoded)
        additive_max_abs = max(
            additive_max_abs,
            float(np.max(np.abs(phi.sum(axis=1) + base - prediction_log))),
        )
        if phi.shape[1] != len(names):
            raise ValueError("OOF SHAP encoded feature count mismatch")
        logical_by_encoded = [_encoded_to_logical(name, logical) for name in names]
        selected_by_group: dict[str, list[int]] = {}
        for group, fields in groups.items():
            selected = [
                j for j, source in enumerate(logical_by_encoded) if source in fields
            ]
            if group == "missing_reliability":
                selected = [
                    j
                    for j, name in enumerate(names)
                    if name.startswith("numeric_missing__")
                    or name.startswith("district_missing__")
                    or name.endswith("_UNKNOWN")
                    or logical_by_encoded[j] in fields
                ]
            selected_by_group[group] = selected
            if selected:
                encoded_abs_sum[group] += float(np.sum(np.abs(phi[:, selected])))
                encoded_feature_sets[group].update(names[j] for j in selected)
        ids = list(map(str, state["query_ids"]))
        for row_index, obs_id in enumerate(ids):
            row = {
                "observation_id": obs_id,
                "fold": int(fold_key),
                "base_value": float(base[row_index]),
            }
            row_logical = {}
            for logical_name in logical:
                row_logical[logical_name] = float(
                    sum(
                        phi[row_index, j]
                        for j, source in enumerate(logical_by_encoded)
                        if source == logical_name
                    )
                )
            for group, fields in groups.items():
                logical_fields = fields & set(logical)
                if group == "missing_reliability":
                    logical_fields = {
                        "district_missing",
                        "reference_support_clusters_log1p",
                        "reference_fallback_level",
                    }
                logical_abs_sum[group] += sum(
                    abs(row_logical[name]) for name in logical_fields
                )
            row["logical_grouped_shap"] = row_logical
            row_records.append(row)
            for group, selected in selected_by_group.items():
                group_phi_logical[group].append(float(np.sum(phi[row_index, selected])))
    if additive_max_abs > 1e-6:
        raise ValueError(f"OOF SHAP additivity failure: {additive_max_abs} > 1e-6")
    row_records.sort(key=lambda row: row["observation_id"])
    row_path = output_dir / "oof_grouped_shap.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)
    with row_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in row_records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    group_summary = {}
    for group in groups:
        signed_group_sum = group_phi_logical[group]
        group_summary[group] = {
            "mean_abs_sum_phi_block": float(np.mean(np.abs(signed_group_sum)))
            if signed_group_sum
            else None,
            "sum_mean_abs_encoded_phi": encoded_abs_sum[group] / len(row_records)
            if row_records
            else None,
            "sum_mean_abs_logical_phi": logical_abs_sum[group] / len(row_records)
            if row_records
            else None,
            "encoded_feature_name_count_union": len(encoded_feature_sets[group]),
        }
    report = {
        "method": (
            "LightGBM TreeSHAP pred_contrib using each OOF row's saved fold "
            "model and preprocessor"
        ),
        "scope": "corrected-T00 train-only Group-OOF; 4,072 rows",
        "units": "raw log asking-price model output; values are not percentages",
        "additivity_max_absolute_error": additive_max_abs,
        "mean_abs_sum_phi_block_definition": "mean_i(abs(sum_j_in_block(phi_ij)))",
        "sum_mean_abs_encoded_phi_definition": (
            "sum_j_in_block(mean_i(abs(phi_ij))) across encoded columns; "
            "fold-varying one-hot columns contribute zero where absent"
        ),
        "sum_mean_abs_logical_phi_definition": (
            "first sum encoded contributions into each anchor logical field per row; "
            "then sum the mean absolute grouped contribution across logical fields"
        ),
        "group_feature_membership": {
            key: sorted(value) for key, value in groups.items()
        },
        "groups_overlap": [
            "reference and missing_reliability overlap on support/fallback "
            "features and their indicators"
        ],
        "groups": group_summary,
        "reference_vs_structural_ratio_mean_abs_sum_phi": (
            group_summary["reference"]["mean_abs_sum_phi_block"]
            / group_summary["structural"]["mean_abs_sum_phi_block"]
            if group_summary["structural"]["mean_abs_sum_phi_block"]
            else None
        ),
        "limitations": [
            "Correlated reference inputs share attribution in model-dependent ways.",
            "SHAP is not causal importance or an intervention effect.",
            "Reference and missing/reliability groups overlap by definition.",
            "Fold encodings vary; groups use the anchor logical mapping.",
        ],
        "row_artifact": row_path.name,
        "row_artifact_sha256": sha256_file(row_path),
    }
    _json_write(output_dir / "grouped_shap_summary.json", report)
    return report


def run_full_reference_audit(
    *, repo_root: Path, anchor_path: Path, oof_dir: Path, output_dir: Path
) -> dict[str, Any]:
    """Assemble the A–H descriptive audit without any additional estimator fit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_rows = read_oof(oof_dir / "oof_predictions.jsonl")
    if len(base_rows) != 4072:
        raise ValueError("2B requires exactly 4,072 corrected-T00 OOF rows")
    audit_rows, donor_summary = enrich_donor_reliability(
        repo_root=repo_root,
        anchor_path=anchor_path,
        oof_dir=oof_dir,
        output_dir=output_dir,
    )
    tables = reference_dependence_tables(audit_rows)
    perturbation = compute_reference_perturbation(
        oof_dir=oof_dir, output_dir=output_dir
    )
    shap = compute_oof_grouped_shap(oof_dir=oof_dir, output_dir=output_dir)
    audit_rows.sort(key=lambda row: row["observation_id"])
    rows_path = output_dir / "oof_reference_audit.jsonl"
    with rows_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in audit_rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary = {
        "schema_version": "phase2-corrected-t00-reference-audit.v1",
        "anchor_id": "corrected_t00_20261010",
        "scope": "4,072 train-only frozen GroupKFold OOF; val/test excluded",
        "oof_predictions_sha256": sha256_file(oof_dir / "oof_predictions.jsonl"),
        "fold_audit_sha256": sha256_file(oof_dir / "fold_audit.json"),
        "reference_vs_final_and_correction": tables,
        "donor_reliability": donor_summary,
        "coherent_reference_perturbation": perturbation,
        "grouped_shap": shap,
        "row_artifact": rows_path.name,
        "row_artifact_sha256": sha256_file(rows_path),
        "additional_model_fits": 0,
    }
    _json_write(output_dir / "reference_audit_summary.json", summary)
    return summary
