"""Offline EDA and leakage-aware diagnostic experiment on gated observations."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from avm.modeling.baselines import (
    ModelRow,
    district_median_unit_prices,
    evaluate_predictions,
    global_median_unit_price,
    predict_district_median,
    predict_unit_price_baseline,
)
from avm.modeling.model_adapters import (
    MODEL_NAMES,
    model_availability,
    predict_learned,
)

REQUIRED_COLUMNS = (
    "observation_id",
    "source",
    "source_listing_id",
    "property_cluster_id",
    "observed_at",
    "avm_eligibility",
    "target_quality",
    "asking_price_vnd",
    "area_m2",
    "bedrooms",
    "bathrooms",
    "district",
)
OPTIONAL_COLUMNS = ("city", "observed_at_provenance")
MODEL_FEATURES = ("area_m2", "bedrooms", "bathrooms", "district")


@dataclass(frozen=True, slots=True)
class ExperimentRow:
    observation_id: str
    source: str
    source_listing_id: str
    property_cluster_id: str | None
    observed_at: datetime
    avm_eligibility: str
    target_quality: str
    asking_price_vnd: int | None
    area_m2: float | None
    bedrooms: int | None
    bathrooms: int | None
    district: str | None
    city: str | None = None
    observed_at_provenance: str | None = None


def load_experiment_rows(path: Path | str) -> tuple[ExperimentRow, ...]:
    """Read a gated JSON/Parquet dataset without loading target-bearing text."""

    source = Path(path)
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        records = payload.get("records") if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError("JSON input must be a list or contain a records list")
        raw_rows = records
    elif source.suffix.lower() == ".parquet":
        with duckdb.connect() as connection:
            relation = connection.execute(
                "SELECT * FROM read_parquet(?) LIMIT 0", [str(source)]
            )
            present = {column[0] for column in relation.description}
            missing = set(REQUIRED_COLUMNS) - present
            if missing:
                raise ValueError(f"Missing required columns: {sorted(missing)}")
            names = [
                *REQUIRED_COLUMNS,
                *(name for name in OPTIONAL_COLUMNS if name in present),
            ]
            columns = ", ".join(
                'CAST("observed_at" AS VARCHAR) AS "observed_at"'
                if name == "observed_at"
                else f'"{name}"'
                for name in names
            )
            values = connection.execute(
                f"SELECT {columns} FROM read_parquet(?)", [str(source)]
            ).fetchall()
        raw_rows = [dict(zip(names, values_row, strict=True)) for values_row in values]
    else:
        raise ValueError("Input must be .json or .parquet")

    result: list[ExperimentRow] = []
    ids: set[str] = set()
    clusters_by_listing: dict[tuple[str, str], str] = {}
    for index, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            raise ValueError(f"Row {index} is not an object")
        missing = set(REQUIRED_COLUMNS) - row.keys()
        if missing:
            raise ValueError(f"Row {index} missing columns: {sorted(missing)}")
        observation_id = _required_text(row["observation_id"], "observation_id")
        if observation_id in ids:
            raise ValueError(f"Duplicate observation_id: {observation_id}")
        ids.add(observation_id)
        parsed = ExperimentRow(
            observation_id=observation_id,
            source=_required_text(row["source"], "source"),
            source_listing_id=_required_text(
                row["source_listing_id"], "source_listing_id"
            ),
            property_cluster_id=_optional_text(row["property_cluster_id"]),
            observed_at=_timestamp(row["observed_at"]),
            avm_eligibility=_required_text(
                row["avm_eligibility"], "avm_eligibility"
            ).casefold(),
            target_quality=_required_text(
                row["target_quality"], "target_quality"
            ).casefold(),
            asking_price_vnd=_optional_int(row["asking_price_vnd"]),
            area_m2=_optional_float(row["area_m2"]),
            bedrooms=_optional_int(row["bedrooms"]),
            bathrooms=_optional_int(row["bathrooms"]),
            district=_optional_text(row["district"]),
            city=_optional_text(row.get("city")),
            observed_at_provenance=_optional_text(row.get("observed_at_provenance")),
        )
        listing_key = (parsed.source, parsed.source_listing_id)
        previous_cluster = clusters_by_listing.get(listing_key)
        if (
            parsed.property_cluster_id is not None
            and previous_cluster is not None
            and previous_cluster != parsed.property_cluster_id
        ):
            raise ValueError(
                "Same source listing has conflicting property_cluster_id values"
            )
        if parsed.property_cluster_id is not None:
            clusters_by_listing[listing_key] = parsed.property_cluster_id
        result.append(parsed)
    if not result:
        raise ValueError("Input dataset is empty")
    return tuple(result)


def eda_report(rows: tuple[ExperimentRow, ...]) -> dict[str, Any]:
    """Summarize coverage and target distributions without row-level content."""

    candidates = [row for row in rows if _is_clean(row)]
    ready = [row for row in candidates if _model_ready(row)]
    cluster_counts = Counter(
        row.property_cluster_id for row in rows if row.property_cluster_id
    )
    district_counts = Counter(row.district for row in ready if row.district)
    return {
        "rows": len(rows),
        "observed_at_range_utc": {
            "first": min(row.observed_at for row in rows).isoformat(),
            "last": max(row.observed_at for row in rows).isoformat(),
        },
        "source_counts": dict(sorted(Counter(row.source for row in rows).items())),
        "city_counts": dict(
            sorted(Counter(row.city or "UNKNOWN" for row in rows).items())
        ),
        "eligibility_counts": dict(
            sorted(Counter(row.avm_eligibility for row in rows).items())
        ),
        "target_quality_counts": dict(
            sorted(Counter(row.target_quality for row in rows).items())
        ),
        "clean_candidates": len(candidates),
        "model_ready_rows": len(ready),
        "distinct_property_clusters": len(cluster_counts),
        "clusters_with_multiple_observations": sum(
            count > 1 for count in cluster_counts.values()
        ),
        "top_district_counts_model_ready": dict(district_counts.most_common(20)),
        "missing_core_among_clean": {
            field: sum(getattr(row, field) is None for row in candidates)
            for field in ("asking_price_vnd", *MODEL_FEATURES)
        },
        "target_vnd": _quantiles(
            [
                float(row.asking_price_vnd)
                for row in ready
                if row.asking_price_vnd is not None
            ]
        ),
        "area_m2": _quantiles(
            [float(row.area_m2) for row in ready if row.area_m2 is not None]
        ),
        "price_per_m2_vnd": _quantiles(
            [
                row.asking_price_vnd / row.area_m2
                for row in ready
                if row.asking_price_vnd is not None and row.area_m2 is not None
            ]
        ),
    }


def prepare_model_rows(rows: tuple[ExperimentRow, ...]) -> tuple[ExperimentRow, ...]:
    """Fail closed on missing cluster identity; exclude unready targets/features."""

    candidates = tuple(row for row in rows if _is_clean(row))
    if any(not row.property_cluster_id for row in candidates):
        raise ValueError("Clean rows require property_cluster_id before splitting")
    ready = tuple(row for row in candidates if _model_ready(row))
    if len({row.observation_id for row in ready}) != len(ready):
        raise ValueError("Model-ready observation IDs must be unique")
    cities = {row.city for row in ready}
    if len(cities) > 1:
        raise ValueError("Modeling requires a single-city input cohort")
    if len(ready) < 6:
        raise ValueError("At least six model-ready observations are required")
    return ready


def temporal_cluster_split(
    rows: tuple[ExperimentRow, ...],
    *,
    validation_share: float = 0.15,
    test_share: float = 0.15,
) -> dict[str, Any]:
    """Chronological holdouts, purging a cluster from every earlier partition."""

    if not 0 < validation_share < 1 or not 0 < test_share < 1:
        raise ValueError("Holdout shares must be between 0 and 1")
    if validation_share + test_share >= 1:
        raise ValueError("Holdout shares must sum to less than one")
    ordered = sorted(rows, key=lambda row: (row.observed_at, row.observation_id))
    validation_index = int(len(ordered) * (1 - validation_share - test_share))
    test_index = int(len(ordered) * (1 - test_share))
    validation_start = ordered[validation_index].observed_at
    test_start = ordered[test_index].observed_at
    if validation_start >= test_start:
        raise ValueError("Distinct validation and test timestamps are required")
    raw_train = [row for row in ordered if row.observed_at < validation_start]
    raw_validation = [
        row for row in ordered if validation_start <= row.observed_at < test_start
    ]
    test = [row for row in ordered if row.observed_at >= test_start]
    test_clusters = {row.property_cluster_id for row in test}
    validation = [
        row for row in raw_validation if row.property_cluster_id not in test_clusters
    ]
    later_clusters = test_clusters | {row.property_cluster_id for row in validation}
    train = [row for row in raw_train if row.property_cluster_id not in later_clusters]
    if not train or not validation or not test:
        raise ValueError("Temporal cluster split has an empty partition after purge")
    return {
        "train": tuple(train),
        "validation": tuple(validation),
        "test": tuple(test),
        "validation_start": validation_start,
        "test_start": test_start,
        "purged_train_rows": len(raw_train) - len(train),
        "purged_validation_rows": len(raw_validation) - len(validation),
    }


def run_offline_experiment(
    rows: tuple[ExperimentRow, ...],
    *,
    seed: int = 42,
    models: tuple[str, ...] | None = None,
    validation_share: float = 0.15,
    test_share: float = 0.15,
    split_manifest: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select on validation only, refit the winner, then evaluate test once."""

    requested = MODEL_NAMES if models is None else models
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("Select at least one distinct model")
    if any(
        row.observed_at_provenance == "snapshot_file_mtime_provisional" for row in rows
    ):
        raise ValueError(
            "Temporal validation requires trusted acquisition timestamps; "
            "snapshot file mtime is provisional"
        )
    model_status = model_availability(requested)
    available = tuple(
        name for name in requested if model_status[name]["status"] == "available"
    )
    if not available:
        raise ValueError("No requested model is available; install optional ML extras")
    ready = prepare_model_rows(rows)
    split = temporal_cluster_split(
        ready, validation_share=validation_share, test_share=test_share
    )
    split_artifact = freeze_split_manifest(
        ready, validation_share=validation_share, test_share=test_share
    )
    if split_manifest is not None and split_manifest != split_artifact:
        raise ValueError(
            "Split manifest does not match the input cohort or split protocol"
        )
    train = _as_baseline_rows(split["train"])
    validation = _as_baseline_rows(split["validation"])
    test = _as_baseline_rows(split["test"])

    validation_metrics = {
        name: evaluate_predictions(
            validation, _predict_named(name, train, validation, seed=seed)
        )
        for name in available
    }
    winner = min(available, key=lambda name: validation_metrics[name]["mae_vnd"])
    final_predictions = _predict_named(winner, train + validation, test, seed=seed)
    test_metrics = evaluate_predictions(test, final_predictions)
    report = {
        "requested_split_shares": split_artifact["requested_split_shares"],
        "cohort_sha256": split_artifact["cohort_sha256"],
        "split_manifest_reused": split_manifest is not None,
        "schema_version": "avm-offline-experiment-v1",
        "seed": seed,
        "target": "total apartment asking price, not transaction price",
        "feature_columns": list(MODEL_FEATURES),
        "requested_models": list(requested),
        "model_status": model_status,
        "evaluated_models": list(available),
        "model_ready_rows": len(ready),
        "split_sizes": {
            part: len(split[part]) for part in ("train", "validation", "test")
        },
        "validation_models": validation_metrics,
        "selected_model": winner,
        "selection_metric": "validation MAE VND",
        "test_metrics_selected_model_only": test_metrics,
        "test_evaluations": 1,
        "limitations": [
            "Only total asking prices with explicit clean target/eligibility are used.",
            "Only core features are enabled; GEO/history/project ablations "
            "require separate gates.",
            "Temporal validity depends on trustworthy observed_at and "
            "property_cluster_id.",
        ],
    }
    return report, split_artifact


def freeze_split_manifest(
    rows: tuple[ExperimentRow, ...],
    *,
    validation_share: float = 0.15,
    test_share: float = 0.15,
) -> dict[str, Any]:
    """Describe a deterministic split without fitting or inspecting model scores."""
    if any(
        row.observed_at_provenance == "snapshot_file_mtime_provisional" for row in rows
    ):
        raise ValueError("Temporal validation requires trusted acquisition timestamps")
    ready = prepare_model_rows(rows)
    split = temporal_cluster_split(
        ready, validation_share=validation_share, test_share=test_share
    )
    cohort = [asdict(row) for row in sorted(ready, key=lambda row: row.observation_id)]
    cohort_json = json.dumps(cohort, sort_keys=True, default=str, allow_nan=False)
    return {
        "schema_version": "avm-temporal-cluster-split-v1",
        "cohort_sha256": hashlib.sha256(cohort_json.encode("utf-8")).hexdigest(),
        "requested_split_shares": {
            "train": 1 - validation_share - test_share,
            "validation": validation_share,
            "test": test_share,
        },
        "strategy": "chronological validation/test; earlier property clusters purged",
        "validation_start_utc": split["validation_start"].isoformat(),
        "test_start_utc": split["test_start"].isoformat(),
        "train_ids": [row.observation_id for row in split["train"]],
        "validation_ids": [row.observation_id for row in split["validation"]],
        "test_ids": [row.observation_id for row in split["test"]],
        "purged_train_rows": split["purged_train_rows"],
        "purged_validation_rows": split["purged_validation_rows"],
    }


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _predict_named(
    name: str, train: tuple[ModelRow, ...], holdout: tuple[ModelRow, ...], *, seed: int
) -> list[float]:
    if name == "B0_global_median_unit_price":
        return predict_unit_price_baseline(
            holdout, unit_price=global_median_unit_price(train)
        )
    if name == "B1_district_median_unit_price":
        return predict_district_median(
            holdout,
            district_medians=district_median_unit_prices(train),
            global_median=global_median_unit_price(train),
        )
    return predict_learned(name, train, holdout, seed=seed)


def _as_baseline_rows(rows: tuple[ExperimentRow, ...]) -> tuple[ModelRow, ...]:
    return tuple(
        ModelRow(
            source_listing_id=row.observation_id,
            district=row.district or "",
            area_m2=float(row.area_m2),
            bedrooms=int(row.bedrooms),
            bathrooms=int(row.bathrooms),
            asking_price_vnd=int(row.asking_price_vnd),
        )
        for row in rows
    )


def _model_ready(row: ExperimentRow) -> bool:
    return (
        row.asking_price_vnd is not None
        and row.asking_price_vnd > 0
        and row.area_m2 is not None
        and math.isfinite(row.area_m2)
        and row.area_m2 > 0
        and row.bedrooms is not None
        and 0 <= row.bedrooms <= 10
        and row.bathrooms is not None
        and 0 <= row.bathrooms <= 10
        and bool(row.district)
    )


def _is_clean(row: ExperimentRow) -> bool:
    return row.avm_eligibility == "clean" and row.target_quality == "clean"


def _quantiles(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
        }
    ordered = sorted(values)

    def pick(fraction: float) -> float:
        return ordered[round((len(ordered) - 1) * fraction)]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p25": pick(0.25),
        "median": pick(0.5),
        "p75": pick(0.75),
        "max": ordered[-1],
    }


def _required_text(value: Any, field: str) -> str:
    result = _optional_text(value)
    if result is None:
        raise ValueError(f"{field} must be non-empty")
    return result


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value).strip()
    return result or None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean is not a numeric value")
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"Expected an integer, got {value!r}")
    return int(number)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean is not a numeric value")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Numeric fields must be finite")
    return number


def _timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("observed_at must be an ISO timestamp")
    if parsed.tzinfo is None:
        raise ValueError("observed_at must include a timezone")
    return parsed.astimezone(UTC)
