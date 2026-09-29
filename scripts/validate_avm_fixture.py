"""Exercise temporal, cluster and low-support validation on synthetic data."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from avm.modeling.baselines import (
    ModelRow,
    district_median_unit_prices,
    evaluate_predictions,
    global_median_unit_price,
    predict_district_median,
    predict_unit_price_baseline,
)
from avm.modeling.offline_experiment import (
    ExperimentRow,
    run_offline_experiment,
    temporal_cluster_split,
)


def _fixture() -> tuple[ExperimentRow, ...]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for index in range(80):
        rows.append(
            ExperimentRow(
                observation_id=f"fixture-{index}",
                source="fixture",
                source_listing_id=f"listing-{index}",
                property_cluster_id=f"property-{index}",
                observed_at=start + timedelta(days=index),
                avm_eligibility="clean",
                target_quality="clean",
                asking_price_vnd=(
                    int((55 + index % 20) * (50_000_000 + index % 5 * 4_000_000))
                ),
                area_m2=float(55 + index % 20),
                bedrooms=1 + index % 3,
                bathrooms=1 + index % 2,
                district="District A" if index % 2 else "District B",
                city="Hanoi",
                observed_at_provenance="fixture_known_time",
            )
        )
    return tuple(rows)


def _baseline_rows(rows: tuple[ExperimentRow, ...]) -> tuple[ModelRow, ...]:
    return tuple(
        ModelRow(
            source_listing_id=row.source_listing_id,
            district=row.district or "UNKNOWN",
            area_m2=float(row.area_m2),
            bedrooms=int(row.bedrooms),
            bathrooms=int(row.bathrooms),
            asking_price_vnd=int(row.asking_price_vnd),
        )
        for row in rows
    )


def main() -> int:
    rows = _fixture()
    model_report, split_artifact = run_offline_experiment(
        rows,
        models=(
            "B0_global_median_unit_price",
            "B1_district_median_unit_price",
            "B2_ridge_log_price",
        ),
    )
    split = temporal_cluster_split(rows)
    train = _baseline_rows(split["train"])
    test = _baseline_rows(split["test"])
    global_unit = global_median_unit_price(train)
    district_units = district_median_unit_prices(train)
    unseen_city = _baseline_rows(
        tuple(
            replace(row, city="Ho Chi Minh City", district="Unseen District")
            for row in rows[-12:]
        )
    )
    unseen_project = test[-8:]
    payload = {
        "schema_version": "avm-validation-fixture-v1",
        "fixture_only": True,
        "rows": len(rows),
        "main_temporal_cluster_split": split_artifact,
        "model_comparison": model_report,
        "ablation_location": {
            "global_median_no_district": evaluate_predictions(
                test, predict_unit_price_baseline(test, unit_price=global_unit)
            ),
            "district_median": evaluate_predictions(
                test,
                predict_district_median(
                    test, district_medians=district_units, global_median=global_unit
                ),
            ),
        },
        "stress_tests": {
            "unseen_project": evaluate_predictions(
                unseen_project,
                predict_unit_price_baseline(unseen_project, unit_price=global_unit),
            ),
            "unseen_city_global_fallback": evaluate_predictions(
                unseen_city,
                predict_unit_price_baseline(unseen_city, unit_price=global_unit),
            ),
        },
        "limitations": [
            "Synthetic fixture checks wiring and leakage guards, not real accuracy.",
            "GEO, project metadata and history ablations need gated real features.",
        ],
    }
    output = Path("reports/avm/validation_fixture_v1.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
