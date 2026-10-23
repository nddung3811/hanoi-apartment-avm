"""Demonstrate the offline experiment with generated apartment observations."""

import json
from datetime import UTC, datetime, timedelta

from avm.modeling.offline_experiment import ExperimentRow, run_offline_experiment


def synthetic_rows() -> tuple[ExperimentRow, ...]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for index in range(60):
        district = ("District A", "District B", "District C")[index % 3]
        area = 45 + (index * 7) % 80
        price_per_m2 = 55_000_000 + index % 3 * 8_000_000
        asking_price = round(area * price_per_m2 * (1 + (index % 5 - 2) / 100))
        rows.append(
            ExperimentRow(
                observation_id=f"observation-{index}",
                source="synthetic",
                source_listing_id=f"listing-{index}",
                property_cluster_id=f"property-{2 if index == 58 else index}",
                observed_at=start + timedelta(days=index),
                avm_eligibility="clean",
                target_quality="clean",
                asking_price_vnd=asking_price,
                area_m2=float(area),
                bedrooms=1 + area // 40,
                bathrooms=1 + area // 80,
                district=district,
                city="Hanoi",
            )
        )
    return tuple(rows)


def main() -> None:
    report, split = run_offline_experiment(
        synthetic_rows(), models=("B1_district_median_unit_price", "B4_random_forest")
    )
    print(
        json.dumps(
            {
                "dataset": "synthetic",
                "split_sizes": report["split_sizes"],
                "purged_train_rows": split["purged_train_rows"],
                "selected_model": report["selected_model"],
                "test_metrics": report["test_metrics_selected_model_only"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
