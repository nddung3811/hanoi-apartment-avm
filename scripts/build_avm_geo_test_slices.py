"""Build winner test slices by GEO coordinate status and city."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric(items: list[dict]) -> dict:
    actual = [float(item["actual_price_vnd"]) for item in items]
    predicted = [float(item["predicted_price_vnd"]) for item in items]
    ape = [
        abs(pred - truth) / truth * 100
        for pred, truth in zip(predicted, actual, strict=True)
    ]
    ae = [
        abs(pred - truth) for pred, truth in zip(predicted, actual, strict=True)
    ]
    mean_actual = sum(actual) / len(actual) if actual else math.nan
    ss_tot = sum((value - mean_actual) ** 2 for value in actual)
    ss_res = sum(
        (truth - pred) ** 2 for truth, pred in zip(actual, predicted, strict=True)
    )
    return {
        "N": len(items),
        "mape_pct": sum(ape) / len(ape) if ape else None,
        "mae_vnd": sum(ae) / len(ae) if ae else None,
        "r2": 1 - ss_res / ss_tot if ss_tot else None,
        "within_10_percent": sum(value <= 10 for value in ape) / len(ape) * 100
        if ape
        else None,
        "within_20_percent": sum(value <= 20 for value in ape) / len(ape) * 100
        if ape
        else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--adapted-view", required=True, type=Path)
    parser.add_argument("--overlay", required=True, type=Path)
    parser.add_argument("--winner-feature-set", required=True)
    parser.add_argument("--winner-family", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = read(args.adapted_view)["records"]
    overlay = read(args.overlay)["records"]
    geo_by_id = {item["observation_id"]: item for item in overlay}
    base_by_id = {item["observation_id"]: item for item in rows}
    selected: list[dict] = []
    for line in args.predictions.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if (
            item.get("feature_set") == args.winner_feature_set
            and item.get("model_family") == args.winner_family
            and item.get("variant") == "B_missing_allowed"
            and item.get("partition") == "test_B_all_rows"
        ):
            observation_id = item["observation_id"]
            geo = geo_by_id[observation_id]
            base = base_by_id[observation_id]
            item["geo_coordinate_status"] = (
                geo.get("geo_coordinate", {}).get("coordinate_resolution_status")
                or "missing"
            )
            item["city"] = base.get("city") or "UNKNOWN"
            selected.append(item)
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in selected:
        groups[f"coordinate_status:{item['geo_coordinate_status']}"].append(item)
        groups[f"city:{item['city']}"] .append(item)
    result = {
        "schema_version": "avm-feature-geo-test-slices-v1",
        "status": "diagnostic_test_slice",
        "winner": {
            "feature_set": args.winner_feature_set,
            "model_family": args.winner_family,
            "variant": "B_missing_allowed",
        },
        "selection_target_values_used": 0,
        "groups": {
            name: {
                "metrics": metric(items),
                "observation_ids": [item["observation_id"] for item in items],
            }
            for name, items in sorted(groups.items())
        },
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
