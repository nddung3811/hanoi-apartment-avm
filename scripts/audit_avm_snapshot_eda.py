"""Report AVM distributions and drift on a fixed cluster-disjoint snapshot split."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

if __package__:
    from scripts.audit_avm_eda_leakage import audit, distribution, missing
else:
    from audit_avm_eda_leakage import audit, distribution, missing


def _part(rows_by_id, ids):
    return [rows_by_id[row_id] for row_id in ids]


def _drift(train, holdout):
    train_distribution = distribution(train)
    holdout_distribution = distribution(holdout)
    result = {}
    for field in ("price_vnd", "price_per_m2_vnd", "area_m2"):
        a = train_distribution[field].get("median")
        b = holdout_distribution[field].get("median")
        result[field] = {
            "train_median": a,
            "holdout_median": b,
            "holdout_to_train_ratio": b / a if a and b else None,
        }
    train_city = Counter(str(row.get("city") or "UNKNOWN") for row in train)
    holdout_city = Counter(str(row.get("city") or "UNKNOWN") for row in holdout)
    result["city_share"] = {
        city: {
            "train": train_city[city] / len(train),
            "holdout": holdout_city[city] / len(holdout),
        }
        for city in sorted(train_city.keys() | holdout_city.keys())
    }
    result["missing_train"] = missing(train)
    result["missing_holdout"] = missing(holdout)
    return result


def snapshot_eda(rows, cohort):
    by_id = {str(row["observation_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate observation IDs")
    result = audit(rows, include_temporal=False)
    result["schema_version"] = "avm-snapshot-eda-v1"
    result.pop("temporal_split_by_city")
    parts = cohort["partitions"]
    for variant, key in (("A_complete", "a_ids"), ("B_missing_allowed", "b_ids")):
        train = _part(by_id, parts["train"][key])
        validation = _part(by_id, parts["validation"][key])
        test = _part(by_id, parts["test"][key])
        result.setdefault("split_drift", {})[variant] = {
            "sizes": {
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
            },
            "validation_vs_train": _drift(train, validation),
            "test_vs_train": _drift(train, test),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    if cohort.get("input_sha256") != digest:
        parser.error("Cohort input SHA-256 does not match dataset")
    payload = json.loads(raw)
    rows = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        parser.error("Input JSON must contain a records list")
    result = snapshot_eda(rows, cohort)
    result["input_sha256"] = digest
    result["cohort_sha256"] = hashlib.sha256(args.cohort.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
