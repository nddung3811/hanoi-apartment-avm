"""Combine complete reviewed identity batches for one frozen dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "batdongsan-identity-review-v2"
ALLOWED_VERDICTS = {"MATCH", "DISTINCT", "POSSIBLE"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Expected records list: {path}")
    return records


def _pair(row: dict[str, Any]) -> tuple[str, str]:
    listing_ids = row.get("listing_ids")
    if not isinstance(listing_ids, list) or len(listing_ids) != 2:
        raise ValueError(f"Identity record needs two listing_ids: {listing_ids!r}")
    left, right = sorted(str(value) for value in listing_ids)
    if left == right:
        raise ValueError(f"Identity pair repeats one listing ID: {left}")
    return left, right


def build_review(
    queue_records: list[dict[str, Any]],
    reviewed_batches: list[list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate exact edge coverage and reject contradictory match components."""

    queue_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for row in queue_records:
        pair = _pair(row)
        if pair in queue_by_pair:
            raise ValueError(f"Duplicate pair in identity queue: {pair}")
        queue_by_pair[pair] = row

    decisions: dict[tuple[str, str], dict[str, Any]] = {}
    for batch in reviewed_batches:
        for row in batch:
            pair = _pair(row)
            if pair not in queue_by_pair:
                raise ValueError(f"Reviewed pair is not in the frozen queue: {pair}")
            if pair in decisions:
                raise ValueError(f"Duplicate reviewed pair: {pair}")
            verdict = row.get("verdict")
            if verdict not in ALLOWED_VERDICTS:
                raise ValueError(f"Invalid identity verdict for {pair}: {verdict!r}")
            reason = str(row.get("reason") or "").strip()
            if not reason:
                raise ValueError(f"Identity review requires a reason: {pair}")
            decisions[pair] = {
                "listing_ids": list(pair),
                "verdict": verdict,
                "reason": reason,
            }

    missing = sorted(queue_by_pair.keys() - decisions.keys())
    if missing:
        raise ValueError(f"Identity review misses {len(missing)} pairs: {missing[:5]}")

    parent = {
        listing_id: listing_id
        for pair in queue_by_pair
        for listing_id in pair
    }

    def root(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for pair, decision in decisions.items():
        if decision["verdict"] != "MATCH":
            continue
        left, right = root(pair[0]), root(pair[1])
        parent[max(left, right)] = min(left, right)

    contradictions = [
        {"listing_ids": list(pair), "verdict": decision["verdict"]}
        for pair, decision in decisions.items()
        if decision["verdict"] != "MATCH" and root(pair[0]) == root(pair[1])
    ]
    if contradictions:
        raise ValueError(
            "Non-MATCH edges fall inside a MATCH component: "
            f"{contradictions[:5]}"
        )

    rows = [decisions[pair] for pair in sorted(decisions)]
    verdict_counts = Counter(row["verdict"] for row in rows)
    component_sizes = Counter(root(listing_id) for listing_id in parent)
    matched_components = [size for size in component_sizes.values() if size > 1]
    report = {
        "queue_edges": len(queue_by_pair),
        "reviewed_edges": len(rows),
        "coverage": 1.0,
        "verdict_counts": dict(sorted(verdict_counts.items())),
        "listing_ids": len(parent),
        "matched_components": len(matched_components),
        "matched_listing_ids": sum(matched_components),
        "largest_matched_component": max(matched_components, default=0),
        "transitive_contradictions": 0,
    }
    return rows, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--review-batch", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {args.output}")

    rows, report = build_review(
        _records(args.queue),
        [_records(path) for path in args.review_batch],
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "queue_path": str(args.queue),
        "queue_sha256": _sha256(args.queue),
        "review_batch_paths": [str(path) for path in args.review_batch],
        "review_batch_sha256": {
            str(path): _sha256(path) for path in args.review_batch
        },
        "report": report,
        "records": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), **report}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
