"""Audit price/area source evidence for every frozen observation above 20bn."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from avm.parsing.batdongsan import BatdongsanDetailParser
from avm.parsing.normalization import normalize_area, normalize_price
from avm.parsing.quality import extract_area_mentions
from scripts.run_apartment_pipeline_update import sha, write
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.tune_u1_validation import validate_manifest

CORPUS = "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"


def numeric_equal(first, second, tolerance=1e-6):
    return (
        first is not None
        and second is not None
        and abs(float(first) - float(second)) <= tolerance
    )


def source_flags(row, source, parsed):
    """Generate review flags, never authorize a correction from flags alone."""
    flags = []
    if parsed is None:
        return ["missing_snapshot"]
    if source.get("observation_type") == "extracted_unit":
        unit = source.get("unit_tuple") or {}
        if not numeric_equal(row["asking_price_vnd"], unit.get("price_vnd")):
            flags.append("unit_price_conflict")
        if not numeric_equal(row["area_m2"], unit.get("area_m2")):
            flags.append("unit_area_conflict")
        if not unit.get("evidence"):
            flags.append("unit_evidence_missing")
        else:
            evidence = " ".join(unit["evidence"].lower().split())
            body = " ".join((parsed.description or "").lower().split())
            if evidence not in body:
                flags.append("unit_evidence_not_in_snapshot")
            # Some legacy tuples collapse a price/area interval to its endpoint.
            # Even a matching endpoint cannot establish an individual asking price.
            interval = (
                r"\d+(?:[.,]\d+)?\s*(?:[-–—]|đến|tới|\s)\s*"
                r"\d+(?:[.,]\d+)?\s*"
            )
            if re.search(
                r"(?:giá|:)\s*" + interval + r"(?:tỷ|tỉ)\b", evidence
            ) or re.search(
                r"(?:diện tích|dt|,)\s*" + interval + r"(?:m²|m2)\b", evidence
            ):
                flags.append("unit_interval_requires_review")
    else:
        if not numeric_equal(row["asking_price_vnd"], parsed.asking_price_vnd):
            flags.append("header_price_conflict")
        if not numeric_equal(row["area_m2"], parsed.area_m2):
            flags.append("header_area_conflict")
        if parsed.multi_unit_listing:
            flags.append("multi_unit_without_own_pair")
    if "proxy" in str(source.get("observation_type")):
        flags.append("proxy_pair_requires_review")
    title_areas = [
        normalize_area(text).value_m2
        for text in extract_area_mentions(parsed.title or "")
    ]
    if title_areas and not any(
        numeric_equal(row["area_m2"], value) for value in title_areas
    ):
        flags.append("title_area_disagrees")
    return flags


def audit(data_root, manifest_path, output):
    data_root = data_root.resolve()
    rows, _, _, hashes = load_historical_cohort(data_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(rows, manifest, hashes)
    partitions = {
        oid: name for name, ids in manifest["partitions"].items() for oid in ids
    }
    corpus_path = data_root / CORPUS
    corpus = {
        row["observation_id"]: row
        for row in json.loads(corpus_path.read_text(encoding="utf-8"))["records"]
    }
    parser, cache, records = BatdongsanDetailParser(), {}, []
    for row in rows:
        if row["asking_price_vnd"] < 20e9:
            continue
        oid = str(row["observation_id"])
        source = corpus.get(oid, {})
        relative = (source.get("provenance") or {}).get("raw_snapshot_path")
        path = (data_root / relative).resolve() if relative else None
        if path is not None and not path.is_relative_to(data_root):
            raise ValueError("Snapshot path escapes the data root")
        if path is not None and path.is_file() and str(path) not in cache:
            cache[str(path)] = (
                parser.parse(
                    path.read_bytes(),
                    url="https://batdongsan.com.vn/pr" + str(row["source_listing_id"]),
                ),
                sha(path),
            )
        parsed, snapshot_hash = cache.get(str(path), (None, None))
        flags = source_flags(row, source, parsed)
        evidence = str((source.get("unit_tuple") or {}).get("evidence") or "")
        title_prices = []
        if parsed:
            for match in re.finditer(
                r"\d+(?:[.,]\d+)?\s*(?:tỷ|tỉ|triệu)\b",
                parsed.title or "",
                flags=re.IGNORECASE,
            ):
                price = normalize_price(match.group()).value_vnd
                if price is not None:
                    title_prices.append(price)
            if title_prices and not any(
                numeric_equal(row["asking_price_vnd"], value) for value in title_prices
            ):
                flags.append("title_price_disagrees")
        records.append(
            {
                "observation_id": oid,
                "partition": partitions[oid],
                "listing_id": str(row["source_listing_id"]),
                "price_vnd": row["asking_price_vnd"],
                "area_m2": row["area_m2"],
                "kind": source.get("observation_type"),
                "snapshot": relative,
                "snapshot_sha256": snapshot_hash,
                "flags": flags,
                "header_price_vnd": parsed.asking_price_vnd if parsed else None,
                "header_area_m2": parsed.area_m2 if parsed else None,
                "title_prices_vnd": title_prices,
                "unit_evidence": evidence,
                "unit_price_vnd": (source.get("unit_tuple") or {}).get("price_vnd"),
                "unit_area_m2": (source.get("unit_tuple") or {}).get("area_m2"),
                "decision": "pending_manual_review" if flags else "fields_agree",
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    write(
        output / "source_audit.json",
        {
            "manifest_sha256": sha(manifest_path),
            "corpus_sha256": sha(corpus_path),
            "source_sha256": hashes,
            "records": records,
        },
    )
    summary = {
        "total": len(records),
        "partitions": dict(Counter(r["partition"] for r in records)),
        "flags": dict(Counter(flag for row in records for flag in row["flags"])),
        "fields_agree_without_flags": sum(not row["flags"] for row in records),
        "manual_review_required": sum(bool(row["flags"]) for row in records),
        "numeric_corrections_applied": 0,
        "scope": "Saved source consistency only; not verification of market value",
    }
    write(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "split-manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    audit(args.data_root, args.split_manifest, args.output)


if __name__ == "__main__":
    main()
