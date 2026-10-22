"""Index safe identity aliases without decoding any covariate or label values."""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from data_v2_safe_loader import _decoded_string, _identity_value, _skip_value, _space

SOURCE = Path("data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json")
CONTRACT = Path("mentor_submission/avm_research_v1/data/contracts/partitions.json")
OUT = Path("reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001")
SPAN = OUT / "identity_spans_target_free.jsonl"
OUT_ROWS = OUT / "identity_alias_inventory_v2.jsonl"
OUT_SCOPE = OUT / "protected_scope_manifest_v2.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def decode_provenance_aliases(data: mmap.mmap, start: int) -> tuple[dict[str, str | None], int]:
    pos = _space(data, start)
    aliases: dict[str, str | None] = {}
    if data[pos] != ord("{"):
        return aliases, _skip_value(data, pos)
    pos = _space(data, pos + 1)
    if data[pos] == ord("}"):
        return aliases, pos + 1
    seen: set[str] = set()
    while True:
        key, pos = _decoded_string(data, pos)
        if key in seen:
            raise ValueError(f"duplicate_provenance_field:{key}")
        seen.add(key)
        pos = _space(data, pos)
        if data[pos] != ord(":"):
            raise ValueError("expected_provenance_colon")
        value_start = _space(data, pos + 1)
        if key in {"quality_listing_id", "quality_observation_id"}:
            value, pos = _identity_value(data, value_start)
            aliases[key] = value
        else:
            pos = _skip_value(data, value_start)
        pos = _space(data, pos)
        if data[pos] == ord("}"):
            return aliases, pos + 1
        if data[pos] != ord(","):
            raise ValueError("expected_provenance_separator")
        pos = _space(data, pos + 1)


def main() -> None:
    if OUT_ROWS.exists() or OUT_SCOPE.exists():
        raise FileExistsError("identity_alias_v2_output_exists_refuse_overwrite")
    source_hash = sha(SOURCE)
    contract_hash = sha(CONTRACT)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))["records"]
    protected = [r for r in contract if r["partition"] in {"validation", "test"}]
    protected_obs = {r["observation_id"] for r in protected}
    protected_listings = {r["source_listing_id"] for r in protected}
    protected_clusters = {r["property_cluster_id"] for r in protected}
    spans = [json.loads(line) for line in SPAN.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(spans) != 11495:
        raise ValueError("identity_span_count_mismatch")
    tmp_rows = OUT_ROWS.with_name(OUT_ROWS.name + ".tmp." + uuid.uuid4().hex)
    tmp_scope = OUT_SCOPE.with_name(OUT_SCOPE.name + ".tmp." + uuid.uuid4().hex)
    masked_count = 0
    nested_listing_matches: set[str] = set()
    nested_observation_matches: set[str] = set()
    with SOURCE.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data, tmp_rows.open("w", encoding="utf-8", newline="\n") as out:
        for record in spans:
            aliases: dict[str, str | None] = {}
            pos = _space(data, record["byte_start"] + 1)
            seen: set[str] = set()
            while data[pos] != ord("}"):
                key, pos = _decoded_string(data, pos)
                if key in seen:
                    raise ValueError(f"duplicate_top_level_field:{key}")
                seen.add(key)
                pos = _space(data, pos)
                if data[pos] != ord(":"):
                    raise ValueError("expected_record_colon")
                value_start = _space(data, pos + 1)
                if key == "provenance":
                    aliases, pos = decode_provenance_aliases(data, value_start)
                elif key in {"observation_id", "source_listing_id", "property_cluster_id"}:
                    _, pos = _identity_value(data, value_start)
                else:
                    pos = _skip_value(data, value_start)
                pos = _space(data, pos)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError("expected_record_separator")
                pos = _space(data, pos + 1)
            qlid = aliases.get("quality_listing_id")
            qoid = aliases.get("quality_observation_id")
            listing_hit = qlid in protected_listings if qlid else False
            obs_hit = qoid in protected_obs if qoid else False
            if listing_hit:
                nested_listing_matches.add(qlid)
            if obs_hit:
                nested_observation_matches.add(qoid)
            row_masked = (
                record["observation_id"] in protected_obs
                or record["source_listing_id"] in protected_listings
                or record["property_cluster_id"] in protected_clusters
                or listing_hit or obs_hit
            )
            masked_count += int(row_masked)
            out.write(json.dumps({
                "record_index": record["record_index"], "observation_id": record["observation_id"],
                "source_listing_id": record["source_listing_id"], "property_cluster_id": record["property_cluster_id"],
                "provenance_quality_listing_id": qlid, "provenance_quality_observation_id": qoid,
                "heldout_masked": row_masked,
            }, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    scope = {
        "schema_version": "avm.protected-scope-manifest.v2",
        "source_path": SOURCE.as_posix(), "source_sha256": source_hash, "source_bytes": SOURCE.stat().st_size,
        "partition_contract_path": CONTRACT.as_posix(), "partition_contract_sha256": contract_hash,
        "partition_rule": "validation_or_test", "protected_observation_ids": sorted(protected_obs),
        "protected_listing_ids": sorted(protected_listings), "protected_property_cluster_ids": sorted(protected_clusters),
        "protected_provenance_listing_aliases": sorted(nested_listing_matches),
        "protected_provenance_observation_aliases": sorted(nested_observation_matches),
        "protected_contract_observation_rows": len(protected), "protected_source_records_after_nested_alias_union": masked_count,
        "source_row_protection_rule": "top-level observation OR listing OR cluster OR nested provenance quality listing/observation alias",
        "identity_only_nested_alias_decode_count": sum(1 for r in spans),
        "target_decode_count": 0, "raw_text_or_evidence_decode_count": 0,
    }
    tmp_scope.write_text(json.dumps(scope, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if any(p.exists() for p in (OUT_ROWS, OUT_SCOPE)):
        raise FileExistsError("identity_alias_v2_output_appeared_before_commit")
    os.replace(tmp_rows, OUT_ROWS)
    os.replace(tmp_scope, OUT_SCOPE)
    print(json.dumps({"status": "PASS", "records": len(spans), "masked": masked_count,
        "nested_listing_aliases_matching": len(nested_listing_matches),
        "nested_observation_aliases_matching": len(nested_observation_matches),
        "identity_alias_inventory_sha256": sha(OUT_ROWS), "protected_scope_sha256": sha(OUT_SCOPE)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
