from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT
    / "reports/avm/round2_extension/run_20261012/new_clean_semantic_audit_attempt_001"
)
MANIFEST = BASE / "sample_manifest.json"
MATERIALIZED = (
    ROOT
    / "reports/avm/data_v2/run_20261012/materialization_v1"
    / "eligible_development_records.jsonl"
)
OUTPUT = BASE / "selected_price_area_sidecar.jsonl"
RECEIPT = BASE / "selected_price_area_receipt.json"
IDENTITY_RE = re.compile(r'"observation_id"\s*:\s*"([^"\\]+)"')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if OUTPUT.exists() or RECEIPT.exists():
        raise FileExistsError("append_only_selected_price_area_exists")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    selected: dict[str, dict[str, Any]] = {}
    for row in manifest["query_ids_and_strata"]:
        selected[row["observation_id"]] = {
            "review_role": "query",
            "population_group": row["population_group"],
            "fold_id": row["fold_id"],
            "selection_stratum": row["selection_stratum"],
        }
    for row in manifest["controls"]:
        selected[row["observation_id"]] = {
            "review_role": "matched_control",
            "population_group": row["population_group"],
            "fold_id": row["fold_id"],
            "selection_stratum": None,
        }
    if len(selected) != 77:
        raise ValueError("selected_identity_count_mismatch")

    expected_materialized_sha = manifest["structured_semantic_evidence_sources"][
        "safe_materialization_sha256"
    ]
    if sha(MATERIALIZED) != expected_materialized_sha:
        raise ValueError("materialized_dev_source_hash_mismatch")

    rows: dict[str, dict[str, Any]] = {}
    with MATERIALIZED.open(encoding="utf-8") as stream:
        for line in stream:
            match = IDENTITY_RE.search(line)
            if match is None:
                raise ValueError("materialized_row_missing_observation_id")
            oid = match.group(1)
            if oid not in selected:
                continue
            if oid in rows:
                raise ValueError("duplicate_selected_identity")
            row = json.loads(line)
            if row.get("observation_id") != oid:
                raise ValueError("selected_identity_parse_mismatch")
            rows[oid] = row
    if set(rows) != set(selected):
        raise ValueError("selected_materialized_coverage_mismatch")

    output_rows = []
    for oid in sorted(selected):
        row = rows[oid]
        meta = selected[oid]
        unit = row.get("unit_tuple")
        output_rows.append(
            {
                "observation_id": oid,
                **meta,
                "selected_asking_price_vnd": row.get("asking_price_vnd"),
                "selected_area_m2": row.get("area_m2"),
                "observation_type": row.get("observation_type"),
                "unit_tuple_price_vnd": unit.get("price_vnd")
                if isinstance(unit, dict)
                else None,
                "unit_tuple_area_m2": unit.get("area_m2")
                if isinstance(unit, dict)
                else None,
                "cohort_scope": "frozen_DEV_only_sample",
                "values_role": "observed_selected_data_for_source_audit",
            }
        )
    OUTPUT.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in output_rows
        ),
        encoding="utf-8",
        newline="\n",
    )
    receipt = {
        "schema_version": "avm.new-clean-selected-price-area-receipt.v1",
        "status": "SAMPLE_ONLY_DEV_OBSERVED_VALUES_MATERIALIZED",
        "sample_manifest_sha256": sha(MANIFEST),
        "materialized_development_source_sha256": sha(MATERIALIZED),
        "selected_id_count": len(output_rows),
        "query_count": sum(r["review_role"] == "query" for r in output_rows),
        "matched_control_count": sum(
            r["review_role"] == "matched_control" for r in output_rows
        ),
        "included_fields": [
            "selected_asking_price_vnd",
            "selected_area_m2",
            "unit_tuple_price_vnd",
            "unit_tuple_area_m2",
        ],
        "no_model_outputs_or_residuals": True,
        "heldout_ids_decoded": 0,
        "unselected_population_payloads_decoded": 0,
        "artifact_sha256": sha(OUTPUT),
    }
    RECEIPT.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
