from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT
    / "reports"
    / "avm"
    / "round2_extension"
    / "run_20261012"
    / "new_clean_semantic_audit_attempt_001"
)
COHORT_MANIFEST = (
    ROOT
    / "reports"
    / "avm"
    / "data_v2"
    / "run_20261012"
    / "candidate_attempt_004"
    / "cohort_manifest.json"
)
DEVELOPMENT_ROWS = (
    ROOT
    / "reports"
    / "avm"
    / "data_v2"
    / "run_20261012"
    / "candidate_attempt_004"
    / "development_rows.jsonl"
)
FLAGS = (
    ROOT
    / "reports"
    / "avm"
    / "data_v2"
    / "run_20261012"
    / "quality_exclusion_attempt_001"
    / "flag_disposition_all_dev.jsonl"
)
MATERIALIZED = (
    ROOT
    / "reports"
    / "avm"
    / "data_v2"
    / "run_20261012"
    / "materialization_v1"
    / "eligible_development_records.jsonl"
)
SAMPLE_MANIFEST = BASE / "sample_manifest.json"
COUNTS = BASE / "population_unit_tuple_pattern_counts.json"
CANDIDATES = BASE / "population_unit_tuple_candidate_rows.jsonl"
IDENTITY_RE = re.compile(rb'"observation_id"\s*:\s*"([^"\\]+)"')
GROUP_RE = re.compile(rb'"population_group"\s*:\s*"([^"\\]+)"')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def id_whitelist(path: Path) -> set[str]:
    result: set[str] = set()
    with path.open("rb") as stream:
        for line in stream:
            match = IDENTITY_RE.search(line)
            if match is None:
                raise ValueError(f"identity_missing:{path.name}")
            result.add(match.group(1).decode("utf-8"))
    return result


def unit_evidence_flags(text: str) -> tuple[bool, bool]:
    words = [token.strip(".,:;()[]{}\"'") for token in text.casefold().split()]
    shorthand = False
    for index, token in enumerate(words[:-1]):
        following = words[index + 1]
        if token in {"tỷ", "ty"} and following.isdigit() and 2 <= len(following) <= 3:
            shorthand = True
    monetary_units = {"tỷ", "ty", "triệu", "trieu", "tr", "đ", "dong", "đồng"}
    unit_count = sum(word in monetary_units for word in words)
    return shorthand, unit_count >= 2


def main() -> None:
    if COUNTS.exists() or CANDIDATES.exists():
        raise FileExistsError("append_only_population_pattern_artifact_exists")
    cohort = json.loads(COHORT_MANIFEST.read_text(encoding="utf-8"))
    expected_dev_sha = cohort["sha256"]["development_rows.jsonl"]
    if sha(DEVELOPMENT_ROWS) != expected_dev_sha:
        raise ValueError("current_dev_rows_hash_mismatch")
    current_dev_ids = id_whitelist(DEVELOPMENT_ROWS)
    if len(current_dev_ids) != 8035:
        raise ValueError("current_dev_id_count_mismatch")

    new_clean_ids: set[str] = set()
    with FLAGS.open("rb") as stream:
        for line in stream:
            identity = IDENTITY_RE.search(line)
            group = GROUP_RE.search(line)
            if identity is None or group is None:
                raise ValueError("flag_sidecar_identity_or_group_missing")
            oid = identity.group(1).decode("utf-8")
            population = group.group(1).decode("utf-8")
            if population == "new_clean" and oid in current_dev_ids:
                new_clean_ids.add(oid)
    if len(new_clean_ids) != 1012:
        raise ValueError("current_new_clean_population_count_mismatch")

    sample_manifest = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
    controls = {row["observation_id"] for row in sample_manifest["controls"]}
    allowed_payload_ids = new_clean_ids | controls
    expected_materialized_sha = sample_manifest["structured_semantic_evidence_sources"][
        "safe_materialization_sha256"
    ]
    if sha(MATERIALIZED) != expected_materialized_sha:
        raise ValueError("safe_materialized_dev_hash_mismatch")

    materialized: dict[str, dict[str, Any]] = {}
    with MATERIALIZED.open("rb") as stream:
        for line in stream:
            identity = IDENTITY_RE.search(line)
            if identity is None:
                raise ValueError("materialized_identity_missing")
            oid = identity.group(1).decode("utf-8")
            if oid not in allowed_payload_ids:
                continue
            if oid in materialized:
                raise ValueError("duplicate_whitelisted_observation_id")
            materialized[oid] = json.loads(line)
    if set(materialized) != allowed_payload_ids:
        raise ValueError("selected_materialized_row_coverage_mismatch")

    population_ids = {"new_clean": new_clean_ids, "matched_controls": controls}
    counts: dict[str, Any] = {}
    candidate_rows: list[dict[str, Any]] = []
    for population, ids in population_ids.items():
        rows = [materialized[oid] for oid in sorted(ids)]
        extracted = [
            row for row in rows if row.get("observation_type") == "extracted_unit"
        ]
        shorthand_rows: list[dict[str, Any]] = []
        multiple_amount_rows: list[dict[str, Any]] = []
        tuple_selected_differences = 0
        tuple_price_equals_selected = 0
        for row in extracted:
            unit = row.get("unit_tuple") or {}
            text = str(unit.get("evidence") or "")
            shorthand, multiple = unit_evidence_flags(text)
            if shorthand:
                shorthand_rows.append(row)
            if multiple:
                multiple_amount_rows.append(row)
            if unit.get("price_vnd") == row.get("asking_price_vnd"):
                tuple_price_equals_selected += 1
            else:
                tuple_selected_differences += 1
            if shorthand or multiple:
                candidate_rows.append(
                    {
                        "population": population,
                        "observation_id": row["observation_id"],
                        "observation_type": row.get("observation_type"),
                        "source_row": unit.get("source_row"),
                        "unit_tuple_price_vnd": unit.get("price_vnd"),
                        "selected_asking_price_vnd": row.get("asking_price_vnd"),
                        "area_m2": row.get("area_m2"),
                        "unit_tuple_area_m2": unit.get("area_m2"),
                        "leading_billion_suffix_candidate": shorthand,
                        "multiple_amount_token_candidate": multiple,
                        "unit_tuple_evidence": text,
                        "provenance": row.get("provenance"),
                    }
                )
        counts[population] = {
            "rows": len(ids),
            "extracted_unit_rows": len(extracted),
            "tuple_price_equals_selected_asking": tuple_price_equals_selected,
            "tuple_price_differs_from_selected_asking": tuple_selected_differences,
            "leading_billion_suffix_candidates": len(shorthand_rows),
            "multiple_amount_token_candidates": len(multiple_amount_rows),
            "candidate_union": sum(
                row["population"] == population for row in candidate_rows
            ),
        }

    CANDIDATES.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in candidate_rows
        ),
        encoding="utf-8",
        newline="\n",
    )
    summary = {
        "schema_version": "avm.new-clean-unit-tuple-pattern-counts.v1",
        "status": "DEV_STRUCTURED_CANDIDATE_SCAN_COMPLETE_RAW_SOURCE_REVIEW_PENDING",
        "candidate_attempt_004_cohort_manifest_sha256": sha(COHORT_MANIFEST),
        "candidate_attempt_004_development_rows_sha256": sha(DEVELOPMENT_ROWS),
        "quality_flag_sidecar_sha256": sha(FLAGS),
        "materialized_dev_rows_sha256": sha(MATERIALIZED),
        "sample_manifest_sha256": sha(SAMPLE_MANIFEST),
        "cohort_rows": len(current_dev_ids),
        "new_clean_rows": len(new_clean_ids),
        "matched_control_rows": len(controls),
        "population_counts": counts,
        "candidate_rows_path": str(CANDIDATES.relative_to(ROOT)).replace("\\", "/"),
        "candidate_rows_sha256": sha(CANDIDATES),
        "heldout_rows_or_labels_read": False,
        "model_predictions_or_residuals_read": False,
        "raw_html_population_scan_performed": False,
        "payloads_decoded": len(materialized),
        "payload_ids_are_current_dev_new_clean_plus_existing_controls_only": True,
        "decision": "CANDIDATE_SIGNAL_ONLY; RAW_SOURCE_CONFIRMATION_REQUIRED",
    }
    COUNTS.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
