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
COHORT = (
    ROOT
    / "reports"
    / "avm"
    / "data_v2"
    / "run_20261012"
    / "candidate_attempt_004"
    / "cohort_manifest.json"
)
DEVELOPMENT_ROWS = COHORT.parent / "development_rows.jsonl"
FLAGS = (
    ROOT
    / "reports"
    / "avm"
    / "data_v2"
    / "run_20261012"
    / "quality_exclusion_attempt_001"
    / "flag_disposition_all_dev.jsonl"
)
PARTITIONS = ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"
CANDIDATES = BASE / "population_unit_tuple_candidate_rows.jsonl"
SAMPLE_MANIFEST = BASE / "sample_manifest.json"
EXPANSION = BASE / "raw_candidate_expansion_attempt_001"
MANIFEST = EXPANSION / "expansion_manifest.json"
PAIR_FILE = EXPANSION / "expansion_selected_price_area.jsonl"
RECEIPT = EXPANSION / "expansion_receipt.json"
ID_RE = re.compile(rb'"observation_id"\s*:\s*"([^"\\]+)"')
IDENTITY_KEYS = ("observation_id", "source_listing_id", "property_cluster_id")
EXPANSION_IDS = (
    "38638849:extracted_unit:2",
    "45428597:extracted_unit:1",
    "46151823:extracted_unit:1",
    "46276633:extracted_unit:2",
    "46282233:extracted_unit:1",
    "46326714:extracted_unit:1",
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows_by_selected_id(path: Path, allowed: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    with path.open("rb") as stream:
        for line in stream:
            match = ID_RE.search(line)
            if match is None:
                raise ValueError(f"identity_missing:{path.name}")
            oid = match.group(1).decode("utf-8")
            if oid not in allowed:
                continue
            if oid in result:
                raise ValueError(f"duplicate_selected_identity:{path.name}")
            row = json.loads(line)
            if row.get("observation_id") != oid:
                raise ValueError(f"identity_decode_mismatch:{path.name}")
            result[oid] = row
    return result


def main() -> None:
    EXPANSION.mkdir(parents=True, exist_ok=True)
    if any(path.exists() for path in (MANIFEST, PAIR_FILE, RECEIPT)):
        raise FileExistsError("append_only_expansion_artifact_exists")
    if (
        sha(DEVELOPMENT_ROWS)
        != json.loads(COHORT.read_text(encoding="utf-8"))["sha256"][
            "development_rows.jsonl"
        ]
    ):
        raise ValueError("current_dev_rows_hash_mismatch")

    candidates = [
        json.loads(line) for line in CANDIDATES.read_text(encoding="utf-8").splitlines()
    ]
    candidate_by_id = {row["observation_id"]: row for row in candidates}
    if len(candidate_by_id) != 8:
        raise ValueError("pattern_candidate_count_mismatch")
    sample = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
    prior_queries = {row["observation_id"] for row in sample["query_ids_and_strata"]}
    if set(EXPANSION_IDS) & prior_queries:
        raise ValueError("expansion_overlaps_original_query_sample")
    if set(EXPANSION_IDS) != set(candidate_by_id) - prior_queries:
        raise ValueError("expansion_ids_do_not_match_six_remaining_candidates")

    # Decode identity-only sidecar rows for selected source/listing/cluster guard.
    flag_rows = rows_by_selected_id(FLAGS, set(EXPANSION_IDS))
    if set(flag_rows) != set(EXPANSION_IDS):
        raise ValueError("expansion_flag_identity_coverage_mismatch")
    development_ids = {
        match.group(1).decode("utf-8")
        for line in DEVELOPMENT_ROWS.open("rb")
        if (match := ID_RE.search(line)) is not None
    }
    if len(development_ids) != 8035 or not set(EXPANSION_IDS) <= development_ids:
        raise ValueError("expansion_not_in_current_dev")

    partition = json.loads(PARTITIONS.read_text(encoding="utf-8"))
    protected: dict[str, set[str]] = {key: set() for key in IDENTITY_KEYS}
    for row in partition["records"]:
        if row.get("partition") in {"validation", "test"}:
            for key in IDENTITY_KEYS:
                protected[key].add(str(row[key]))

    for oid in EXPANSION_IDS:
        flag = flag_rows[oid]
        candidate = candidate_by_id[oid]
        if flag.get("population_group") != "new_clean":
            raise ValueError("expansion_population_group_mismatch")
        listing_id = str(flag["source_listing_id"])
        cluster_id = str(flag["property_cluster_id"])
        if oid in protected["observation_id"]:
            raise ValueError("expansion_observation_is_heldout")
        if listing_id in protected["source_listing_id"]:
            raise ValueError("expansion_listing_is_heldout")
        if cluster_id in protected["property_cluster_id"]:
            raise ValueError("expansion_cluster_is_heldout")
        provenance = candidate.get("provenance") or {}
        raw_relative = provenance.get("raw_snapshot_path")
        if not raw_relative:
            raise ValueError("candidate_raw_snapshot_path_missing")
        raw_path = (ROOT / Path(raw_relative)).resolve()
        if not raw_path.is_relative_to(ROOT.resolve()) or not raw_path.is_file():
            raise ValueError("candidate_raw_snapshot_path_invalid")

    inventory = []
    reviewer_rows = []
    for oid in EXPANSION_IDS:
        flag = flag_rows[oid]
        candidate = candidate_by_id[oid]
        raw_path = ROOT / Path(candidate["provenance"]["raw_snapshot_path"])
        inventory.append(
            {
                "observation_id": oid,
                "source_listing_id": flag["source_listing_id"],
                "property_cluster_id": flag["property_cluster_id"],
                "population_group": flag["population_group"],
                "raw_snapshot_path": candidate["provenance"]["raw_snapshot_path"],
                "raw_snapshot_sha256": sha(raw_path),
                "raw_parser_version": candidate["provenance"].get("raw_parser_version"),
                "candidate_source_row": candidate["source_row"],
                "leading_billion_suffix_candidate": candidate[
                    "leading_billion_suffix_candidate"
                ],
                "multiple_amount_token_candidate": candidate[
                    "multiple_amount_token_candidate"
                ],
                "current_dev_member": True,
                "heldout_observation_listing_cluster_overlap": False,
            }
        )
        reviewer_rows.append(
            {
                "observation_id": oid,
                "review_role": "pattern_validation_query",
                "population_group": "new_clean",
                "selected_asking_price_vnd": candidate["selected_asking_price_vnd"],
                "selected_area_m2": candidate["area_m2"],
                "unit_tuple_price_vnd": candidate["unit_tuple_price_vnd"],
                "unit_tuple_area_m2": candidate["unit_tuple_area_m2"],
                "observation_type": candidate["observation_type"],
                "candidate_source_row": candidate["source_row"],
                "selection_reason": "structured_parser_pattern_validation_only",
            }
        )

    PAIR_FILE.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in reviewer_rows
        ),
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "schema_version": "avm.new-clean-unit-tuple-raw-expansion-manifest.v1",
        "status": "FROZEN_BEFORE_RAW_REVIEW",
        "reason": (
            "Validate structured extraction-pattern candidates in six more "
            "new_clean rows; this is not residual-selected sampling."
        ),
        "input_candidate_rows_sha256": sha(CANDIDATES),
        "input_population_count_sha256": sha(
            BASE / "population_unit_tuple_pattern_counts.json"
        ),
        "input_sample_manifest_sha256": sha(SAMPLE_MANIFEST),
        "candidate_attempt_004_cohort_manifest_sha256": sha(COHORT),
        "candidate_attempt_004_development_rows_sha256": sha(DEVELOPMENT_ROWS),
        "partitions_manifest_sha256": sha(PARTITIONS),
        "control_flag_sidecar_sha256": sha(FLAGS),
        "rule": {
            "candidate_upper_bound": (
                "extracted_unit evidence has leading-billion suffix shorthand "
                "or multiple currency-unit tokens"
            ),
            "observed_count": 8,
            "already_reviewed_original_48_count": 2,
            "expansion_count": 6,
            "this_rule_is_not_a_confirmed_error_label": True,
        },
        "identity_boundary": {
            "current_dev_rows": 8035,
            "expansion_population": "new_clean",
            "expansion_ids": list(EXPANSION_IDS),
            "selected_obs_listing_cluster_overlap_with_validation_test": 0,
            "exact_current_dev_listing_and_cluster_identity_for_each_row": True,
        },
        "raw_source_inventory": inventory,
        "reviewer_price_area_path": str(PAIR_FILE.relative_to(ROOT)).replace("\\", "/"),
        "reviewer_price_area_sha256": sha(PAIR_FILE),
        "reviewer_price_area_contains_model_outputs_or_residuals": False,
        "raw_html_contents_read_during_manifest_freeze": False,
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    receipt = {
        "schema_version": "avm.new-clean-unit-tuple-raw-expansion-receipt.v1",
        "manifest_sha256": sha(MANIFEST),
        "price_area_sha256": sha(PAIR_FILE),
        "row_count": len(reviewer_rows),
        "observation_ids": list(EXPANSION_IDS),
        "source_snapshot_hashes_verified": True,
        "current_dev_membership_verified": True,
        "validation_test_obs_listing_cluster_overlap": 0,
        "source_decoding_during_freeze": False,
    }
    RECEIPT.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
