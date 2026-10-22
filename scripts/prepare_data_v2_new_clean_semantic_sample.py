"""Freeze a DEV-only semantic review sample and identity-only raw source index."""

# ruff: noqa: E501

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from data_v2_safe_loader import index_records

ROOT = Path(__file__).resolve().parents[1]
COORD = Path(
    "reports/avm/round2_extension/run_20261012/research_coordination_attempt_001"
)
OUT = Path(
    "reports/avm/round2_extension/run_20261012/new_clean_semantic_audit_attempt_001"
)
COHORT = Path("reports/avm/data_v2/run_20261012/candidate_attempt_004")
RAW_DIR = Path(
    "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895"
)
PARTITIONS = Path("mentor_submission/avm_research_v1/data/contracts/partitions.json")
SAFE_SCAN = Path("reports/avm/data_v2/run_20261012/source_scan_v1")
SAFE_IDS = SAFE_SCAN / "candidate_safe_ids.jsonl"
PAIRED = COORD / "m0_mr_complementarity_attempt_002/paired_m0_mr_oof_rows.jsonl"
MATCHES = Path(
    "reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/same_project_area_bed_bath_matches.csv"
)
SEMANTIC_EXPORT = Path(
    "reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/semantic_signal_dev_rows.csv"
)
FLAG_SIDECAR = Path(
    "reports/avm/data_v2/run_20261012/quality_exclusion_attempt_001/flag_disposition_all_dev.jsonl"
)
ANALYSIS = COORD / "m0_mr_complementarity_attempt_002/analysis.json"
T00_SCORE = Path(
    "reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/candidate_attempt_001/scored_oof_train_only.jsonl"
)
NEW_CLEAN_IDS_SHA = "e525432f923f3a569acb5d2af7ddc6375e3ba512d6ea4d8d791510a968309afb"
SEED = 42
TARGET_SAMPLE_N = 48


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_ids_sha(ids: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def select_queries(
    rows: list[dict], t00_scores: dict[str, dict]
) -> tuple[list[dict], dict[str, str]]:
    clean = sorted(
        [r for r in rows if r["population_group"] == "new_clean"],
        key=lambda r: r["observation_id"],
    )
    ids = {r["observation_id"] for r in clean}
    if len(clean) != 1012 or canonical_ids_sha(ids) != NEW_CLEAN_IDS_SHA:
        raise ValueError("new_clean_dev_population_pin_mismatch")
    if set(t00_scores) != {r["observation_id"] for r in rows}:
        raise ValueError("locked_t00_score_id_set_mismatch")
    for row in clean:
        score = t00_scores[row["observation_id"]]
        if float(score["target_vnd"]) != float(row["target_vnd"]) or int(
            score["fold"]
        ) != int(row["fold"]):
            raise ValueError("locked_t00_score_target_or_fold_mismatch")
    signed = {
        r["observation_id"]: float(t00_scores[r["observation_id"]]["prediction_vnd"])
        / float(t00_scores[r["observation_id"]]["target_vnd"])
        - 1.0
        for r in clean
    }
    ape = {r["observation_id"]: abs(signed[r["observation_id"]]) for r in clean}

    high = sorted(
        [r for r in clean if signed[r["observation_id"]] > 0],
        key=lambda r: (-signed[r["observation_id"]], r["observation_id"]),
    )[:16]
    high_ids = {r["observation_id"] for r in high}
    if len(high_ids) != 16:
        raise ValueError("positive_overprediction_stratum_underfilled")

    ranked = sorted(
        clean,
        key=lambda r: (ape[r["observation_id"]], r["observation_id"]),
    )
    medium_band = [
        row
        for index, row in enumerate(ranked, start=1)
        if 0.40 <= index / len(ranked) <= 0.60 and row["observation_id"] not in high_ids
    ]
    medium = sorted(
        medium_band,
        key=lambda r: hashlib.sha256(
            f"{SEED}:{r['observation_id']}".encode()
        ).hexdigest(),
    )[:16]
    if len(medium) != 16:
        raise ValueError("medium_error_rank_band_underfilled")
    medium_ids = {r["observation_id"] for r in medium}

    remaining = sorted(
        [r for r in clean if r["observation_id"] not in high_ids | medium_ids],
        key=lambda r: r["observation_id"],
    )
    rng = np.random.default_rng(SEED)
    random_positions = sorted(
        rng.choice(len(remaining), size=16, replace=False).tolist()
    )
    random_rows = [remaining[i] for i in random_positions]
    selected = []
    stratum_by_id: dict[str, str] = {}
    for label, group_rows in (
        ("large_positive_signed_overprediction_top16", high),
        ("medium_ape_rank40_60_seeded16", medium),
        ("seeded_random_remaining16", random_rows),
    ):
        for row in group_rows:
            oid = row["observation_id"]
            if oid in stratum_by_id:
                raise ValueError("query_sample_duplicate")
            stratum_by_id[oid] = label
            selected.append(row)
    if len(stratum_by_id) != TARGET_SAMPLE_N:
        raise ValueError("query_sample_count_mismatch")
    return selected, stratum_by_id


def load_match_rows() -> dict[str, list[dict]]:
    by_query: dict[str, list[dict]] = defaultdict(list)
    with MATCHES.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["control_group"] not in {"old_overlap", "new_proxy"}:
                continue
            by_query[row["query_id"]].append(row)
    for values in by_query.values():
        values.sort(
            key=lambda r: (
                0 if r["control_group"] == "old_overlap" else 1,
                float(r["abs_log_area_gap"]),
                r["control_id"],
            )
        )
    return by_query


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"append_only_attempt_exists:{OUT}")

    rows = read_jsonl(PAIRED)
    if len(rows) != 8035 or digest(PAIRED) == "":
        raise ValueError("paired_oof_rows_invalid")
    dev_by_id = {row["observation_id"]: row for row in rows}
    if len(dev_by_id) != 8035:
        raise ValueError("paired_oof_id_duplicate")
    t00_rows = read_jsonl(T00_SCORE)
    t00_scores = {row["observation_id"]: row for row in t00_rows}
    if len(t00_scores) != 8035 or len(t00_scores) != len(t00_rows):
        raise ValueError("locked_t00_score_count_or_id_duplicate")
    selected, stratum_by_id = select_queries(rows, t00_scores)

    safe_map: dict[str, dict[str, str]] = {}
    for row in read_jsonl(SAFE_IDS):
        safe_map[row["observation_id"]] = row
    if len(safe_map) != 9299:
        raise ValueError("safe_identity_whitelist_count_mismatch")

    partition_data = json.loads((ROOT / PARTITIONS).read_text(encoding="utf-8"))
    if set(partition_data) != {"records"}:
        raise ValueError("partition_boundary_schema_mismatch")
    heldout = {
        "observation_id": set(),
        "source_listing_id": set(),
        "property_cluster_id": set(),
    }
    for record in partition_data["records"]:
        if record["partition"] in {"validation", "test"}:
            for key in heldout:
                heldout[key].add(str(record[key]))

    match_by_query = load_match_rows()
    control_by_id: dict[str, dict] = {}
    pairs_by_query: dict[str, list[dict]] = defaultdict(list)
    match_rejections = Counter()
    used_listing: set[str] = set()
    used_cluster: set[str] = set()
    sample_ids = {r["observation_id"] for r in selected}
    sample_listings = {safe_map[oid]["source_listing_id"] for oid in sample_ids}
    sample_clusters = {safe_map[oid]["property_cluster_id"] for oid in sample_ids}

    for query in selected:
        qid = query["observation_id"]
        for match in match_by_query.get(qid, []):
            cid = match["control_id"]
            control = dev_by_id.get(cid)
            if control is None or control["population_group"] != match["control_group"]:
                match_rejections["not_in_expected_current_dev_control_group"] += 1
                continue
            if cid in sample_ids or cid == qid:
                match_rejections["query_control_id_overlap"] += 1
                continue
            clisting = safe_map[cid]["source_listing_id"]
            ccluster = safe_map[cid]["property_cluster_id"]
            if (
                safe_map[qid]["property_cluster_id"] != query["property_cluster_id"]
                or ccluster != control["property_cluster_id"]
                or int(match["query_fold"]) != int(query["fold"])
                or int(match["control_fold"]) != int(control["fold"])
            ):
                raise ValueError("matched_pair_oof_identity_or_fold_mismatch")
            if clisting in sample_listings or ccluster in sample_clusters:
                match_rejections[
                    "control_identity_overlaps_sample_query_listing_or_cluster"
                ] += 1
                continue
            if (
                clisting in used_listing
                or ccluster in used_cluster
                or cid in control_by_id
            ):
                match_rejections["deduplicated_control_identity"] += 1
                continue
            if not (
                match["query_project_id"] == match["control_project_id"]
                and float(match["abs_log_area_gap"]) <= 0.10
            ):
                match_rejections["existing_match_covariate_guard_failed"] += 1
                continue
            identity = safe_map.get(cid)
            if identity is None:
                raise ValueError("matched_control_not_in_safe_id_whitelist")
            if (
                identity["source_listing_id"] != clisting
                or identity["property_cluster_id"] != ccluster
            ):
                raise ValueError("matched_control_identity_mismatch")
            candidate = {
                "control_group": match["control_group"],
                "control_id": cid,
                "control_project_id": match["control_project_id"],
                "control_fold": int(match["control_fold"]),
                "control_abs_log_area_gap": float(match["abs_log_area_gap"]),
                "control_listing_id": clisting,
                "control_cluster_id": ccluster,
                "query_project_id": match["query_project_id"],
                "query_abs_log_area_gap": float(match["abs_log_area_gap"]),
            }
            pairs_by_query[qid].append(candidate)
            control_by_id[cid] = control
            used_listing.add(clisting)
            used_cluster.add(ccluster)

    # Only selected query/control identities are compared with protected IDs.
    for oid, record in list(dev_by_id.items()):
        if oid not in sample_ids and oid not in control_by_id:
            continue
        identity = safe_map.get(oid)
        if identity is None:
            raise ValueError("selected_identity_missing_safe_whitelist")
        if identity["property_cluster_id"] != record["property_cluster_id"]:
            raise ValueError("selected_safe_whitelist_cluster_mismatch")
        if any(identity[key] in heldout[key] for key in heldout):
            raise ValueError("selected_identity_overlaps_historical_heldout")

    selected_controls = set(control_by_id)
    selection_rows: list[dict] = []
    for query in selected:
        qid = query["observation_id"]
        qsafe = safe_map[qid]
        qmatches = pairs_by_query.get(qid, [])
        selection_rows.append(
            {
                "observation_id": qid,
                "population_group": query["population_group"],
                "selection_stratum": stratum_by_id[qid],
                "fold_id": query["fold"],
                "source_group": qsafe["source_group"],
                "source_listing_id": qsafe["source_listing_id"],
                "property_cluster_id": qsafe["property_cluster_id"],
                "matched_controls": qmatches,
                "unmatched_existing_control_groups": [
                    group
                    for group in ("old_overlap", "new_proxy")
                    if group not in {m["control_group"] for m in qmatches}
                ],
            }
        )
    control_rows = [
        {
            "observation_id": oid,
            "population_group": dev_by_id[oid]["population_group"],
            "fold_id": dev_by_id[oid]["fold"],
            "source_group": safe_map[oid]["source_group"],
            "source_listing_id": safe_map[oid]["source_listing_id"],
            "property_cluster_id": safe_map[oid]["property_cluster_id"],
            "sample_role": "matched_control",
        }
        for oid in sorted(selected_controls)
    ]
    all_selected_ids = sample_ids | selected_controls

    # Obtain byte ranges and record ordinals with identity-only parsing; no raw
    # record payload is JSON-decoded in this preparation step.
    raw_source_groups = {safe_map[oid]["source_group"] for oid in all_selected_ids}
    raw_group_paths = {
        group: ROOT / RAW_DIR / f"{group}.json" for group in sorted(raw_source_groups)
    }
    scan_manifest = json.loads(
        (ROOT / SAFE_SCAN / "safe_scan_manifest.json").read_text(encoding="utf-8")
    )
    raw_index: dict[str, dict] = {}
    source_hashes: dict[str, str] = {}
    for group, path in raw_group_paths.items():
        relative = path.relative_to(ROOT).as_posix()
        expected_hash = scan_manifest["group_summary"][group]["source_sha256"]
        before_hash = digest(path)
        if before_hash != expected_hash:
            raise ValueError(f"raw_source_pin_mismatch:{group}")
        index = index_records(path)
        wanted = {
            oid for oid in all_selected_ids if safe_map[oid]["source_group"] == group
        }
        found: set[str] = set()
        for ordinal, item in enumerate(index):
            oid = item.identity.get("observation_id")
            if oid not in wanted:
                continue
            expected = safe_map[oid]
            if (
                item.identity.get("source_listing_id") != expected["source_listing_id"]
                or item.identity.get("property_cluster_id")
                != expected["property_cluster_id"]
            ):
                raise ValueError(f"raw_source_identity_mismatch:{oid}")
            if oid in raw_index:
                raise ValueError(f"duplicate_raw_source_observation:{oid}")
            raw_index[oid] = {
                "source_group": group,
                "source_path": relative,
                "source_sha256": expected_hash,
                "record_ordinal_zero_based": ordinal,
                "byte_start": item.start,
                "byte_end_exclusive": item.end,
                "observation_id": oid,
                "source_listing_id": expected["source_listing_id"],
                "property_cluster_id": expected["property_cluster_id"],
                "identity_only_indexer": "scripts/data_v2_safe_loader.py:index_records",
            }
            found.add(oid)
        if found != wanted:
            raise ValueError(f"raw_source_index_coverage_mismatch:{group}")
        if digest(path) != expected_hash:
            raise ValueError(f"raw_source_changed_during_identity_scan:{group}")
        source_hashes[relative] = expected_hash

    OUT.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": "avm.new-clean-semantic-sample-manifest.v1",
        "status": "FROZEN_DEV_SAMPLE_BEFORE_RAW_RECORD_DECODE",
        "cohort": "candidate_attempt_004 DEV OOF; frozen new_clean population",
        "query_count": len(selected),
        "query_ids_sorted_sha256": canonical_ids_sha(sample_ids),
        "query_ids_and_strata": selection_rows,
        "control_count": len(control_rows),
        "control_ids_sorted_sha256": canonical_ids_sha(selected_controls),
        "controls": control_rows,
        "strata_design": {
            "high": "16 highest positive signed error for locked T00/MR, descending; ties by observation_id",
            "medium": "seeded sample 16 from absolute-APE rank 40%-60% inclusive, after excluding high stratum; rank sorted by APE then observation_id",
            "random": "seed 42, 16 from remaining sorted IDs, without replacement",
            "selection_residual_values_in_handoff": False,
        },
        "controls_design": {
            "source": str(MATCHES).replace("\\", "/"),
            "method_source": "scripts/diagnose_data_v2_new_clean_anomaly.py; exact project, bedrooms, bathrooms, abs(log area gap)<=0.10; deterministic nearest-area match; no outcomes",
            "control_groups": ["old_overlap", "new_proxy"],
            "deduplication": "no repeated control observation/listing/cluster across selected set; no query-control ID/listing/cluster overlap; no broad rematching",
            "matched_control_rows": len(control_rows),
            "unmatched_queries": sum(
                not row["matched_controls"] for row in selection_rows
            ),
            "unmatched_by_control_group": {
                group: sum(
                    group in row["unmatched_existing_control_groups"]
                    for row in selection_rows
                )
                for group in ("old_overlap", "new_proxy")
            },
            "rejection_counts": dict(match_rejections),
        },
        "identity_and_heldout_guard": {
            "current_dev_oof_n": len(dev_by_id),
            "safe_whitelist_n": len(safe_map),
            "safe_whitelist_sha256": digest(ROOT / SAFE_IDS),
            "partition_manifest_sha256": digest(ROOT / PARTITIONS),
            "protected_observation_ids": len(heldout["observation_id"]),
            "protected_listing_ids": len(heldout["source_listing_id"]),
            "protected_cluster_ids": len(heldout["property_cluster_id"]),
            "selected_query_and_control_ids_in_current_dev_oof": len(all_selected_ids),
            "selected_observation_listing_cluster_intersections_with_heldout": 0,
            "query_source_listing_cluster_ids_sha256": {
                "listing_ids": canonical_ids_sha(
                    {safe_map[x]["source_listing_id"] for x in sample_ids}
                ),
                "cluster_ids": canonical_ids_sha(
                    {safe_map[x]["property_cluster_id"] for x in sample_ids}
                ),
            },
            "control_source_listing_cluster_ids_sha256": {
                "listing_ids": canonical_ids_sha(
                    {safe_map[x]["source_listing_id"] for x in selected_controls}
                ),
                "cluster_ids": canonical_ids_sha(
                    {safe_map[x]["property_cluster_id"] for x in selected_controls}
                ),
            },
        },
        "raw_source_inventory": {
            "record_payloads_decoded": 0,
            "identity_only_scan": True,
            "source_hashes": source_hashes,
            "record_indexer": "scripts/data_v2_safe_loader.py:index_records",
            "source_rows": [raw_index[oid] for oid in sorted(all_selected_ids)],
        },
        "structured_semantic_evidence_sources": {
            "safe_materialization": "reports/avm/data_v2/run_20261012/materialization_v1/eligible_development_records.jsonl",
            "safe_materialization_sha256": "31417390b70d3a54e0565471fb991ce7115645ab6a59f27337cfdf21b07bd588",
            "semantic_export": str(SEMANTIC_EXPORT).replace("\\", "/"),
            "flag_disposition_sidecar": str(FLAG_SIDECAR).replace("\\", "/"),
            "semantic_fields": [
                "semantic_review_label",
                "semantic_review_source",
                "semantic_review_confidence",
                "semantic_review_evidence_codes",
                "semantic_rule",
                "unit_tuple",
                "listing_floor",
                "listing_building_tower",
                "listing_furniture",
                "listing_legal_status",
                "listing_balcony_orientation",
                "listing_house_orientation",
            ],
            "no_population_raw_text_decode_in_manifest_phase": True,
        },
        "input_sha256": {
            str(path).replace("\\", "/"): digest(ROOT / path)
            for path in (
                PAIRED,
                MATCHES,
                ANALYSIS,
                COHORT / "cohort_manifest.json",
                COHORT / "development_rows.jsonl",
                COHORT / "fold_assignments.jsonl",
                SAFE_SCAN / "safe_scan_manifest.json",
                SAFE_IDS,
                PARTITIONS,
                SEMANTIC_EXPORT,
                FLAG_SIDECAR,
                Path("scripts/diagnose_data_v2_new_clean_anomaly.py"),
                Path("scripts/extend_data_v2_new_clean_anomaly.py"),
                Path("scripts/data_v2_safe_loader.py"),
                T00_SCORE,
            )
        },
        "prohibitions": {
            "model_fits": 0,
            "cohort_or_fold_changes": False,
            "residuals_used_as_semantic_verdict": False,
            "whole_population_raw_html_decoded": False,
            "val_test_targets_or_raw_text_decoded": False,
        },
    }
    manifest_path = OUT / "sample_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "manifest_sha256": digest(manifest_path),
                "queries": len(selected),
                "controls": len(control_rows),
                "control_coverage": manifest["controls_design"],
                "source_counts": dict(
                    Counter(r["source_group"] for r in raw_index.values())
                ),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
