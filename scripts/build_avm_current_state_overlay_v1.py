"""Build a target-free current/source population crosswalk using lexical allowlists."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_v2_safe_loader import _decoded_string, _skip_value, _space

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/current_state_overlay_v1_attempt_004"
MEMBERSHIP = ROOT / "reports/avm/data_v2/run_20261013/closeout_7023_old_overlap_plus_new_proxy_v1/cohort/population_membership_ledger.jsonl"
QUARANTINE = ROOT / "reports/avm/data_v2/run_20261013/closeout_7023_old_overlap_plus_new_proxy_v1/cohort/quarantine_application_ledger.jsonl"
FLAG_DISPOSITION = ROOT / "reports/avm/data_v2/run_20261012/quality_exclusion_attempt_001/flag_disposition_all_dev.jsonl"
CORRECTION_LEDGER = ROOT / "reports/avm/data_v2/run_20261013/closeout_7023_old_overlap_plus_new_proxy_v1/cohort/correction_application_ledger.jsonl"
PRIOR_EFFECTIVE = ROOT / "reports/avm/round2_extension/run_20261012/new_clean_extracted_unit_complete_review_attempt_001/effective113_row_ledger_v4.jsonl"
SOURCE = ROOT / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
ALIASES = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/identity_alias_inventory_v2.jsonl"
COVAR = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/covariate_inventory_v2.jsonl"

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def read_allowed_lines(path: Path, allowed: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("rb") as f:
        for line_no, raw in enumerate(f, 1):
            data = raw.rstrip(b"\r\n")
            pos = _space(data, 0)
            if data[pos] != ord("{"):
                raise ValueError(f"expected_object:{path}:{line_no}")
            pos = _space(data, pos + 1)
            row: dict[str, Any] = {}
            seen: set[str] = set()
            if data[pos] == ord("}"):
                rows.append(row); continue
            while True:
                key, pos = _decoded_string(data, pos)
                if key in seen:
                    raise ValueError(f"duplicate_key:{path}:{line_no}:{key}")
                seen.add(key)
                pos = _space(data, pos)
                if data[pos] != ord(":"):
                    raise ValueError(f"bad_colon:{path}:{line_no}")
                pos = _space(data, pos + 1)
                if key in allowed:
                    end = _skip_value(data, pos)
                    row[key] = json.loads(data[pos:end])
                    pos = end
                else:
                    pos = _skip_value(data, pos)
                pos = _space(data, pos)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError(f"bad_separator:{path}:{line_no}")
                pos = _space(data, pos + 1)
            if pos + 1 != len(data):
                raise ValueError(f"trailing_bytes:{path}:{line_no}")
            rows.append(row)
    return rows

def write_json(path: Path, obj: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    memberships = read_allowed_lines(MEMBERSHIP, {"observation_id", "population_group", "selected_for_development", "fold_id"})
    quarantines = read_allowed_lines(QUARANTINE, {"observation_id", "source_listing_id", "source_snapshot_sha256", "application_status", "applied"})
    # Never decode quality flags or their explanatory fields (some are target-derived).
    dispositions = read_allowed_lines(FLAG_DISPOSITION, {"observation_id", "source_listing_id", "property_cluster_id", "population_group", "previous_modeling_group", "previous_decision", "revised_disposition", "fold_id_before_and_after"})
    corrections = read_allowed_lines(CORRECTION_LEDGER, {"observation_id", "source_listing_id", "source_snapshot_path", "source_snapshot_sha256", "application_status", "applied", "verdict"})
    prior = read_allowed_lines(PRIOR_EFFECTIVE, {"observation_id", "source_listing_id", "property_cluster_id", "verdict"})
    aliases = read_allowed_lines(ALIASES, {"record_index", "observation_id", "source_listing_id", "property_cluster_id", "heldout_masked"})
    covars = read_allowed_lines(COVAR, {"record_index", "observation_id", "source_listing_id", "property_cluster_id", "heldout_masked"})
    src_by_obs = {r.get("observation_id"): r for r in aliases}
    if len(src_by_obs) != len(aliases) or len(aliases) != 11495:
        raise ValueError("source_identity_nonunique_or_wrong_count")
    mask_by_obs = {r["observation_id"]: bool(r["heldout_masked"]) for r in aliases}
    cov_by_obs = {r["observation_id"]: bool(r["heldout_masked"]) for r in covars}
    if len(cov_by_obs) != len(covars) or len(covars) != 11495:
        raise ValueError("covariate_identity_nonunique_or_wrong_count")
    rows: list[dict[str, Any]] = []
    membership_ids: set[str] = set()
    group_counts: Counter[str] = Counter()
    for r in memberships:
        oid = r.get("observation_id")
        if not isinstance(oid, str) or oid in membership_ids:
            raise ValueError("membership_missing_or_duplicate_observation_id")
        membership_ids.add(oid)
        group = r.get("population_group")
        group_counts[str(group)] += 1
        rows.append({"observation_id": oid, "overlay_source": "population_membership_ledger", "population_group": group,
                     "selected_for_development": r.get("selected_for_development"), "fold_id": r.get("fold_id"),
                     "source_match": oid in src_by_obs, "protected": mask_by_obs.get(oid),
                     "status": "CURRENT_DEV" if r.get("selected_for_development") is True else "RESEARCH_ONLY"})
    quarantine_ids: set[str] = set()
    for r in quarantines:
        oid = r.get("observation_id")
        if not isinstance(oid, str) or oid in quarantine_ids:
            raise ValueError("quarantine_missing_or_duplicate_observation_id")
        quarantine_ids.add(oid)
        rows.append({"observation_id": oid, "overlay_source": "quarantine_application_ledger", "population_group": "quarantine",
                     "selected_for_development": False, "fold_id": None, "source_match": oid in src_by_obs,
                     "protected": mask_by_obs.get(oid), "status": r.get("application_status"),
                     "source_listing_id": r.get("source_listing_id"), "source_snapshot_sha256": r.get("source_snapshot_sha256")})
    for r in corrections:
        if r.get("applied") is True:
            oid = r.get("observation_id")
            rows.append({"observation_id": oid, "overlay_source": "correction_application_ledger", "population_group": "current_corrected",
                         "selected_for_development": True, "fold_id": None, "source_match": oid in src_by_obs,
                         "protected": mask_by_obs.get(oid), "status": r.get("application_status"), "verdict": r.get("verdict"),
                         "source_listing_id": r.get("source_listing_id"), "source_snapshot_path": r.get("source_snapshot_path"),
                         "source_snapshot_sha256": r.get("source_snapshot_sha256")})
    prior_ids: set[str] = set()
    for r in prior:
        oid = r.get("observation_id")
        if isinstance(oid, str):
            prior_ids.add(oid)
    # Removed/excluded inventory: only IDs and categorical population dispositions are materialized.
    member_set = membership_ids
    removed_candidates = []
    for r in dispositions:
        oid = r.get("observation_id")
        if isinstance(oid, str) and oid not in member_set and oid not in quarantine_ids:
            removed_candidates.append(r)
    seen_removed: set[str] = set()
    for r in removed_candidates:
        oid = r["observation_id"]
        if oid in seen_removed:
            continue
        seen_removed.add(oid)
        rows.append({"observation_id": oid, "overlay_source": "flag_disposition_all_dev", "population_group": r.get("population_group"),
                     "selected_for_development": False, "fold_id": None, "source_match": oid in src_by_obs,
                     "protected": mask_by_obs.get(oid), "status": r.get("revised_disposition"),
                     "previous_modeling_group": r.get("previous_modeling_group"), "previous_decision": r.get("previous_decision")})
    for oid in sorted(prior_ids - member_set - seen_removed):
        rows.append({"observation_id": oid, "overlay_source": "effective113_row_ledger_v4", "population_group": "prior_effective113",
                     "selected_for_development": False, "fold_id": None, "source_match": oid in src_by_obs,
                     "protected": mask_by_obs.get(oid), "status": "PRIOR_REVIEW_ROW_ID_ONLY"})
    unmatched = sorted({r["observation_id"] for r in rows if isinstance(r.get("observation_id"), str) and not r["source_match"]})
    protected_overlay = sorted({r["observation_id"] for r in rows if r.get("protected") is True})
    membership_unmatched = sorted(membership_ids - set(src_by_obs))
    membership_protected = sorted(membership_ids & {oid for oid, masked in mask_by_obs.items() if masked})
    if len(membership_ids) != 8025 or membership_unmatched or membership_protected:
        raise ValueError("membership_scope_gate_failed")
    selected_count = sum(r.get("selected_for_development") is True for r in memberships)
    if selected_count != 7023 or len(membership_ids) - selected_count != 1002:
        raise ValueError("membership_dev_research_count_gate_failed")
    counts = Counter(r["overlay_source"] for r in rows)
    crosswalk = {"schema_version": "avm.full-population-qa.current-state-overlay.v1", "source_population_rows": len(aliases),
                 "source_population_sha256": sha(SOURCE), "identity_alias_sha256": sha(ALIASES), "covariate_inventory_sha256": sha(COVAR),
                 "membership_rows": len(memberships), "membership_group_counts": dict(group_counts),
                 "current_dev_ids": selected_count, "research_only_ids": len(membership_ids) - selected_count,
                 "membership_source_matched_ids": len(membership_ids & set(src_by_obs)), "membership_unmatched_ids": membership_unmatched,
                 "membership_protected_ids": membership_protected, "quarantine_rows": len(quarantines),
                 "quarantine_unique_ids": len(quarantine_ids), "correction_ledger_rows": len(corrections),
                 "applied_correction_rows": sum(r.get("applied") is True for r in corrections), "prior_effective113_ids": len(prior_ids),
                 "flag_disposition_rows": len(dispositions), "removed_disposition_unique_ids": len(seen_removed),
                 "removed_status_counts": dict(Counter(str(r.get("status")) for r in rows if r.get("overlay_source") == "flag_disposition_all_dev")),
                 "overlay_row_counts_by_source": dict(counts), "unique_overlay_ids": len({r["observation_id"] for r in rows}),
                 "source_matched_unique_overlay_ids": len({r["observation_id"] for r in rows if r["source_match"]}),
                 "unmatched_ids": unmatched, "protected_overlay_ids": protected_overlay,
                 "target_decode_count": 0, "raw_text_or_evidence_decode_count": 0,
                 "not_audited": ["asking_price", "unit_tuple.price_vnd", "raw_text", "evidence", "price-derived flags"],
                 "source_path": SOURCE.relative_to(ROOT).as_posix(), "source_bytes": SOURCE.stat().st_size,
                 "inputs": {p.name: {"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p), "bytes": p.stat().st_size}
                            for p in (MEMBERSHIP, QUARANTINE, FLAG_DISPOSITION, CORRECTION_LEDGER, PRIOR_EFFECTIVE, ALIASES, COVAR)}}
    write_jsonl(OUT / "current_state_overlay_v1.jsonl", rows)
    crosswalk["overlay_sha256"] = sha(OUT / "current_state_overlay_v1.jsonl")
    write_json(OUT / "current_state_crosswalk_receipt_v1.json", crosswalk)
    print(json.dumps({"out": str(OUT), "overlay_rows": len(rows), "membership": len(memberships), "groups": dict(group_counts),
                      "quarantine": len(quarantines), "flag_rows": len(dispositions), "removed_unique": len(seen_removed),
                      "source_matched_unique": crosswalk["source_matched_unique_overlay_ids"], "unmatched": len(unmatched),
                      "protected_overlay_ids": len(protected_overlay), "overlay_sha256": crosswalk["overlay_sha256"]}, sort_keys=True))

if __name__ == "__main__":
    main()
