"""Aggregate target-free overlay events into one row per observation ID."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/current_state_overlay_v1_attempt_003"
EVENTS = SOURCE_DIR / "current_state_overlay_v1.jsonl"
SOURCE_RECEIPT = SOURCE_DIR / "current_state_crosswalk_receipt_v1.json"
OUT = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/current_state_overlay_v1_attempt_006"

def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    by_id: dict[str, dict[str, Any]] = {}
    event_counts=Counter()
    with EVENTS.open(encoding="utf-8") as f:
        for line in f:
            ev=json.loads(line)
            oid=ev.get("observation_id")
            if not isinstance(oid,str): raise ValueError("missing_observation_id")
            row=by_id.setdefault(oid,{"observation_id":oid,"source_match":ev["source_match"],"protected":ev["protected"],"overlay_sources":[]})
            if row["source_match"] != ev["source_match"] or row["protected"] != ev["protected"]:
                raise ValueError("identity_status_disagreement")
            row["overlay_sources"].append(ev["overlay_source"])
            event_counts[ev["overlay_source"]]+=1
            if ev["overlay_source"] == "population_membership_ledger":
                row["current_population_group"]=ev["population_group"]
                row["selected_for_development"]=ev["selected_for_development"]
                row["fold_id"]=ev["fold_id"]
                row["current_status"]=ev["status"]
            elif ev["overlay_source"] == "flag_disposition_all_dev":
                row["prior_population_group"]=ev.get("population_group")
                row["prior_modeling_group"]=ev.get("previous_modeling_group")
                row["prior_decision"]=ev.get("previous_decision")
                row["prior_disposition"]=ev.get("status")
            elif ev["overlay_source"] == "quarantine_application_ledger":
                row["quarantine_status"]=ev.get("status")
                row["quarantine_source_listing_id"]=ev.get("source_listing_id")
                row["quarantine_source_snapshot_sha256"]=ev.get("source_snapshot_sha256")
            elif ev["overlay_source"] == "correction_application_ledger":
                row.setdefault("applied_correction_history",[]).append({"status":ev.get("status"),"verdict":ev.get("verdict"),
                    "source_listing_id":ev.get("source_listing_id"),"source_snapshot_path":ev.get("source_snapshot_path"),
                    "source_snapshot_sha256":ev.get("source_snapshot_sha256")})
        
    rows=[by_id[k] for k in sorted(by_id)]
    if len(rows)!=8075: raise ValueError(f"unexpected_unique_id_count:{len(rows)}")
    current=[r for r in rows if "current_population_group" in r]
    excluded=[r for r in rows if r.get("prior_disposition")=="quality_review_quarantine" and "current_population_group" not in r and "quarantine_status" not in r]
    quarantined=[r for r in rows if "quarantine_status" in r]
    if len(current)!=8025 or sum(r.get("selected_for_development") is True for r in current)!=7023 or len(excluded)!=40 or len(quarantined)!=10:
        raise ValueError("overlay_count_gate_failed")
    if any(r["protected"] is True for r in rows) or any(not r["source_match"] for r in rows):
        raise ValueError("protected_or_unmatched_overlay_id")
    outfile=OUT/"current_state_overlay_v1.jsonl"
    with outfile.open("x",encoding="utf-8",newline="\n") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
    receipt={"schema_version":"avm.full-population-qa.current-state-overlay.v1","status":"PASS_TARGET_FREE_IDENTITY_AND_MEMBERSHIP_ONLY",
      "overlay_path":outfile.relative_to(ROOT).as_posix(),"overlay_sha256":sha(outfile),"overlay_bytes":outfile.stat().st_size,
      "overlay_unique_observation_ids":len(rows),"source_match_count":sum(r["source_match"] for r in rows),"unmatched_ids":[],"protected_ids":[],
      "current_membership_ids":len(current),"current_dev_ids":sum(r.get("selected_for_development") is True for r in current),
      "research_only_ids":sum(r.get("selected_for_development") is False for r in current),"prior_excluded_ids":len(excluded),
      "quarantine_ids":len(quarantined),"quarantine_disposition_overlap_ids":sum("prior_disposition" in r for r in quarantined),
      "applied_correction_id_count":sum(len(r.get("applied_correction_history",[])) for r in rows),
      "event_counts_by_source":dict(event_counts),"target_decode_count":0,"raw_text_or_evidence_decode_count":0,
      "excluded_fields_not_audited":["asking_price","unit_tuple.price_vnd","raw_text","evidence","price-derived flags"],
      "source_event_overlay_path":EVENTS.relative_to(ROOT).as_posix(),"source_event_overlay_sha256":sha(EVENTS),
      "source_event_receipt_sha256":sha(SOURCE_RECEIPT),"source_crosswalk_receipt":json.loads(SOURCE_RECEIPT.read_text(encoding="utf-8"))}
    with (OUT/"current_state_overlay_receipt_v1.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(receipt,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False); f.write("\n")
    print(json.dumps({k:receipt[k] for k in ("overlay_path","overlay_sha256","overlay_unique_observation_ids","current_membership_ids","current_dev_ids","research_only_ids","prior_excluded_ids","quarantine_ids","quarantine_disposition_overlap_ids","applied_correction_id_count","source_match_count")},sort_keys=True))

if __name__=="__main__": main()
