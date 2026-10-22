"""Build an immutable Stage 2 input/gate from reviewed, nonheldout source flags."""
from __future__ import annotations
import hashlib,json,re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001"
QUEUE=BASE/"integrity_audit_stage1_full_population_attempt_002/flag_queue.json"
COVAR=BASE/"covariate_inventory_v2.jsonl"
TARGET=BASE/"target_evidence_v2_attempt_002/nonheldout_target_evidence_v2.jsonl"
OVERLAY=BASE/"current_state_overlay_v1_attempt_006/current_state_overlay_v1.jsonl"
PARSER=ROOT/"src/avm/parsing/batdongsan.py"
ADJUDICATOR=ROOT/"scripts/adjudicate_flagged_source_records_v1.py"
QUEUE_SHA="02bf940ce3b672e87218ed086ef7c082da9ed25e64c96e2a0c58b592d195675f"
STAGE1_REVIEW_SHA="c4c48c5242d2d2d220e8f398c00c69337812697aba102a3b9b1ecd05ff97e06c"
TARGET_REVIEW=BASE/"target_evidence_v2_attempt_002/target_evidence_review_receipt_v2.json"
OVERLAY_REVIEW=BASE/"current_state_overlay_v1_attempt_006/current_state_overlay_review_receipt_v1.json"
OUT=BASE/"flagged_source_gate_and_inputs_attempt_001"

def sha_file(p:Path)->str:
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def rows(p:Path):
 with p.open(encoding="utf-8") as f:
  for line in f: yield json.loads(line)
def write_json(p:Path,obj:Any): p.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def main():
 if OUT.exists(): raise FileExistsError(f"append-only output exists: {OUT}")
 if sha_file(QUEUE)!=QUEUE_SHA: raise ValueError("reviewed_stage1_queue_hash_mismatch")
 qdoc=json.loads(QUEUE.read_text(encoding="utf-8")); events=qdoc.get("flags")
 if not isinstance(events,list): raise ValueError("stage1_flag_array_missing")
 # Covariates are target-free. Build a complete alias mask before touching target rows.
 cov={r["observation_id"]:r for r in rows(COVAR)}
 if len(cov)!=11495: raise ValueError("covariate_population_count_mismatch")
 grouped={}
 for e in events:
  if e.get("source_confirmation_needed") is not True: continue
  oid=e.get("observation_id"); c=cov.get(oid)
  if c is None: raise ValueError("flag_not_in_covariate_inventory")
  if c.get("heldout_masked") is not False: continue
  if (e.get("source_listing_id"),e.get("property_cluster_id"))!=(c.get("source_listing_id"),c.get("property_cluster_id")):
   raise ValueError("flag_covariate_identity_mismatch")
  g=grouped.setdefault(oid,{"record_index":c["record_index"],"observation_id":oid,"source_listing_id":c["source_listing_id"],"property_cluster_id":c["property_cluster_id"],"heldout_masked":False,"source_confirmation_needed":True,"rule_ids":[]})
  if e.get("rule_id") not in g["rule_ids"]: g["rule_ids"].append(e.get("rule_id"))
 if len(grouped)!=3869: raise ValueError(f"reviewed_candidate_count_mismatch:{len(grouped)}")
 byidx={c["record_index"]:c for c in cov.values()}
 approved={g["observation_id"]:g for g in grouped.values()}
 # Target packet is already root-approved for the 9,299-row nonheldout scope;
 # fully decode only its identity-approved candidate records.
 candidates=set(approved); target_by={}
 id_re=re.compile(rb'"observation_id"\s*:\s*"([^"\\]+)"')
 with TARGET.open("rb") as f:
  for line in f:
   m=id_re.search(line)
   if not m: raise ValueError("target_line_identity_missing")
   oid=m.group(1).decode("ascii")
   if oid not in candidates: continue
   r=json.loads(line)
   g=approved[oid]; c=cov[oid]
   for k in ("record_index","source_listing_id","property_cluster_id"):
    expected=g[k]; actual=r.get(k)
    if actual!=expected: raise ValueError(f"target_identity_mismatch:{oid}:{k}")
   target_by[oid]=r
 if set(target_by)!=candidates: raise ValueError("candidate_target_packet_coverage_mismatch")
 base_overlay={r["observation_id"]:r for r in rows(OVERLAY)}
 trows=[]; orows=[]; auth=[]; qrows=[]; missing=[]; snapshots={}
 for oid,g in sorted(approved.items(),key=lambda kv:kv[1]["record_index"]):
  c=cov[oid]; src=target_by[oid]
  qrows.append(g)
  sp=c.get("provenance_raw_snapshot_path")
  rel=Path(sp.replace("\\","/")) if isinstance(sp,str) and sp else None
  snap=(ROOT/rel).resolve() if rel else None
  if snap is None or ROOT.resolve() not in snap.parents or not snap.is_file():
   srel=None; shash=None; missing.append(oid)
  else:
   if not re.match(rf"^{re.escape(str(g['source_listing_id']))}(?:-|\.html$)",snap.name,re.I): raise ValueError(f"snapshot_filename_identity_mismatch:{oid}")
   srel=snap.relative_to(ROOT).as_posix(); shash=None; snapshots[srel]=snap
  t={"record_index":g["record_index"],"observation_id":oid,"source_listing_id":g["source_listing_id"],"property_cluster_id":g["property_cluster_id"],
   "current_asking_price_vnd":src.get("current_asking_price_vnd"),"area_m2":src.get("current_area_m2"),"candidate_area_m2":src.get("current_area_m2"),
   "source_asking_price_vnd":src.get("source_asking_price_vnd"),"source_price_vnd":src.get("source_price_vnd"),"source_price_per_sqm_vnd":src.get("source_price_per_sqm_vnd"),
   "source_area_text":src.get("source_area_text"),"unit_tuple_price_vnd":src.get("unit_tuple_price_vnd"),"unit_tuple_area_m2":src.get("unit_tuple_area_m2"),
   "unit_tuple_source_row":src.get("unit_tuple_source_row"),"unit_tuple_extraction_method":src.get("unit_tuple_extraction_method"),"unit_tuple_evidence":src.get("unit_tuple_evidence"),
   "source_snapshot_path":srel,"source_snapshot_sha256":shash,"source_parser_version":c.get("provenance_raw_parser_version"),
   "source_json_path":c.get("source_path"),"source_evidence_sha256":c.get("source_sha256"),"source_byte_start":c.get("byte_start"),"source_byte_end":c.get("byte_end"),
   "current_target_status":src.get("current_status")}
  trows.append(t)
  o=base_overlay.get(oid)
  if o is None:
   o={"observation_id":oid,"source_listing_id":g["source_listing_id"],"property_cluster_id":g["property_cluster_id"],"protected":False,"source_match":True,
      "current_population_group":src.get("current_population_group"),"current_status":src.get("current_status"),"applied_correction_history":[]}
  if o.get("source_listing_id") not in (None,g["source_listing_id"]) or o.get("property_cluster_id") not in (None,g["property_cluster_id"]): raise ValueError(f"overlay_identity_mismatch:{oid}")
  if o.get("protected") is not False: raise ValueError(f"overlay_protected_candidate:{oid}")
  orows.append(o)
  auth.append({**{k:g[k] for k in ("record_index","observation_id","source_listing_id","property_cluster_id")},"heldout_masked":False,"source_snapshot_path":srel,"source_snapshot_sha256":shash})
 # Hash only the exact snapshot allowlist, in bounded parallel workers; never decode HTML here.
 with ThreadPoolExecutor(max_workers=12) as pool:
  snapshot_hashes=dict(zip(snapshots,pool.map(sha_file,snapshots.values())))
 for t in trows:
  if t["source_snapshot_path"] is not None: t["source_snapshot_sha256"]=snapshot_hashes[t["source_snapshot_path"]]
 for a in auth:
  if a["source_snapshot_path"] is not None: a["source_snapshot_sha256"]=snapshot_hashes[a["source_snapshot_path"]]
 if len({r["record_index"] for r in trows})!=len(trows): raise ValueError("duplicate_candidate_record_index")
 OUT.mkdir(parents=True,exist_ok=False)
 qpath=OUT/"flagged_source_queue_v1.json"; tpath=OUT/"flagged_source_target_subset_v1.jsonl"; opath=OUT/"flagged_source_current_overlay_subset_v1.jsonl"; gpath=OUT/"qa_root_gate_flagged_source_v1.json"
 qdoc={"schema_version":"avm.full-population-qa.flagged-source-queue.v1","status":"PASS","stage1_queue_path":QUEUE.relative_to(ROOT).as_posix(),"stage1_queue_sha256":QUEUE_SHA,"stage1_reviewer_receipt_sha256":STAGE1_REVIEW_SHA,"records":qrows}
 write_json(qpath,qdoc)
 for p,rs in ((tpath,trows),(opath,orows)):
  with p.open("x",encoding="utf-8",newline="\n") as f:
   for r in rs: f.write(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
 gate={"schema_version":"avm.full-population-qa.access-gate.v1","status":"PASS","phase":"FLAGGED_SOURCE_ADJUDICATION",
  "source_target_decode_authorized":True,"protected_target_decode_authorized":False,"source_confirmation_only":True,
  "producer_code_sha256":sha_file(ADJUDICATOR),"parser_code_sha256":sha_file(PARSER),"queue_sha256":sha_file(qpath),"target_packet_sha256":sha_file(tpath),"current_overlay_sha256":sha_file(opath),
  "authorized_record_count":len(auth),"authorized_records":auth,"stage1_queue_path":QUEUE.relative_to(ROOT).as_posix(),"stage1_queue_sha256":QUEUE_SHA,
  "stage1_reviewer_receipt_sha256":STAGE1_REVIEW_SHA,"target_producer_receipt_sha256":sha_file(BASE/"target_evidence_v2_attempt_002/target_evidence_producer_receipt_v2.json"),
  "target_reviewer_receipt_sha256":sha_file(TARGET_REVIEW),"covariate_packet_sha256":sha_file(COVAR),"current_overlay_receipt_sha256":sha_file(BASE/"current_state_overlay_v1_attempt_006/current_state_overlay_receipt_v1.json"),
  "current_overlay_review_sha256":sha_file(OVERLAY_REVIEW),"missing_snapshot_count":len(missing),"missing_snapshot_observation_ids":missing,
  "protected_snapshot_or_target_reads":0,"root_authorization_note":"Root GO on 2026-10-13 after Stage1 attempt002 queue PASS and adjudicator exact-hash review PASS."}
 write_json(gpath,gate)
 receipt={"schema_version":"avm.full-population-qa.flagged-source-gate-build-receipt.v1","status":"PASS","candidate_rows":len(auth),"protected_rows_in_gate":0,
  "snapshot_hashes_pinned":len(auth)-len(missing),"missing_snapshot_rows":len(missing),"stage1_event_count":len(events),"stage1_queue_sha256":QUEUE_SHA,
  "stage1_reviewer_receipt_sha256":STAGE1_REVIEW_SHA,"queue_path":qpath.relative_to(ROOT).as_posix(),"queue_sha256":sha_file(qpath),
  "target_packet_path":tpath.relative_to(ROOT).as_posix(),"target_packet_sha256":sha_file(tpath),"overlay_path":opath.relative_to(ROOT).as_posix(),"overlay_sha256":sha_file(opath),
  "gate_path":gpath.relative_to(ROOT).as_posix(),"gate_sha256":sha_file(gpath),"candidate_source_snapshot_ids":len(auth),"target_only_allowed_rows_decoded":len(target_by)}
 write_json(OUT/"gate_build_receipt_v1.json",receipt)
 print(json.dumps({k:receipt[k] for k in ("status","candidate_rows","protected_rows_in_gate","snapshot_hashes_pinned","missing_snapshot_rows","target_only_allowed_rows_decoded","gate_sha256")},indent=2))
if __name__=="__main__":main()
