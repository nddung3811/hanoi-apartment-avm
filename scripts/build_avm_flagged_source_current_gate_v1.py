"""Build a new 2,617-row current-only adjudication gate from reviewed inputs."""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001"
OLD=BASE/"flagged_source_gate_and_inputs_attempt_001"
SCOPE=BASE/"flagged_source_current_scope_attempt_001/scope_revision_manifest_v2.json"
OVERLAY_REVIEW=BASE/"current_state_overlay_v1_attempt_006/current_state_overlay_review_receipt_v1.json"
STAGE1_REVIEW=BASE/"integrity_audit_stage1_full_population_attempt_002/reviewer_stage1_attempt002_review_luna.json"
PRODUCER=ROOT/"scripts/adjudicate_flagged_source_records_v1.py"
PARSER=ROOT/"src/avm/parsing/batdongsan.py"
OUT=BASE/"flagged_source_current_adjudication_attempt_003"
SUPERSEDED_GATE=BASE/"flagged_source_current_adjudication_attempt_002/qa_root_gate_current_v1.json"
EXPECTED=2617

def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()
def readj(p:Path): return json.loads(p.read_text(encoding="utf-8"))
def readjl(p:Path):
 with p.open(encoding="utf-8") as f:
  for line in f: yield json.loads(line)
def writej(p:Path,x): p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def writejl(p:Path,rows):
 with p.open("x",encoding="utf-8",newline="\n") as f:
  for r in rows: f.write(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")

def main():
 if OUT.exists(): raise FileExistsError(f"append-only output exists: {OUT}")
 oldq=readj(OLD/"flagged_source_queue_v1.json")
 oldgate=readj(OLD/"qa_root_gate_flagged_source_v2.json")
 qrows=oldq.get("records",[]); orows=list(readjl(OLD/"flagged_source_current_overlay_subset_v1.jsonl"))
 # Current membership is established by reviewed overlay rows already narrowed
 # to the source-confirm candidate queue; null membership rows are excluded.
 allowed_overlay={r["observation_id"]:r for r in orows if r.get("current_population_group") in {"old_overlap","new_proxy","new_clean"}}
 if len(allowed_overlay)!=EXPECTED: raise ValueError(f"current_overlay_candidate_count:{len(allowed_overlay)}")
 queue={r["observation_id"]:r for r in qrows if r["observation_id"] in allowed_overlay}
 if len(queue)!=EXPECTED: raise ValueError(f"current_candidate_count:{len(queue)}")
 auth0={r["observation_id"]:r for r in oldgate.get("authorized_records",[])}
 if not set(queue)<=set(auth0): raise ValueError("current_candidate_missing_prior_gate_identity")
 target_src=OLD/"flagged_source_target_subset_v1.jsonl"
 selected_targets={}; id_re=re.compile(rb'"observation_id"\s*:\s*"([^"\\]+)"')
 with target_src.open("rb") as f:
  for line in f:
   m=id_re.search(line)
   if not m: raise ValueError("target_line_identity_missing")
   oid=m.group(1).decode("ascii")
   if oid not in queue: continue
   row=json.loads(line)
   for k in ("record_index","observation_id","source_listing_id","property_cluster_id"):
    if row.get(k)!=queue[oid].get(k): raise ValueError(f"target_identity_mismatch:{oid}:{k}")
   selected_targets[oid]=row
 if set(selected_targets)!=set(queue): raise ValueError("current_target_coverage_mismatch")
 newq={**oldq,"records":sorted(queue.values(),key=lambda r:r["record_index"]),"current_scope_manifest_path":SCOPE.relative_to(ROOT).as_posix(),"current_scope_manifest_sha256":sha(SCOPE)}
 trows=[selected_targets[oid] for oid in sorted(queue,key=lambda oid:queue[oid]["record_index"])]
 current_overlay=[allowed_overlay[oid] for oid in sorted(queue,key=lambda oid:queue[oid]["record_index"])]
 auth=[auth0[oid] for oid in sorted(queue,key=lambda oid:queue[oid]["record_index"])]
 if any(r.get("heldout_masked") is not False for r in auth) or any(r.get("protected") is not False or r.get("source_match") is not True for r in current_overlay):
  raise ValueError("protected_or_unmatched_record_in_current_gate")
 # Pin source bytes before any body decode; only the current approved allowlist
 # is hashed. A mismatch aborts without publishing the gate.
 for r in auth:
  p=(ROOT/r["source_snapshot_path"]).resolve()
  if ROOT.resolve() not in p.parents or not p.is_file() or sha(p)!=r["source_snapshot_sha256"]:
   raise ValueError(f"current_snapshot_path_or_hash_mismatch:{r['observation_id']}")
 gate={"schema_version":"avm.full-population-qa.access-gate.v1","status":"PASS","phase":"FLAGGED_SOURCE_ADJUDICATION",
  "source_target_decode_authorized":True,"protected_target_decode_authorized":False,"source_confirmation_only":True,
  "producer_code_sha256":sha(PRODUCER),"parser_code_sha256":sha(PARSER),
  "authorized_record_count":len(auth),"authorized_records":auth,
  "stage1_queue_path":oldq.get("stage1_queue_path"),"stage1_queue_sha256":oldq.get("stage1_queue_sha256"),
  "stage1_reviewer_receipt_sha256":oldq.get("stage1_reviewer_receipt_sha256"),
  "current_scope_manifest_path":SCOPE.relative_to(ROOT).as_posix(),"current_scope_manifest_sha256":sha(SCOPE),
  "current_overlay_review_receipt_sha256":sha(OVERLAY_REVIEW),"current_only_candidate_count":EXPECTED,
  "supersedes_gate_sha256":sha(SUPERSEDED_GATE),
  "protected_snapshot_or_target_reads":0,
  "root_authorization_note":"Root GO, 2026-10-13: re-run only 2,617 source-confirm candidates in trusted DEV+research current scope with exact reviewed producer hash; no other source/action rows."}
 # Stage all inputs in a new unique directory; no overwrite or mixed fixed-name output.
 stage=OUT.with_name(OUT.name+".building")
 if stage.exists(): raise FileExistsError(f"staging path exists: {stage}")
 stage.mkdir(parents=True)
 qpath=stage/"flagged_source_current_queue_v1.json"; tpath=stage/"flagged_source_current_target_v1.jsonl"; opath=stage/"flagged_source_current_overlay_v1.jsonl"; gpath=stage/"qa_root_gate_current_v1.json"
 writej(qpath,newq); writejl(tpath,trows); writejl(opath,current_overlay)
 gate.update({"queue_sha256":sha(qpath),"flag_queue_sha256":sha(qpath),"target_packet_sha256":sha(tpath),"current_overlay_sha256":sha(opath)})
 writej(gpath,gate)
 receipt={"schema_version":"avm.full-population-qa.current-source-gate-build-receipt.v1","status":"PASS","candidate_rows":len(auth),"protected_rows_in_gate":0,
  "snapshot_hashes_preflighted":len(auth),"current_scope_manifest_path":SCOPE.relative_to(ROOT).as_posix(),"current_scope_manifest_sha256":sha(SCOPE),
  "supersedes_gate_sha256":gate["supersedes_gate_sha256"],"producer_code_sha256":gate["producer_code_sha256"],"parser_code_sha256":gate["parser_code_sha256"],
  "queue_sha256":sha(qpath),"target_packet_sha256":sha(tpath),"overlay_sha256":sha(opath),"gate_sha256":sha(gpath),
  "inputs":{"queue":qpath.name,"target_packet":tpath.name,"current_overlay":opath.name,"gate":gpath.name}}
 writej(stage/"current_source_gate_build_receipt_v1.json",receipt)
 stage.rename(OUT)
 print(json.dumps(receipt,sort_keys=True,indent=2))

if __name__=="__main__": main()
