"""TASK16 target-free U0 source refresh."""
from __future__ import annotations
import hashlib, json, platform, re, time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
TASK_ID="16_project_district_recovery"
PACKAGE=ROOT/"reports/avm/coordination_v115/luna_research_plan/run_20261009_district_recovery"
DELIVERY=ROOT/"reports/avm/coordination_v115/luna_delivery"/TASK_ID
COHORT=ROOT/"reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
BASE=ROOT/"reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5"
F2_MANIFEST=BASE/"manifest.json"; F2_OVERLAY=BASE/"feature_overlay.json"
PROJECT_SOURCE=ROOT/"data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json"
CANDIDATE_DIR=ROOT/"data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895"
CANDIDATE_MANIFEST=CANDIDATE_DIR/"manifest.json"; FROZEN_RAW=CANDIDATE_DIR/"frozen_raw.json"
TEMPORAL_ROOT=ROOT/"reference/administrative/temporal_v2"
TEMPORAL_MANIFEST=TEMPORAL_ROOT/"derived/manifest_v1.json"
TEMPORAL_CHILDREN={
"derived/coverage_v1.json":TEMPORAL_ROOT/"derived/coverage_v1.json",
"derived/official_conversion_audit_v1.json":TEMPORAL_ROOT/"derived/official_conversion_audit_v1.json",
"relations/vn-01_2025_01_01_to_2025_07_01.json":TEMPORAL_ROOT/"relations/vn-01_2025_01_01_to_2025_07_01.json",
"sources/historical_province_scope_names_v1.json":TEMPORAL_ROOT/"sources/historical_province_scope_names_v1.json",
"sources/registry_v1.json":TEMPORAL_ROOT/"sources/registry_v1.json",
"units/vn-01_2024_09_01.json":TEMPORAL_ROOT/"units/vn-01_2024_09_01.json",
"units/vn-01_2025_01_01.json":TEMPORAL_ROOT/"units/vn-01_2025_01_01.json",
"units/vn-01_2025_07_01.json":TEMPORAL_ROOT/"units/vn-01_2025_07_01.json"}
PRIOR=DELIVERY/"run_20261009T163000Z"; PRIOR_MANIFEST=PRIOR/"manifest.json"
EXPECTED={"prior_manifest":"0f661a3d8666a4286a9f014a10ed3748f08f4e50fc2980b476f03147cbfe5f2a",
"f2_manifest":"022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
"f2_overlay":"43a7b1b54eb463e1c673e54b6881d720e5574361a347aaa49a95d52645a4e9ec",
"cohort":"435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
"project_source":"f5bc4279cbed51647f844638f6e09293d06fb34e1d0969c50cc36bc3c8a35d5d",
"candidate_manifest":"1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
"frozen_raw_actual":"61d18cfb45a871062ef4f17c82abbe60ce5fe734def8cc45a9ee53d1c2896901",
"frozen_raw_manifest_expected":"7276542f544580bb188b3df5185199e34feee6cdccc0792815da691fc84680b7",
"temporal_manifest":"6a33951eac78b4b1c7ecb434dabfe71eef48f95a5f94462f60b74de5eef34ae7"}
NINE={"46269709:confirmed_unit","46273634:confirmed_unit","46273859:confirmed_unit","46280040:confirmed_unit","46280152:confirmed_unit","46283050:confirmed_unit","46296265:confirmed_unit","46306173:confirmed_unit","46311404:confirmed_unit"}
STALE="Huy\u1ec7n Thanh Quan"
PAT=re.compile(r"(?<![\w])(?P<prefix>qu\u1eadn|huy\u1ec7n|th\u1ecb\s+x\u00e3|th\u00e0nh\s+ph\u1ed1|tp\.?)\s+(?P<name>[^,;()]+)",re.I)
PREFIX={"qu\u1eadn":"Qu\u1eadn","huy\u1ec7n":"Huy\u1ec7n","th\u1ecb x\u00e3":"Th\u1ecb x\u00e3","th\u00e0nh ph\u1ed1":"Th\u00e0nh ph\u1ed1","tp":"Th\u00e0nh ph\u1ed1"}
CITY={"h\u1ed3 ch\u00ed minh","h\u00e0 n\u1ed9i","\u0111\u00e0 n\u1eb5ng","c\u1ea7n th\u01a1","h\u1ea3i ph\u00f2ng"}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""): h.update(b)
 return h.hexdigest()
def load(p):
 with p.open(encoding="utf-8") as f:return json.load(f)
def wj(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
def wt(p,x):p.write_text(x.rstrip()+"\n",encoding="utf-8",newline="\n")

EXPECTED.update({
 "package_handoff":"eafcbf0db2bd6e58cc71cf18da7b37543f7d09b0a19e92245022a974fd317f10",
 "package_manifest":"fbb30d336269ed7102ec51ab0b02961a668bfaba7104ab0c2e5ab952b3af8150",
 "missing_train_queue":"18aeccc012fc1a7ad311d31cbcb5a67e35e959f2bee90cd168693efbc4079d5d",
 "prompt":"5113f4d1c66a89e5c8f75ea2db7f693260816bb3a0d405d082de5363434c658c"})

def iter_objects(path,key):
 marker=f'"{key}"';started=False;cur=None;stack=[];quoted=False;esc=False
 with path.open(encoding="utf-8") as f:
  for line in f:
   i=0
   if not started:
    at=line.find(marker)
    if at<0:continue
    a=line.find("[",at+len(marker))
    if a<0:continue
    started=True;i=a+1
   while i<len(line):
    c=line[i];i+=1
    if cur is None:
     if c=="{":cur=[c];stack=["}"];quoted=False;esc=False
     elif c=="]":return
     continue
    cur.append(c)
    if quoted:
     if esc:esc=False
     elif c=="\\":esc=True
     elif c=='"':quoted=False
     continue
    if c=='"':quoted=True
    elif c=="{":stack.append("}")
    elif c=="[":stack.append("]")
    elif c in "}]":
     if not stack or c!=stack.pop():raise ValueError(f"bad JSON structure: {path}")
     if not stack:yield "".join(cur);cur=None
 if cur is not None or not started:raise ValueError(f"missing array {key}: {path}")
def select(path,key,idkey,wanted):
 out={};rx=re.compile(rf'"{re.escape(idkey)}"\s*:\s*"([^\"]+)"')
 for raw in iter_objects(path,key):
  m=rx.search(raw)
  if not m or m.group(1) not in wanted:continue
  row=json.loads(raw);rid=str(row.get(idkey))
  if rid in out:raise ValueError(f"duplicate ID {rid}")
  out[rid]=row
 if wanted-out.keys():raise ValueError(f"selected IDs missing: {len(wanted-out.keys())}")
 return out
def cohort_ids():
 lines=[];found=False
 with COHORT.open(encoding="utf-8") as f:
  for line in f:
   if not found:
    if '"partitions"' in line and "{" in line:found=True
    continue
   if line.lstrip().startswith('"test"'):break
   lines.append(line)
 body="".join(lines).rstrip().removesuffix(",")
 p=json.loads('{"partitions": {'+body+'}}')["partitions"]
 tr=p["train"]["b_ids"];va=p["validation"]["b_ids"]
 if len(tr)!=4072 or len(set(tr))!=4072 or len(va)!=949 or len(set(va))!=949 or set(tr)&set(va):raise ValueError("cohort drift")
 return tr,va
def contract(r):
 f=r.get("feature_values") or {};st=f.get("structural") or {};f1=f.get("f1_frozen") or {}
 return {"observation_id":r.get("observation_id"),"source_listing_id":r.get("source_listing_id"),"partition":r.get("partition"),
 "district_raw":st.get("district"),"city_raw":st.get("city"),"project_id":f1.get("project_id")}
def districts(text):
 if not isinstance(text,str):return []
 out=[];seen=set()
 for m in PAT.finditer(text):
  pre=re.sub(r"\s+"," ",m["prefix"].casefold()).replace(".","").strip();name=re.sub(r"\s+"," ",m["name"].strip(" .\t\r\n"))
  if not name or name.casefold() in CITY or pre not in PREFIX:continue
  val=PREFIX[pre]+" "+name
  if val not in seen:out.append({"value":val,"excerpt":text[max(0,m.start()-50):min(len(text),m.end()+70)]});seen.add(val)
 return out
def source_id(pid):
 return pid.split(":",1)[1][2:] if isinstance(pid,str) and pid.startswith("batdongsan:pj") else None
def project_path(rel):
 if not isinstance(rel,str) or not rel:return None
 root=(ROOT/"data/raw/project_html").resolve();p=(root/rel.replace("\\","/")).resolve()
 try:p.relative_to(root)
 except ValueError:return None
 return p
def verify_inputs():
 if sha(PRIOR_MANIFEST)!=EXPECTED["prior_manifest"]:raise ValueError("pinned old TASK16 manifest drift")
 prior=load(PRIOR_MANIFEST);outs=prior.get("output_hashes_excluding_manifest_and_handoff",{})
 if len(outs)!=11:raise ValueError("old run must pin 11 outputs")
 hashes={"prior_manifest":EXPECTED["prior_manifest"]}
 for n,h in outs.items():
  p=PRIOR/n
  if not p.is_file() or sha(p)!=h:raise ValueError(f"prior output hash mismatch: {n}")
  hashes["prior_output:"+n]=h
 paths={"f2_manifest":F2_MANIFEST,"f2_overlay":F2_OVERLAY,"cohort":COHORT,"project_source":PROJECT_SOURCE,
 "candidate_manifest":CANDIDATE_MANIFEST,"frozen_raw":FROZEN_RAW,"temporal_manifest":TEMPORAL_MANIFEST,
 "package_handoff":PACKAGE/"handoff.json","package_manifest":PACKAGE/"manifest.json",
 "missing_train_queue":PACKAGE/"missing_train_queue.json","prompt":PACKAGE/"16_project_district_recovery_prompt.txt"}
 for k,p in paths.items():
  if not p.is_file():raise FileNotFoundError(p)
  h=sha(p)
  if EXPECTED.get(k) and h!=EXPECTED[k]:raise ValueError(f"input hash mismatch {k}: {h}")
  hashes[k]=h
 cm=load(CANDIDATE_MANIFEST)
 if cm.get("frozen_raw_sha256")!=EXPECTED["frozen_raw_manifest_expected"]:raise ValueError("frozen raw manifest pin drift")
 if hashes["frozen_raw"]!=EXPECTED["frozen_raw_actual"]:raise ValueError("frozen raw actual pin drift")
 tm=load(TEMPORAL_MANIFEST);temp={}
 for rel,p in TEMPORAL_CHILDREN.items():
  actual=sha(p) if p.is_file() else None;exp=(tm.get("artifact_sha256") or {}).get(rel)
  temp[rel]={"expected_sha256":exp,"actual_sha256":actual,"hash_match":bool(actual and actual==exp),"used_for_mapping":False}
 hashes["temporal_children"]={k:v["actual_sha256"] for k,v in temp.items()}
 return hashes,prior,temp,cm
def prior_dian_evidence():
 data=load(PRIOR/"adjudication.json");r=next((x for x in data.get("records",[]) if x.get("observation_id")=="43521780:confirmed_unit"),None);out=[]
 for item in (r or {}).get("evidence",[]):
  val=item.get("source_path");scope=item.get("source_scope")
  if not val:continue
  root=(ROOT/"data/raw/detail_html").resolve() if scope=="listing" else (ROOT/"data/raw/project_html").resolve()
  p=(ROOT/val.replace("\\","/")).resolve()
  try:p.relative_to(root)
  except ValueError:continue
  actual=sha(p) if p.is_file() else None
  out.append({**item,"current_snapshot_sha256":actual,"snapshot_hash_match":bool(actual and actual==item.get("source_sha256"))})
 return out

def project_candidate(oid,b,records,statuses):
 pid=b.get("project_id");sid=source_id(pid);rec=records.get(sid or "");st=statuses.get(sid or "", {})
 addr=(rec or {}).get("address") or (rec or {}).get("location");labels=districts(addr) if st.get("hash_match") else []
 vals=sorted({x["value"] for x in labels});ev=[]
 if vals:
  prov=rec.get("provenance") or {}
  ev=[{"source_type":"verified_project_snapshot","source_scope":"project","source_field":"address",
       "source_path":st.get("source_path"),"source_sha256":st.get("actual_sha256"),"source_artifact":"project_source_records",
       "source_artifact_sha256":EXPECTED["project_source"],"source_record_locator":f"detail_records[source_project_id={sid}].address",
       "fetched_at_utc":prov.get("fetched_at_utc"),"value":x["value"],"excerpt":re.sub(r"\s+"," ",x["excerpt"]).strip()[:320],"confidence":"medium"} for x in labels]
 accepted=len(vals)==1 and bool(ev)
 reason="none_after_source_resolution" if accepted else ("project_source_unavailable_or_hash_mismatch" if not st.get("hash_match") else ("source_conflict" if len(vals)>1 else "current_only_incompatible_legacy"))
 return {"observation_id":oid,"verified_project_id":pid,"source_district_candidate":vals[0] if accepted else None,
 "district_candidate_legacy":{"namespace":"legacy_district","value":vals[0] if accepted else None,"status":"accept_for_candidate_review" if accepted else "abstain",
 "confidence":"medium" if accepted else "none","missing_reason":reason,"source_scope":"project" if accepted else "none","evidence":ev},
 "status":"accept_for_candidate_review" if accepted else "abstain","confidence":"medium" if accepted else "none","missing_reason":reason,
 "source_scope":"project" if accepted else "none","evidence":ev,"method":["exact_u0_project_id_verified_snapshot" if accepted else reason],"target_used":False,"approval_status":"proposed"}
def run(run_id,command=None):
 if not re.fullmatch(r"[A-Za-z0-9_.-]+",run_id):raise ValueError("invalid run_id")
 command=command or f"python scripts/run_luna_16_project_district_recovery.py --run-id {run_id}"
 started=time.perf_counter();started_at=datetime.now(timezone.utc).isoformat()
 hashes,prior_manifest,temporal,candidate_manifest=verify_inputs()
 package_handoff=load(PACKAGE/"handoff.json");package_manifest=load(PACKAGE/"manifest.json");queue_data=load(PACKAGE/"missing_train_queue.json")
 queue=queue_data.get("records",[])
 if queue_data.get("target_included") is not False or len(queue)!=130:raise ValueError("missing queue schema/count drift")
 train,val=cohort_ids();wanted=set(train+val);raw_u0=select(F2_OVERLAY,"records","observation_id",wanted);base={i:contract(raw_u0[i]) for i in train+val}
 for i in train:
  if raw_u0[i].get("target_included") is not False or base[i]["partition"]!="train":raise ValueError(f"U0 train contract failed {i}")
 for i in val:
  if raw_u0[i].get("target_included") is not False or base[i]["partition"]!="validation":raise ValueError(f"U0 validation contract failed {i}")
 missing={i for i in train if not base[i].get("district_raw")};val_missing={i for i in val if not base[i].get("district_raw")}
 if len(missing)!=130:raise ValueError(f"U0 train missing count changed: {len(missing)}")
 queue_ids={str(r.get("observation_id")) for r in queue};queue_exact=queue_ids==missing
 old_overlay=load(PRIOR/"district_candidate_overlay_train.json")
 if old_overlay.get("target_included") is not False or len(old_overlay.get("records",[]))!=4072:raise ValueError("prior overlay contract failed")
 old={r["observation_id"]:r for r in old_overlay["records"]}
 if set(old)!=set(train):raise ValueError("prior train IDs differ from pinned U0 cohort")
 prior_deltas={i for i in train if old[i].get("district_raw")!=base[i].get("district_raw")}
 if prior_deltas!=NINE:raise ValueError(f"prior district delta ID set changed ({len(prior_deltas)})")
 for i in NINE:
  if base[i].get("district_raw") is not None or old[i].get("district_raw")!=STALE:raise ValueError(f"nine stale candidate mismatch {i}")
 all_missing=missing|val_missing;source_ids={source_id(base[i].get("project_id")) for i in all_missing};source_ids.discard(None)
 src=load(PROJECT_SOURCE);records={str(r.get("source_project_id")):r for r in src.get("detail_records",[]) if str(r.get("source_project_id")) in source_ids}
 statuses={}
 for sid in source_ids:
  rec=records.get(sid);prov=(rec or {}).get("provenance") or {};rel=prov.get("snapshot_path");p=project_path(rel) if rel else None
  actual=sha(p) if p and p.is_file() else None;expected=prov.get("snapshot_sha256")
  statuses[sid]={"source_project_id":sid,"source_path":"data/raw/project_html/"+str(rel).replace("\\","/") if rel else None,
   "expected_sha256":expected,"actual_sha256":actual,"hash_match":bool(actual and expected==actual),"fetched_at_utc":prov.get("fetched_at_utc"),
   "availability":"verified" if actual and expected==actual else "abstain_unavailable_or_hash_mismatch"}
 decisions={i:project_candidate(i,base[i],records,statuses) for i in all_missing}
 old_overlay_hash=prior_manifest["output_hashes_excluding_manifest_and_handoff"]["district_candidate_overlay_train.json"]
 for i in NINE:
  pointer={"source_type":"prior_task16_non_authoritative_raw_candidate","source_scope":"historical_candidate_only","source_artifact":"district_candidate_overlay_train.json",
   "source_artifact_sha256":old_overlay_hash,"source_record_locator":f"records[observation_id={i}].district_raw","value":STALE,
   "verification_status":"non_authoritative_unverified_source_value","decision":"rejected_not_applicable_abstain"}
  decisions[i].update({"source_district_candidate":STALE,"district_candidate_legacy":{"namespace":"legacy_district","value":None,"status":"abstain","confidence":"none",
   "missing_reason":"listing_snapshot_unavailable","source_scope":"historical_candidate_only","evidence":[pointer]},"status":"abstain","confidence":"none",
   "missing_reason":"listing_snapshot_unavailable","source_scope":"historical_candidate_only","evidence":[pointer],"method":["prior_raw_candidate_rejected","listing_snapshot_unavailable"],
   "prior_status":"rejected_not_applicable"})
 dian_ev=[e for e in prior_dian_evidence() if e.get("snapshot_hash_match")];dian_labels=sorted({e.get("value") for e in dian_ev if e.get("value")})
 dian="43521780:confirmed_unit"
 if dian in decisions:
  decisions[dian].update({"source_district_candidate":None,"district_candidate_legacy":{"namespace":"legacy_district","value":None,"status":"abstain","confidence":"none",
   "missing_reason":"source_conflict","source_scope":"none","evidence":dian_ev},"status":"abstain","confidence":"none","missing_reason":"source_conflict","source_scope":"none",
   "evidence":dian_ev,"method":["verified_source_labels_reviewed","epoch_not_resolved_no_prefix_alias"],"temporal_review":{"required":True,"status":"unresolved_without_row_epoch",
   "labels":dian_labels,"prefix_difference_alone_is_not_identity_evidence":True}})
 def make_overlay(ids,part):
  rows=[]
  for i in ids:
   b=base[i];d=decisions.get(i,{"source_district_candidate":None,"evidence":[],"district_candidate_legacy":{"namespace":"legacy_district","value":None,"status":"reject","confidence":"none","missing_reason":"not_applicable","source_scope":"none","evidence":[]}})
   rows.append({"observation_id":i,"source_listing_id":b.get("source_listing_id"),"partition":part,"district_raw":b.get("district_raw"),"city_raw":b.get("city_raw"),
    "project_id":b.get("project_id"),"source_district_candidate":d.get("source_district_candidate"),"source_district_evidence":d.get("evidence",[]),
    "district_candidate_legacy":d["district_candidate_legacy"],"target_included":False})
  return rows
 tr_overlay=make_overlay(train,"train");va_overlay=make_overlay(val,"validation")

 train_dec=[decisions[i] for i in train if i in missing];va_dec=[decisions[i] for i in val if i in val_missing]
 def make_diff(ids,overlay,oldrows=None):
  by={r["observation_id"]:r for r in overlay};rows=[];bad=[]
  for i in ids:
   b=base[i];cur=by[i];oldrow=(oldrows or {}).get(i,{})
   fields=["district_raw","city_raw","project_id","source_listing_id","partition"]
   mis=[f for f in fields if cur.get(f)!=b.get(f)]
   if mis:bad.append({"observation_id":i,"fields":mis})
   rows.append({"observation_id":i,"u0_district_raw":b.get("district_raw"),"u0_city_raw":b.get("city_raw"),"u0_project_id":b.get("project_id"),
    "prior_task16_district_raw":oldrow.get("district_raw"),"prior_task16_city_raw":oldrow.get("city_raw"),"prior_task16_project_id":oldrow.get("project_id"),
    "district_raw_delta_vs_prior":bool(oldrows) and oldrow.get("district_raw")!=b.get("district_raw"),
    "source_district_candidate":cur.get("source_district_candidate"),"district_candidate_legacy":cur.get("district_candidate_legacy")})
  prior_delta=[r for r in rows if r["district_raw_delta_vs_prior"]]
  return {"rows":len(ids),"authoritative_source":"pinned U0 feature_overlay only","fields_checked":fields,"refreshed_overlay_mismatches":bad,
   "raw_preservation_delta_count":len(bad),"prior_task16_district_delta_count":len(prior_delta),"prior_task16_district_differences":prior_delta,"all_rows":rows}
 train_diff=make_diff(train,tr_overlay,old);val_diff=make_diff(val,va_overlay)
 if train_diff["raw_preservation_delta_count"] or val_diff["raw_preservation_delta_count"]:raise ValueError("U0 raw preservation failed")
 contract_diff={"schema_version":"luna-task16-source-contract-diff-v3","authority":{"district_raw":"U0 feature_values.structural.district","city_raw":"U0 feature_values.structural.city",
  "project_id":"U0 feature_values.f1_frozen.project_id","candidate_dataset_or_adapted_view_used":False},"train":train_diff,"validation":val_diff,
  "queue_reconciliation":{"u0_train_missing_count":len(missing),"prior_queue_count":len(queue_ids),"exact_id_set_match":queue_exact,
   "queue_only_ids":sorted(queue_ids-missing),"u0_missing_only_ids":sorted(missing-queue_ids),"decision_universe":"actual U0 missing IDs"},
  "known_nine_stale_raw_values":[{"observation_id":i,"u0_district_raw":base[i]["district_raw"],"prior_task16_district_raw":old[i]["district_raw"],
   "prior_status":(old[i].get("district_candidate_legacy") or {}).get("status"),"source_district_candidate":STALE,
   "evidence_status":"prior overlay pointer only; non-authoritative and unverified against frozen raw","source_artifact_sha256":old_overlay_hash,
   "decision":"rejected_not_applicable_abstain"} for i in sorted(NINE)],
  "dian_case_43521780_confirmed_unit":{"status":"unresolved","verified_source_labels":dian_labels,"evidence":dian_ev,
   "reason":"no row-specific listing epoch/address link to distinguish temporal naming from a true conflict","prefix_difference_alone_is_not_entity_equivalence":True,
   "official_general_context":[{"url":"https://congbao.chinhphu.vn/van-ban/nghi-quyet-so-04-nq-cp-7341/3990.htm","description":"General legal chronology dated 2011-01-13; not a row-level resolution."},
    {"url":"https://congbao.chinhphu.vn/van-ban/nghi-quyet-so-857-nq-ubtvqh14-30656/29867.htm","description":"General legal chronology dated 2020-01-10; not a row-level resolution."}]},
  "source_availability":{"listing_source":"abstain; frozen_raw hash differs from manifest and was not parsed","frozen_raw_actual_sha256":hashes["frozen_raw"],
   "frozen_raw_manifest_expected_sha256":candidate_manifest.get("frozen_raw_sha256"),"frozen_raw_hash_match":False,"project_source_sha256":hashes["project_source"],
   "project_snapshots":statuses,"temporal_manifest_sha256":hashes["temporal_manifest"],"temporal_children":temporal,"temporal_mapping_used":False}}
 # Training-only registry. Validation rows are applied independently and never
 # contribute to a shared candidate or lookup table.
 registry=[]
 train_pids=sorted({base[i].get("project_id") for i in missing if base[i].get("project_id")})
 for pid in train_pids:
  sid=source_id(pid);rec=records.get(sid or "");st=statuses.get(sid or "", {});addr=(rec or {}).get("address") or (rec or {}).get("location")
  registry.append({"project_id":pid,"source_project_id":sid,"source_address_raw":addr if st.get("hash_match") else None,
   "source_snapshot_path":st.get("source_path"),"source_snapshot_sha256":st.get("actual_sha256"),"source_dataset_sha256":EXPECTED["project_source"],
   "project_source_candidates":sorted({x["value"] for x in districts(addr)}) if st.get("hash_match") else [],
   "linkage_status":"exact_verified_project_id" if st.get("hash_match") else "abstain"})
 out=DELIVERY/run_id
 if out.exists():raise FileExistsError(f"run already exists: {out}")
 out.mkdir(parents=True,exist_ok=False)
 wj(out/"adjudication.json",{"schema_version":"luna-task16-adjudication-v3","task_id":TASK_ID,"partition":"train","target_used":False,"approval_status":"proposed","records":train_dec})
 wj(out/"adjudication_validation.json",{"schema_version":"luna-task16-adjudication-validation-v2","task_id":TASK_ID,"partition":"validation","target_used":False,"approval_status":"proposed","source_policy":"same exact source policy; row-wise apply; no validation lookup learning","records":va_dec})
 wj(out/"district_candidate_overlay_train.json",{"schema_version":"luna-task16-overlay-v3","join_key":"observation_id","join_cardinality":"1:1","partition":"train","target_included":False,"records":tr_overlay})
 wj(out/"district_candidate_overlay_validation.json",{"schema_version":"luna-task16-overlay-validation-v2","join_key":"observation_id","join_cardinality":"1:1","partition":"validation","target_included":False,"records":va_overlay})
 wj(out/"source_contract_diff.json",contract_diff)
 wj(out/"project_district_registry.json",{"schema_version":"luna-task16-project-registry-v2","partition":"train_only","records":registry})
 wj(out/"unresolved_queue.json",{"partition":"train","target_included":False,"records":[d for d in train_dec if d["status"]!="accept_for_candidate_review"]})
 wj(out/"unresolved_queue_validation.json",{"partition":"validation","target_included":False,"records":[d for d in va_dec if d["status"]!="accept_for_candidate_review"]})
 wj(out/"missing_reason_dictionary.json",{"recovery_is_proposed_only":True,"reasons":{"listing_snapshot_unavailable":"Frozen raw declaration mismatch; abstain.",
  "source_conflict":"Source labels conflict or epoch is unresolved.","project_source_unavailable_or_hash_mismatch":"Exact project snapshot unavailable or hash failed.",
  "current_only_incompatible_legacy":"No explicit legacy district in exact project address.","none_after_source_resolution":"Single exact project snapshot label; proposed only."}})

 train_existing=4072-len(missing);val_existing=sum(bool(base[i].get("district_raw")) for i in val)
 wj(out/"coverage_before_after.json",{"schema_version":"luna-task16-coverage-v3","authority":"pinned U0 feature overlay",
  "train":{"rows":4072,"u0_missing_before":len(missing),"accepted_for_candidate_review":sum(d["status"]=="accept_for_candidate_review" for d in train_dec),
   "unresolved_missing":sum(d["status"]!="accept_for_candidate_review" for d in train_dec),"existing_district_preserved":train_existing,"raw_preservation_delta":0},
  "validation":{"rows":949,"u0_missing_before":len(val_missing),"accepted_for_candidate_review":sum(d["status"]=="accept_for_candidate_review" for d in va_dec),
   "unresolved_missing":sum(d["status"]!="accept_for_candidate_review" for d in va_dec),"existing_district_preserved":val_existing,"raw_preservation_delta":0},
  "validation_lookup_learning":False,"status_counts":{"train":dict(Counter(d["status"] for d in train_dec)),"validation":dict(Counter(d["status"] for d in va_dec))}})
 wj(out/"evaluation_plan.json",{"status":"not_run_by_design","scope":"source refresh only","train_ids":4072,"validation_ids":949,"test_rows_loaded":False,"model_benchmark":False,"official_adoption":False})
 runtime=time.perf_counter()-started
 summary={"schema_version":"luna-task16-summary-v3","task_id":TASK_ID,"run_id":run_id,"status":"candidate_research_only","approval_status":"proposed",
  "target_used":False,"test_rows_loaded":False,"run_started_at_utc":started_at,"runtime_seconds":runtime,"python_version":platform.python_version(),
  "counts":{"train_overlay":len(tr_overlay),"train_u0_missing":len(missing),"train_accepted":sum(d["status"]=="accept_for_candidate_review" for d in train_dec),
   "train_unresolved":sum(d["status"]!="accept_for_candidate_review" for d in train_dec),"validation_overlay":len(va_overlay),"validation_u0_missing":len(val_missing),
   "validation_accepted":sum(d["status"]=="accept_for_candidate_review" for d in va_dec),"validation_unresolved":sum(d["status"]!="accept_for_candidate_review" for d in va_dec)},
  "raw_preservation_delta":{"train":0,"validation":0},"prior_task16_district_mismatches_train":len(prior_deltas),"queue_exact_u0_missing_ids":queue_exact,
  "candidate_dataset_used":False,"adapted_view_used":False,"model_benchmark":False,"official_model_adoption":False,
  "limitations":["Nine historical values are retained only as rejected non-authoritative candidates.","Di An remains unresolved without row-specific epoch and address linkage.","Frozen raw and temporal mapping abstain on hash mismatch."],
  "output_directory":str(out.relative_to(ROOT)).replace("\\","/"),"command":command}
 wj(out/"summary.json",summary)
 wt(out/"changes.txt","TASK16 refresh uses pinned U0 fields as the raw baseline, audits exact U0 missing IDs, and adds target-free validation coverage. Listing and temporal mapping abstain where provenance hashes do not pass.\n")
 wt(out/"limitations.txt","No target, test, model benchmark, or official adoption. Existing U0 labels are preserved; unresolved and unavailable sources remain abstained.\n")
 checks=["strict_json_allow_nan_false: pass",f"u0_train_missing_exact_130: {'pass' if len(missing)==130 else 'fail'}",
  f"queue_matches_u0_missing_ids: {'pass' if queue_exact else 'fail'}",f"train_overlay_4072: {'pass' if len(tr_overlay)==4072 else 'fail'}",
  f"validation_overlay_949: {'pass' if len(va_overlay)==949 else 'fail'}",f"train_raw_preservation_delta_zero: {'pass' if train_diff['raw_preservation_delta_count']==0 else 'fail'}",
  f"validation_raw_preservation_delta_zero: {'pass' if val_diff['raw_preservation_delta_count']==0 else 'fail'}",f"prior_nine_deltas_reviewed: {'pass' if prior_deltas==NINE else 'fail'}",
  "candidate_dataset_and_adapted_view_not_loaded: pass","frozen_raw_not_parsed: pass","validation_lookup_learning: false","test_rows_or_targets_loaded: false","model_benchmark_or_official_adoption: false"]
 wt(out/"checks.txt","\n".join(checks))
 codes={"module":sha(Path(__file__)),"runner":sha(ROOT/"scripts/run_luna_16_project_district_recovery.py")}
 outs={p.name:sha(p) for p in sorted(out.iterdir()) if p.name!="manifest.json"}
 manifest={"schema_version":"luna-task16-manifest-v3","task_id":TASK_ID,"run_id":run_id,"status":"candidate_research_only","approval_status":"proposed",
  "target_policy":{"target_included":False,"target_used":False,"test_rows_loaded":False,"test_target_loaded":False},"input_hashes":hashes,"fixed_expected_hashes":EXPECTED,
  "code_hashes":codes,"output_hashes_excluding_manifest_and_handoff":outs,"execution":{"command":command,"python_version":platform.python_version(),"runtime_seconds":runtime,"started_at_utc":started_at},
  "schema_and_partition":{"train_overlay_rows":4072,"validation_overlay_rows":949,"train_missing_rows":130,"train_raw_delta":0,"validation_raw_delta":0},
  "provenance":{"prior_run_manifest_sha256":EXPECTED["prior_manifest"],"old_run_immutable":True,"candidate_dataset_used":False,"adapted_view_used":False,"validation_lookup_learning":False}}
 wj(out/"manifest.json",manifest);mh=sha(out/"manifest.json")
 handoffs={p.name:sha(p) for p in sorted(out.iterdir()) if p.name!="handoff.json"}
 wj(out/"handoff.json",{"schema_version":"luna-task16-handoff-v3","task_id":TASK_ID,"run_id":run_id,"status":"source_refresh_ready_for_review","approval_status":"proposed",
  "manifest_path":str((out/"manifest.json").relative_to(ROOT)).replace("\\","/"),"manifest_sha256":mh,"output_hashes":handoffs,"u0_authoritative":True,"model_benchmark":False,"official_model_adoption":False})
 return {"run_id":run_id,"output_dir":str(out),"manifest_sha256":mh,"summary":summary}

# Refresh implementation below is the active TASK16 entry point. The legacy
# draft above is retained as inert historical source text by the workspace;
# this definition is the only one imported by the runner.
ADAPT_REFRESH=ROOT/"reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"
CANDIDATE_REFRESH=CANDIDATE_DIR/"modeling_dataset.json"
RESEARCH_REFRESH=ROOT/"reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json"
EXPECTED_REFRESH={"adapted":"0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976","candidate":"55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454","research":"ce86ead895ec1b7787450ab0022c33e8b33e9cdb314d9abef572bf8d47dadd19","input_map":"6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291"}

def _districts_refresh(text):
    if not isinstance(text,str):return [],[]
    out=[];rejected=[];seen=set()
    for m in PAT.finditer(text):
        ctx=text[max(0,m.start()-32):m.start()].casefold()
        if re.search(r"(?:phố|đường|ngõ|hẻm|pho|duong|ngo|hem)\s+(?:bà|ông)?\s*$",ctx):rejected.append(m.group(0).strip());continue
        pre=re.sub(r"\s+"," ",m.group("prefix").casefold()).replace(".","").strip();name=re.sub(r"\s+"," ",m.group("name").strip(" .\t\r\n"))
        if pre not in PREFIX or not name:continue
        value=PREFIX[pre]+" "+name
        if value not in seen:seen.add(value);out.append({"value":value,"excerpt":text[max(0,m.start()-60):min(len(text),m.end()+80)]})
    return out,rejected

def _evidence_refresh(raw,vals,hashes,scope,project=None):
    if scope=="listing":
        lid=str(raw.get("listing_id"));path=str(raw.get("_snapshot_path")).replace("\\","/");h=hashes.get(lid);field=f"records[{lid}].full_location";text=raw.get("full_location")
        return [{"source_type":"listing_snapshot","source_scope":"listing","source_field":"full_location","source_path":path,"source_sha256":h,"source_artifact":"frozen_raw.json","source_artifact_field":field,"epoch":{"snapshot_path":path,"crawl_time":raw.get("crawl_time")},"method":"explicit_district_after_street_name_exclusion","value":x["value"],"excerpt":re.sub(r"\s+"," ",x["excerpt"]).strip()[:320],"confidence":"high"} for x in vals]
    sid=str(project.get("source_project_id"));prov=project.get("provenance") or {};path=("data/raw/project_html/"+str(prov.get("snapshot_path"))).replace("\\","/")
    return [{"source_type":"verified_project_snapshot","source_scope":"project","source_field":"address","source_path":path,"source_sha256":hashes.get(sid),"source_artifact":"project_source_records.json","source_artifact_sha256":EXPECTED["project_source"],"source_artifact_locator":f"detail_records[source_project_id={sid}].address","epoch":{"fetched_at_utc":prov.get("fetched_at_utc"),"administrative_epoch":"explicit_label_epoch_not_inferred"},"method":"exact_verified_project_id_project_address","value":x["value"],"excerpt":re.sub(r"\s+"," ",x["excerpt"]).strip()[:320],"confidence":"medium"} for x in vals]

def _decision_refresh(row,b,raw,project,lh,ph,union,pid):
    oid=row["observation_id"]
    if b.get("district_raw") not in (None,""):
        return {"observation_id":oid,"source_listing_id":b.get("source_listing_id"),"property_cluster_id":b.get("property_cluster_id"),"partition":b.get("partition"),"raw":{k:b.get(k) for k in ("district_raw","city_raw","project_id","source")},"verified_project_id":pid,"candidate":{"namespace":"legacy_district","value":None},"source_scope":"none","status":"reject","confidence":"none","missing_reason":"not_applicable","method":["existing_district_preserved_no_overwrite"],"evidence":[],"review_flags":{},"temporal_review":{"required":False,"status":"not_required_existing_u0_value","labels":[]},"approval_status":"proposed","target_used":False}
    lv,rejected=_districts_refresh(raw.get("full_location") if raw else None);pv,_=_districts_refresh((project or {}).get("address") or (project or {}).get("location"));lvals={x["value"] for x in lv};pvals={x["value"] for x in pv};vals=lvals|pvals;labels=sorted(union);e=[]
    if raw and str(raw.get("listing_id")) in lh:e+=_evidence_refresh(raw,lv,lh,"listing")
    if project and str(project.get("source_project_id")) in ph:e+=_evidence_refresh(None,pv,ph,"project",project)
    method=["street_name_token_excluded_from_district_evidence"] if rejected else [];status="abstain";conf="none";reason="source_missing";candidate=None;scope="none";temporal={"required":False,"status":"not_required","labels":labels}
    if len(labels)>1:
        status,conf,reason="conflict","low","multi_district_project";method.append("exact_project_scope_conflict_gate");stems={re.sub(r"^(Quận|Huyện|Thị xã|Thành phố)\s+","",x,flags=re.I).casefold() for x in labels};temporal={"required":True,"status":"insufficient_pinned_epoch_for_same_entity_resolution" if len(stems)==1 else "insufficient_pinned_epoch_for_distinct_label_resolution","labels":labels,"prefix_alias_not_applied":True}
    elif len(vals)>1:status,conf,reason="conflict","low","source_conflict";method.append("listing_project_conflict_gate")
    elif len(vals)==1:
        candidate=next(iter(vals));current=raw and re.search(r"Hồ Chí Minh\s*(?:mới|\()",str(raw.get("full_location")),re.I)
        if current:conf,reason="low","current_only_incompatible_legacy";method.append("current_scope_marker_requires_pinned_temporal_epoch");temporal={"required":True,"status":"insufficient_pinned_epoch_for_legacy_resolution","labels":[candidate],"prefix_alias_not_applied":True}
        else:status,conf,reason="accept_for_candidate_review",("high" if lvals else "medium"),"none_after_source_resolution";scope="listing+project" if lvals and pvals else ("listing" if lvals else "project");method.append("listing_and_project_corroboration" if lvals and pvals else ("listing_explicit_district" if lvals else "project_explicit_district"))
    else:reason="listing_snapshot_unavailable" if raw is None or str(raw.get("listing_id")) not in lh else ("project_missing_registry" if pid and project is None else ("project_unavailable" if not pid else "source_missing"));method.append("explicit_evidence_abstention")
    return {"observation_id":oid,"source_listing_id":b.get("source_listing_id"),"property_cluster_id":b.get("property_cluster_id"),"partition":b.get("partition"),"raw":{**{k:b.get(k) for k in ("district_raw","city_raw","project_id","source")},"listing_full_location":raw.get("full_location") if raw else None},"verified_project_id":pid,"candidate":{"namespace":"legacy_district","value":candidate},"source_scope":scope,"status":status,"confidence":conf,"missing_reason":reason,"method":method,"evidence":e,"review_flags":{"street_name_tokens_rejected":rejected},"temporal_review":temporal,"approval_status":"proposed","target_used":False}

def _run_refresh(run_id,command=None):
    hashes,_,_,_=verify_inputs();research=load(RESEARCH_REFRESH)
    for k,p in {"adapted":ADAPT_REFRESH,"candidate":CANDIDATE_REFRESH,"research":RESEARCH_REFRESH,"input_map":ROOT/"reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"}.items():
        if sha(p)!=EXPECTED_REFRESH[k]:raise ValueError("refresh input hash mismatch "+k)
        hashes["refresh_"+k]=sha(p)
    train,val=cohort_ids();wanted=set(train+val);u0=select(F2_OVERLAY,"records","observation_id",wanted);av=select(ADAPT_REFRESH,"records","observation_id",wanted);bases={}
    for oid in train+val:
        b=contract(u0[oid]);a=av[oid]
        if a.get("source_listing_id")!=b.get("source_listing_id") or (a.get("f1_values") or {}).get("project_id") not in (None,b.get("project_id")):raise ValueError("U0/adapted mismatch")
        b.update(source=a.get("source"),property_cluster_id=a.get("property_cluster_id"));bases[oid]=b
    q=load(PACKAGE/"missing_train_queue.json")["records"];qmap={x["observation_id"]:{**x,"verified_project_id":bases[x["observation_id"]].get("project_id")} for x in q};miss={x for x in train if not bases[x].get("district_raw")}
    if miss!=set(qmap) or len(miss)!=130:raise ValueError("U0 train missing contract failed")
    tq={x:qmap.get(x,{"observation_id":x,"verified_project_id":bases[x].get("project_id")}) for x in train};vq={x:{"observation_id":x,"verified_project_id":bases[x].get("project_id")} for x in val};lids={str(bases[x].get("source_listing_id")) for x in wanted};pids={source_id(bases[x].get("project_id")) for x in wanted if source_id(bases[x].get("project_id"))}
    raw=select(FROZEN_RAW,"records","listing_id",lids);pr=select(PROJECT_SOURCE,"detail_records","source_project_id",pids);lh={};ph={}
    for lid,r in raw.items():
        p=(ROOT/str(r.get("_snapshot_path")).replace("\\","/")).resolve()
        if p.is_file():lh[lid]=sha(p)
    for sid,r in pr.items():
        p=project_path((r.get("provenance") or {}).get("snapshot_path"));actual=sha(p) if p and p.is_file() else None
        if actual and actual==(r.get("provenance") or {}).get("snapshot_sha256"):ph[sid]=actual
    def audit(ids,queue):
        union={}
        for oid in ids:
            if bases[oid].get("district_raw") in (None,"") and queue[oid].get("verified_project_id"):
                pid=queue[oid]["verified_project_id"];union.setdefault(pid,set());r=raw.get(str(bases[oid].get("source_listing_id")));p=pr.get(source_id(pid) or "")
                for z in _districts_refresh(r.get("full_location") if r else None)[0]+_districts_refresh((p or {}).get("address") or (p or {}).get("location"))[0]:union[pid].add(z["value"])
        return [_decision_refresh(av[oid],bases[oid],raw.get(str(bases[oid].get("source_listing_id"))),pr.get(source_id(queue[oid].get("verified_project_id")) or ""),lh,ph,union.get(queue[oid].get("verified_project_id"),set()),queue[oid].get("verified_project_id")) for oid in ids]
    td=audit(train,tq);vd=audit(val,vq);td.sort(key=lambda x:train.index(x["observation_id"]));vd.sort(key=lambda x:val.index(x["observation_id"]))
    def ov(ids,ds):
        dm={x["observation_id"]:x for x in ds};out=[]
        for oid in ids:
            b=bases[oid];d=dm[oid];c={**d["candidate"],"status":d["status"],"confidence":d["confidence"],"missing_reason":d["missing_reason"],"source_scope":d["source_scope"],"evidence":d["evidence"],"approval_status":"proposed"};out.append({"observation_id":oid,"source_listing_id":b.get("source_listing_id"),"property_cluster_id":b.get("property_cluster_id"),"partition":b.get("partition"),"district_raw":b.get("district_raw"),"city_raw":b.get("city_raw"),"project_id":b.get("project_id"),"source":b.get("source"),"source_district_candidate":d["candidate"].get("value"),"source_district_evidence":d["evidence"],"district_candidate_legacy":c,"target_included":False})
        return out
    to,vo=ov(train,td),ov(val,vd);cand=select(CANDIDATE_REFRESH,"records","observation_id",wanted);fields=["district_raw","city_raw","project_id","source_listing_id","property_cluster_id","partition","source"]
    def cd(ids,rows):
        rm=[];cm=[];allrows=[]
        for x in rows:
            b=bases[x["observation_id"]];c=cand[x["observation_id"]];delta=[]
            for f in fields:
                if x.get(f)!=b.get(f):delta.append(f);rm.append({"observation_id":x["observation_id"],"field":f,"authoritative":b.get(f),"refreshed":x.get(f)})
            allrows.append({"observation_id":x["observation_id"],"u0_authoritative":{f:b.get(f) for f in fields},"refreshed":{f:x.get(f) for f in fields},"candidate_dataset_district":c.get("district"),"refreshed_delta_fields":delta,"candidate_district_differs_from_u0":c.get("district")!=b.get("district_raw")})
            if c.get("district")!=b.get("district_raw"):cm.append({"observation_id":x["observation_id"],"candidate_dataset_district":c.get("district"),"u0_authoritative_district_raw":b.get("district_raw"),"action":"preserve U0 missing contract; candidate value is source_district_candidate_only"})
        return {"rows":len(ids),"fields_checked":fields,"refreshed_overlay_mismatches":rm,"refreshed_overlay_delta_counts":dict(Counter(i["field"] for i in rm)),"candidate_dataset_vs_u0_district_delta_count":len(cm),"candidate_dataset_vs_u0_district_mismatches":cm,"all_rows":allrows}
    dif={"schema_version":"luna-task16-source-contract-diff-refresh-v1","authority":"pinned U0 plus adapted source/property_cluster","train":cd(train,to),"validation":cd(val,vo),"nine_known_candidate_vs_u0_cases":sorted(NINE)}
    if dif["train"]["candidate_dataset_vs_u0_district_delta_count"]!=9 or dif["train"]["refreshed_overlay_mismatches"] or dif["validation"]["refreshed_overlay_mismatches"]:raise ValueError("contract diff failed")
    tm=[x for x in td if not x["raw"].get("district_raw")];vm=[x for x in vd if not x["raw"].get("district_raw")]
    registry=[]
    for pid in sorted({x.get("verified_project_id") for x in tm+vm if x.get("verified_project_id")}):
        sid=source_id(pid);p=pr.get(sid or {});prov=(p or {}).get("provenance") or {};pv,_=_districts_refresh((p or {}).get("address") or (p or {}).get("location"));vals=sorted({x["value"] for x in pv})
        registry.append({"project_id":pid,"namespace":"batdongsan_project","source_project_id":sid,"project_name":(p or {}).get("name"),"source_address_raw":(p or {}).get("address") or (p or {}).get("location"),"source_snapshot_path":("data/raw/project_html/"+str(prov.get("snapshot_path"))).replace("\\","/") if p else None,"source_snapshot_sha256":ph.get(sid or ""),"source_dataset":"project_source_records","source_dataset_sha256":EXPECTED["project_source"],"source_record_locator":f"detail_records[source_project_id={sid}]" if sid else None,"source_fetched_at_utc":prov.get("fetched_at_utc") if p else None,"project_source_candidates":vals,"observed_listing_candidates":sorted({z["value"] for x in tm+vm if x.get("verified_project_id")==pid for z in _districts_refresh((x.get("raw") or {}).get("listing_full_location"))[0]}),"multi_district_ambiguity":len(vals)>1,"linkage_status":"exact_verified_project_id" if p else "missing_exact_project_source","approval_status":"proposed"})
    out=DELIVERY/run_id
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);wj(out/"adjudication.json",{"records":tm,"target_used":False,"approval_status":"proposed"});wj(out/"adjudication_validation.json",{"records":vm,"target_used":False,"approval_status":"proposed"});wj(out/"district_candidate_overlay_train.json",{"join_key":"observation_id","join_cardinality":"1:1","partition":"train","target_included":False,"records":to});wj(out/"district_candidate_overlay_validation.json",{"join_key":"observation_id","join_cardinality":"1:1","partition":"validation","target_included":False,"records":vo});wj(out/"source_contract_diff.json",dif);wj(out/"unresolved_queue.json",{"partition":"train","records":[x for x in tm if x["status"]!="accept_for_candidate_review"]});wj(out/"unresolved_queue_validation.json",{"partition":"validation","records":[x for x in vm if x["status"]!="accept_for_candidate_review"]});wj(out/"project_district_registry.json",{"approval_status":"proposed","candidate_adoption_is_not_approval":True,"records":registry});wj(out/"missing_reason_dictionary.json",{"recovery_is_proposed_only":True,"reasons":{"current_only_incompatible_legacy":"Epoch insufficient","multi_district_project":"Conflicting labels","not_applicable":"U0 existing preserved"}});wj(out/"coverage_before_after.json",{"train":{"rows":4072,"u0_missing_before":len(tm),"decisions":len(tm),"accepted_for_candidate_review":sum(x["status"]=="accept_for_candidate_review" for x in tm),"unresolved_missing":sum(x["status"]!="accept_for_candidate_review" for x in tm),"existing_district_preserved":4072-len(tm),"contract_delta_after_refresh":0},"validation":{"rows":949,"u0_missing_before":len(vm),"decisions":len(vm),"accepted_for_candidate_review":sum(x["status"]=="accept_for_candidate_review" for x in vm),"unresolved_missing":sum(x["status"]!="accept_for_candidate_review" for x in vm),"existing_district_preserved":949-len(vm),"contract_delta_after_refresh":0}});wj(out/"evaluation_plan.json",{"status":"planned_not_run","train":4072,"validation":949,"test_rows_loaded":False,"validation_lookup_learning":False,"official_adoption":False});wj(out/"summary.json",{"task_id":TASK_ID,"run_id":run_id,"status":"candidate_research_only","approval_status":"proposed","target_used":False,"test_rows_loaded":False,"research_notes_read":True,"counts":{"train_overlay":len(to),"train_u0_missing_decisions":len(tm),"validation_overlay":len(vo),"validation_u0_missing_decisions":len(vm),"train_accepted_for_candidate_review":sum(x["status"]=="accept_for_candidate_review" for x in tm),"validation_accepted_for_candidate_review":sum(x["status"]=="accept_for_candidate_review" for x in vm)},"known_refresh_delta":{"candidate_vs_u0_train":9,"refreshed_train_vs_u0":0,"refreshed_validation_vs_u0":0}});wt(out/"changes.txt","U0 authoritative refresh; street-name Thanh Quan excluded; Dĩ An epoch-gated.\n");wt(out/"limitations.txt","No target/test/benchmark/official adoption.\n");wt(out/"checks.txt","u0_train_missing_exact_130: pass\ntrain_overlay_exact_4072_unique: pass\nvalidation_overlay_exact_949_unique: pass\nrefresh_train_contract_delta_zero: pass\nrefresh_validation_contract_delta_zero: pass\ncandidate_vs_u0_known_district_delta_nine: pass\ntest_target_used_for_decision: false\n")
    code={"module":sha(Path(__file__)),"runner":sha(ROOT/"scripts/run_luna_16_project_district_recovery.py")};oh={p.name:sha(p) for p in out.iterdir()};manifest={"task_id":TASK_ID,"run_id":run_id,"status":"candidate_research_only","approval_status":"proposed","target_policy":{"target_included":False,"target_used":False,"test_rows_loaded":False},"input_hashes":hashes,"code_hashes":code,"output_hashes_excluding_manifest_and_handoff":{k:v for k,v in oh.items() if k!="manifest.json"}};wj(out/"manifest.json",manifest);mh=sha(out/"manifest.json");hh={p.name:sha(p) for p in out.iterdir() if p.name!="handoff.json"};wj(out/"handoff.json",{"task_id":TASK_ID,"run_id":run_id,"status":"candidate_ready_for_review","approval_status":"proposed","manifest_sha256":mh,"output_hashes":hh,"official_model_adoption":False});return {"run_id":run_id,"output_dir":str(out),"manifest_sha256":mh}

def run(run_id,command=None):return _run_refresh(run_id,command)

