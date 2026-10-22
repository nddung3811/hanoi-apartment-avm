"""Read-only candidate cleaning policy assessment; no model/prediction input."""
from pathlib import Path
from collections import Counter
import argparse,csv,hashlib,importlib.util,json,math,re,unicodedata,shutil
from urllib.parse import urlsplit
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895'
RUN=ROOT/'reports/avm/data_v2/run_20261013/final_4model_round_attempt_001'
OUT=ROOT/'reports/avm/data_cleaning_v2_design_20261014/final_policy'
cli=argparse.ArgumentParser();cli.add_argument('--output',type=Path,default=OUT);args=cli.parse_args();OUT=args.output.resolve()
OUT.relative_to(ROOT)
if (OUT/'DATA_CLEANING_V2_FREEZE.md').exists():raise FileExistsError('Frozen policy output exists; use a new --output directory.')
PIN={}
def load(path):
    raw=path.read_bytes();PIN[path.relative_to(ROOT).as_posix()]=hashlib.sha256(raw).hexdigest()
    return json.loads(raw)
def jl(path):
    raw=path.read_bytes();PIN[path.relative_to(ROOT).as_posix()]=hashlib.sha256(raw).hexdigest()
    return [json.loads(s) for s in raw.decode('utf8').splitlines() if s.strip()]
def fold(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',str(s or '').lower()) if not unicodedata.combining(c)).replace('đ','d')
def compact(s):return ' '.join(str(s or '').split())
def positive(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>0
spec=importlib.util.spec_from_file_location('existing_unit_normalizer',ROOT/'experiments/scraping/normalize_batdongsan_units.py')
norm=importlib.util.module_from_spec(spec);spec.loader.exec_module(norm)
rawrows=load(BASE/'frozen_raw.json')['records'];rawby={str(r['listing_id']):r for r in rawrows};assert len(rawby)==11228
rows=[]
for group in ['clean','proxy','quarantine']:
    for r in load(BASE/f'{group}.json')['records']:
        rows.append(dict(r,source_group=group))
byid={r['observation_id']:r for r in rows};assert len(byid)==len(rows)==11495
dev_a=jl(RUN/'DEV_A/development_rows.jsonl');dev_b=jl(RUN/'DEV_B/development_rows.jsonl')
da={r['observation_id'] for r in dev_a};db={r['observation_id'] for r in dev_b};assert len(da)==7972 and len(db)==8974 and da<=db
for current in dev_b:
    r=byid[current['observation_id']]
    assert str(r['source_listing_id'])==str(current['source_listing_id']) and r['property_cluster_id']==current['property_cluster_id']
    for k in ['asking_price_vnd','area_m2','bedrooms','bathrooms','city','district','project_id']:r[k]=current.get(k)
    r['current_value_source']='frozen DEV_B current development rows'
test_rows=jl(RUN/'test_scored_predictions_once_v1.jsonl')
test={r['observation_id']:r['target_vnd'] for r in test_rows if r['model_family']=='ExtraTreesRegressor'}
assert len(test)==1242 and not db.intersection(test)
for oid,target in test.items():byid[oid]['asking_price_vnd']=target;byid[oid]['current_value_source']='frozen historical test label'
# Only ID is used from the earlier case inventory, never errors or predictions.
audit_path=ROOT/'report/postfreeze_outlier_analysis_v1/selected_cases_source_review.csv'
PIN[audit_path.relative_to(ROOT).as_posix()]=hashlib.sha256(audit_path.read_bytes()).hexdigest()
with audit_path.open(encoding='utf-8-sig') as f:audit_ids={r['observation_id'] for r in csv.DictReader(f)}
assert len(audit_ids)==30
prior_dir=ROOT/'reports/avm/round2_extension/run_20261012/new_clean_extracted_unit_complete_review_attempt_001'
prior={r['observation_id']:r for r in jl(prior_dir/'effective113_row_ledger_v4.jsonl') if r['verdict']=='SOURCE_SUPPORTED'}
for r in jl(prior_dir/'effective113_proposed_corrections_v4.jsonl'):
    prior[r['observation_id']]=dict(r,selected_pair=r['proposed_new_pair'])
# Reuse independent source-review records, not residuals or predictions.
with audit_path.open(encoding='utf-8-sig') as f: reviewed_pairs=[r for r in csv.DictReader(f) if r['source_review_status'] in ['BODY_PAIR_SUPPORTED','BODY_PAIR_SUPPORTED_AREA_BASIS']]
evpath=ROOT/'report/postfreeze_outlier_analysis_v1/exact_source_evidence.csv'
PIN[evpath.relative_to(ROOT).as_posix()]=hashlib.sha256(evpath.read_bytes()).hexdigest()
with evpath.open(encoding='utf-8-sig') as f:
    evrows=list(csv.DictReader(f))
for r in reviewed_pairs:
    ev=[e for e in evrows if e['observation_id']==r['observation_id'] and e.get('exact_raw_quote')]
    if ev:
        prior[r['observation_id']]={'observation_id':r['observation_id'],'source_listing_id':r['observation_id'].split(':')[0],'source_snapshot_sha256':ev[0]['snapshot_sha256'],
            'selected_pair':{'asking_price_vnd':float(r['actual_vnd']),'area_m2':float(r['area_m2'])},
            'source_evidence':[{'byte_offset_start':int(e['byte_offset_start']),'byte_offset_end_exclusive':int(e['byte_offset_end_exclusive']),'raw_quote':e['exact_raw_quote']} for e in ev]}

NON_APT=re.compile(r'^/(?:cho-thue(?:-|/)|ban-(?:dat(?:-|/)|nha-rieng(?:-|/)|nha-biet-thu(?:-|/)|nha-mat-pho(?:-|/)|trang-trai(?:-|/)|kho(?:-|/)|nha-xuong(?:-|/)|cua-hang(?:-|/)|shophouse(?:-|/)))')
APT=re.compile(r'^/ban-can-ho-chung-cu(?:-|/)')
PAY=re.compile(r'\b(?:chi\s+(?:thanh\s*toan|dong)|thanh\s*toan\s*truoc|tra\s*truoc|dong\s*truoc|ung\s*truoc|von\s*tu\s*co|von\s*ban\s*dau|(?:tien\s*)?(?:dat\s*)?coc|booking|khoan\s*vay|tien\s*dot|dong\s*dot|tra\s*gop)\b')
PAY_DIRECT=re.compile(PAY.pattern+r'\s*(?:(?:chi|can|la|toi da|khoang)\s*)?[:：-]?\s*$')
FINANCE=re.compile(r'\b(?:thanh toan|tra truoc|dong truoc|von tu co|vay|ngan hang|booking|tien coc|tra gop|installment|down payment)\b')
RENT=re.compile(r'\b(?:gia thue|cho thue|tien thue)\b')
RENT_DIRECT=re.compile(r'\b(?:gia thue|tien thue|cho thue(?: duoc)?)\s*[:：-]?\s*$')
PER_AREA=re.compile(r'^\s*/\s*m(?:2|²)')
FULL=re.compile(r'(?:thanh toan\s*100\s*%(?:\s*tong\s*gia)?|tong\s*gia(?:\s*ban)?|gia\s*ban(?:\s*full)?|gia\s*:?)\s*[:：-]?\s*$')
RANGE=re.compile(r'\b(?:gia\s*(?:chi\s*)?tu|chi tu|gia khoang|gia tham khao|gia rumor)\b|\d[\d,.]*\s*(?:ty|ti|trieu)?\s*[-–—]\s*\d[\d,.]*\s*(?:ty|ti|trieu)\b')
SCOPE_TEXT=re.compile(r'\b(?:ban (?:dat|nen|nha rieng|nha pho|nha xuong|shophouse|van phong|khach san)|chuyen nhuong (?:dat|nen)|(?:dien tich|phap ly)[^.;!?]{0,45}(?:lo dat|tho cu))\b')
MONEY_RE=re.compile(norm.PRICE_RE.pattern.replace(r'(?![\w.,])',r'(?!\w)(?![.,]\d)'),re.I)

def amounts(text):
    result=[]
    for m in MONEY_RE.finditer(text or ''):
        value=norm._price_vnd(m)
        if value is None:continue
        before=fold(text[max(0,m.start()-55):m.start()]);after=fold(text[m.end():m.end()+25])
        role='UNCLASSIFIED_MONEY';strong=False
        if PER_AREA.search(after):role='UNIT_PRICE'
        elif FULL.search(before):role='EXPLICIT_TOTAL'
        elif PAY.search(before):role='NON_TOTAL_PAYMENT'
        elif RENT.search(before) or re.search(r'^\s*/\s*(?:thang|nam|dem)|^\s*(?:moi\s*)?thang\b',after):role='RENT_OR_YIELD'
        elif re.search(r'\b(?:gia\s*)?(?:chi\s*)?tu\s*$',before):role='FROM_PRICE'
        elif re.search(r'\b(?:gia ban|tong gia|gia|gia chao)\b[^.;!?]{0,12}$',before):role='EXPLICIT_TOTAL'
        if role=='NON_TOTAL_PAYMENT':strong=bool(PAY_DIRECT.search(before))
        if role=='UNIT_PRICE':strong=True
        if role=='RENT_OR_YIELD':strong=bool(RENT_DIRECT.search(before) or re.search(r'^\s*/\s*(?:thang|nam|dem)|^\s*(?:moi\s*)?thang\b',after))
        result.append({'value':value,'role':role,'strong_direct_role':strong,'mention':m.group(0),'start':m.start(),'end':m.end()})
    return result

RULES=[
('H01','numeric_admission','missing_nonfinite_nonpositive_target_or_area','not finite positive price or area','HARD_EXCLUDE','typed current numeric values','APPROVE','Nhầm missing do upstream schema; kiểm tra tên trường, không điền giá.'),
('H02','source_scope','non_apartment_source_category','matched listing URL starts with explicit non-apartment sale category or any rental category; snapshot hash verified','HARD_EXCLUDE','source URL category + listing ID + raw snapshot hash','APPROVE','URL sai category; kiểm tra breadcrumb/body mẫu, conflict thì review.'),
('H03','selected_amount_role','selected_payment_not_total','pinned tuple or uniquely matched body amount with exactly one nearby matching area; selected amount has direct payment label, no matching total role; snapshot hash matches','HARD_EXCLUDE','bound source text + direct monetary role + current pair + snapshot hash','APPROVE','Only direct marker at token; incidental financing words do not prove non-total.'),
('H04','selected_amount_role','selected_rental_or_unit_amount','same bound extracted evidence as H03, selected amount has rent or per-m2 role but no total role','HARD_EXCLUDE','same-unit evidence and amount units','APPROVE','A sale offer may mention rental income; only selected amount is tested.'),
('R01','money_semantics','payment_finance_context','financial terms in source or typed evidence, regardless of selected amount role','REVIEW_SIGNAL','source financial context; not invalidity evidence','REVIEW_CONTEXT_ONLY','Căn bán hợp lệ có ngân hàng hỗ trợ; không hard exclude cả tin.'),
('R02','money_semantics','from_range_approximate_or_rumor_price','price text/title/typed evidence has amount-related from/range/approximation or rumor','QUARANTINE_REVIEW','source range/state','REVIEW_ONLY','Inventory chứa range của căn khác; ghim từng offer trước khi action.'),
('R03','numeric_parse','decimal_fractional_tail_value_mismatch','decimal/fractional notation AND expected value from same selected tuple or primary summary differs from current >1VND','QUARANTINE_REVIEW','source representation plus existing Decimal money conversion','REVIEW_ONLY','Dấu phẩy đúng không tạo warning; inventory summary không dùng cho child unit.'),
('R04','pair_binding','extracted_unit_binding_unverified','extracted tuple missing or current pair differs or tuple evidence not found in pinned source description','QUARANTINE_REVIEW','current pair / tuple / materialized description','REVIEW_ONLY','Correction overlay có thể làm tuple cũ khác current pair; reuse exact prior evidence if all bindings match.'),
('R05','source_conflict','summary_selected_target_disagreement','non-extracted current total differs from first supported displayed summary total >max(1 VND,1%)','QUARANTINE_REVIEW','summary price vs current asking price','REVIEW_ONLY','Summary/body có thể khác phiên bản hoặc phần trăm làm tròn; không tự chọn nguồn.'),
('R06','source_scope','text_scope_or_unknown_category','scope keywords in title/body, or URL does not affirm sale apartment','QUARANTINE_REVIEW','source prose and category availability','REVIEW_ONLY','Bán căn hộ gần đất/TTTM không phải bán đất; keywords chỉ kích hoạt review.'),
('R07','distribution_QC','city_relative_ppsqm','abs(0.6745*(log10(ppsqm)-median)/MAD)>=5; development city N>=30 unique clusters; MAD>0','QUARANTINE_REVIEW','frozen development-only city robust statistics','REVIEW_ONLY','Căn xã hội/penthouse hợp lệ; không tự loại giá extreme.'),
('R08','distribution_QC','project_relative_ppsqm','same robust z threshold 5; project N>=10 unique clusters; MAD>0','QUARANTINE_REVIEW','frozen development-only project robust statistics','REVIEW_ONLY','Project mixed segment or low MAD; nguồn hỗ trợ có thể giữ.'),
('R09','distribution_QC','price_or_area_extreme','development-only global log10 price or log10 area robust abs(z)>=5; N>=30; MAD>0','QUARANTINE_REVIEW','robust descriptive signal, independent of model','REVIEW_ONLY','Giá trị hiếm không đồng nghĩa sai; không dùng boxplot whisker để xóa.'),
('R10','structural_QC','bed_bath_area_implausibility','observed count negative/noninteger/>10; bedroom>0 and area/bed<8m2; bath>0 and area/bath<6m2; area<15 or >500m2','QUARANTINE_REVIEW','fixed broad engineering review envelope; not legal limits','REVIEW_ONLY','Studio, duplex, large penthouse, ancillary bathrooms; only review.'),
('R11','numeric_units','summary_ppsqm_consistency_or_scaling','displayed summary unit price differs from derived price/area >5%; when ratio near1000 mark scaling hypothesis','QUARANTINE_REVIEW','two independently read structured numbers','REVIEW_ONLY','Summary dùng diện tích net/gross khác nhau hoặc làm tròn; không tự nhân/chia1000.'),
('R12','source_provenance','missing_or_mismatched_snapshot','no frozen raw listing, ID/URL mismatch, missing snapshot or pinned snapshot hash mismatch','QUARANTINE_REVIEW','identity and content hash','REVIEW_ONLY','Không đủ provenance không tự là nhãn sai; cần bằng chứng khác.'),
('R13','selected_amount_role','selected_non_total_without_unique_pair_binding','selected current amount matches a direct non-total body label but does not satisfy hard same-unit binding, and no same-value explicit total exists','QUARANTINE_REVIEW','source money role independently matched to current value','REVIEW_ONLY','Same amount may recur in an inventory; review rather than invent a pair or call it a confirmed error.'),
]

snapshots={}
for lid,raw in rawby.items():
    path=ROOT/str(raw.get('_snapshot_path') or '').replace('\\','/')
    provenance=raw.get('_listing_revision_provenance') or {}
    expected=provenance.get('snapshot_sha256');url=str(raw.get('url') or '')
    ok=bool(expected) and bool(raw.get('_snapshot_path')) and re.search(r'-pr'+re.escape(lid)+r'(?:\.html)?(?:[/?#]|$)',url) is not None
    snapshots[lid]={'ok':bool(ok),'path':path,'sha256':expected,'rehash_status':'NOT_REOPENED_PINNED_MATERIALIZED_EVIDENCE'}

def verify_snapshot(lid):
    item=snapshots[lid]
    if item['rehash_status']=='NOT_REOPENED_PINNED_MATERIALIZED_EVIDENCE':
        item['ok']=item['ok'] and item['path'].is_file() and hashlib.sha256(item['path'].read_bytes()).hexdigest()==item['sha256']
        item['rehash_status']='PASS' if item['ok'] else 'FAIL'
    return item['ok']

for row in rows:
    oid=row['observation_id'];lid=str(row['source_listing_id']);raw=rawby.get(lid,{})
    row['_raw']=raw;row['_flags']=[];row['_evidence']={};row['_role']=[]
    row['scope']='DEV_A' if oid in da else 'NEW_CLEAN_DEV_B_ONLY' if oid in db else 'HISTORICAL_TEST' if oid in test else 'SOURCE_OUTSIDE_FINAL_SCOPES'
    row['from_error_audit']=oid in audit_ids
    def flag(rule,reason):row['_flags'].append(rule);row['_evidence'][rule]=reason
    price=row.get('asking_price_vnd');area=row.get('area_m2');unit=row.get('unit_tuple') or {}
    evidence=compact(unit.get('evidence'));description=compact(raw.get('description'));title=str(raw.get('title') or '')
    urlpath=urlsplit(str(raw.get('url') or '')).path;valid=snapshots.get(lid,{}).get('ok',False)
    if not positive(price) or not positive(area):flag('H01','Current selected price/area is missing, nonfinite or nonpositive.')
    if not valid:flag('R12','Missing or mismatched source identity/snapshot pin.')
    if valid and NON_APT.search(urlpath):
        if verify_snapshot(lid):flag('H02',str(raw.get('url')))
        else:flag('R12','Snapshot hash mismatch or absent on hard-scope candidate.')
    matches=amounts(evidence);row['_role']=matches
    areas=[float(m.group('value').replace(',','.')) for m in norm.AREA_RE.finditer(evidence)]
    bound=valid and bool(evidence) and evidence in description and positive(price) and positive(area) and len(set(areas))==1 and abs(areas[0]-area)<=.01
    if bound:
        chosen=[m for m in matches if abs(m['value']-price)<=1]
        roles={m['role'] for m in chosen}
        if 'EXPLICIT_TOTAL' not in roles:
            if roles=={'NON_TOTAL_PAYMENT'} and all(m['strong_direct_role'] for m in chosen):
                if verify_snapshot(lid):flag('H03',evidence)
                else:flag('R12','Snapshot hash mismatch or absent on payment candidate.')
            if roles and roles<= {'RENT_OR_YIELD','UNIT_PRICE'} and all(m['strong_direct_role'] for m in chosen):
                if verify_snapshot(lid):flag('H04',evidence)
                else:flag('R12','Snapshot hash mismatch or absent on selected-unit amount candidate.')
    if row.get('observation_type')!='extracted_unit' and valid and positive(price) and positive(area):
        body_money=amounts(description)
        chosen=[m for m in body_money if abs(m['value']-price)<=1]
        if len(chosen)==1 and chosen[0]['strong_direct_role']:
            m=chosen[0];prefix=description[max(0,m['start']-180):m['start']]
            near_areas=[float(a.group('value').replace(',','.')) for a in norm.AREA_RE.finditer(prefix)]
            if len(set(near_areas))==1 and abs(near_areas[0]-area)<=.01:
                rule='H03' if m['role']=='NON_TOTAL_PAYMENT' else 'H04' if m['role'] in ['RENT_OR_YIELD','UNIT_PRICE'] else None
                if rule and verify_snapshot(lid):flag(rule,prefix+m['mention'])
        if any(m['strong_direct_role'] and m['role'] in ['NON_TOTAL_PAYMENT','RENT_OR_YIELD','UNIT_PRICE'] for m in chosen) and not any(m['role']=='EXPLICIT_TOTAL' for m in chosen) and not any(f in row['_flags'] for f in ['H03','H04']):
            flag('R13','Current selected value has a direct non-total body mention but same-unit binding is not uniquely verified.')
    source_text=fold(title+' '+description+' '+evidence)
    if FINANCE.search(source_text):flag('R01','Financial context; no automatic invalidity.')
    price_text=str(raw.get('price_text') or '');display=amounts(price_text.split('~')[0])
    selected_text=evidence if row.get('observation_type')=='extracted_unit' else price_text.split('~')[0]
    if RANGE.search(fold(selected_text)):flag('R02',selected_text)
    selected_money=amounts(selected_text)
    if re.search(r'\d+,\d+\s*(?:tỷ|tỉ|triệu|tr)\b|\d+\s*(?:tỷ|tỉ)\s*\d{1,3}\b',selected_text,re.I) and positive(price):
        vals={m['value'] for m in selected_money if m['role'] not in ['UNIT_PRICE','RENT_OR_YIELD','NON_TOTAL_PAYMENT']}
        if len(vals)==1 and abs(next(iter(vals))-price)>1:flag('R03',selected_text)
    proof=prior.get(oid);reused=False
    if proof:
        pair=proof.get('selected_pair') or {};snap=snapshots.get(lid,{})
        if str(proof.get('source_listing_id'))==lid and proof.get('source_snapshot_sha256')==snap.get('sha256') and pair.get('asking_price_vnd')==price and pair.get('area_m2')==area and verify_snapshot(lid):
            raw_bytes=snap['path'].read_bytes()
            reused=bool(proof.get('source_evidence')) and all(raw_bytes[e['byte_offset_start']:e['byte_offset_end_exclusive']].decode('utf8')==e['raw_quote'] for e in proof['source_evidence'])
    row['prior_proof_reused']=reused
    if reused:
        # Old tuple bookkeeping/range for another offer cannot override pinned current pair proof.
        for resolved in ['R02','R03']:
            if resolved in row['_flags']:row['_flags'].remove(resolved);row['_evidence'].pop(resolved)
    if row.get('observation_type')=='extracted_unit' and not reused and (not unit or not bound or unit.get('price_vnd')!=price or unit.get('area_m2')!=area):flag('R04',evidence or 'No current tuple evidence.')
    if row.get('observation_type')!='extracted_unit' and positive(price) and display and abs(display[0]['value']-price)>max(1,.01*price):flag('R05',price_text)
    if SCOPE_TEXT.search(fold(title+' '+description[:260])) or not APT.search(urlpath):flag('R06','Focal source scope text or category needs review.')
    structure=[]
    for k,lower in [('bedrooms',8),('bathrooms',6)]:
        count=row.get(k)
        if count is not None and isinstance(count,(int,float)) and math.isfinite(count):
            if count<0 or count!=int(count) or count>10:structure.append(k+' unusual count')
            if count>0 and positive(area) and area/count<lower:structure.append(k+' area/count below review envelope')
    if positive(area) and (area<15 or area>500):structure.append('area outside15–500m2 review envelope')
    if structure:flag('R10','; '.join(structure))
    if positive(price) and positive(area):
        row['_ppsqm']=price/area
        match=re.search(r'~\s*([\d.,]+)\s*triệu\s*/\s*m',price_text,re.I)
        # The parent inventory summary never validates a child unit's ppsqm.
        same_summary_unit=row.get('observation_type')!='extracted_unit' and positive(raw.get('area_m2')) and abs(raw['area_m2']-area)<=.01 and display and abs(display[0]['value']-price)<=1
        if match and same_summary_unit:
            unitprice=float(match.group(1).replace(',','.'))*1e6
            if unitprice>0 and abs(price/area/unitprice-1)>.05:flag('R11',f'current-derived/displayed ppsqm ratio={price/area/unitprice:.9g}')
    else:row['_ppsqm']=None

# Fit distribution signals using development only, after semantic/numeric hard failures.
fit=[r for r in rows if r['observation_id'] in db and not any(x.startswith('H') for x in r['_flags']) and r['_ppsqm']]
seen=set();unique=[]
for r in sorted(fit,key=lambda r:r['observation_id']):
    key=r.get('property_cluster_id') or r['observation_id']
    if key not in seen:unique.append(r);seen.add(key)
stats={}
def statistics(values,minimum):
    if len(values)<minimum:return None
    x=np.log10(values);m=float(np.median(x));mad=float(np.median(abs(x-m)))
    return {'n':len(x),'median_log10':m,'mad_log10':mad} if mad>0 else None
for field,minn in [('city',30),('project_id',10)]:
    bins={}
    for r in unique:
        if r.get(field):bins.setdefault(str(r[field]),[]).append(r['_ppsqm'])
    stats[field]={k:s for k,v in bins.items() if (s:=statistics(v,minn)) is not None}
for field in ['asking_price_vnd','area_m2']:stats[field]=statistics([r[field] for r in unique],30)
for r in rows:
    if not r['_ppsqm']:continue
    for field,rule in [('city','R07'),('project_id','R08')]:
        s=stats[field].get(str(r.get(field)))
        if s:
            z=.6745*(math.log10(r['_ppsqm'])-s['median_log10'])/s['mad_log10'];r[field+'_ppsqm_robust_z']=z
            if abs(z)>=5:r['_flags'].append(rule);r['_evidence'][rule]=f'abs(z)={abs(z):.9g}; n={s["n"]}'
    for field in ['asking_price_vnd','area_m2']:
        s=stats[field];z=.6745*(math.log10(r[field])-s['median_log10'])/s['mad_log10']
        if abs(z)>=5:
            if 'R09' not in r['_flags']:r['_flags'].append('R09');r['_evidence']['R09']=[]
            r['_evidence']['R09'].append(f'{field}: abs(z)={abs(z):.9g}')

OUT.mkdir(exist_ok=True)
existing=[p for p in OUT.iterdir() if p.is_file()]
if existing:
    archive=OUT/('candidate_code_'+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]);archive.mkdir(exist_ok=False)
    for p in existing:shutil.copy2(p,archive/p.name)
def save(name,records):
    pd.DataFrame(records).to_csv(OUT/name,index=False,encoding='utf-8-sig')
ledger=[]
for r in rows:
    flags=r['_flags']
    blocking=[f for f in flags if f!='R01' and not (r['prior_proof_reused'] and f in ['R07','R08','R09'])]
    action='HARD_EXCLUDE' if any(f.startswith('H') for f in flags) else 'QUARANTINE_REVIEW' if blocking else 'KEEP_SOURCE_SUPPORTED' if r['prior_proof_reused'] else 'KEEP_WITH_CONTEXT_WARNING' if flags else 'KEEP_QA_PASS'
    ledger.append({k:r.get(k) for k in ['observation_id','source_listing_id','property_cluster_id','source_group','scope','observation_type','city','district','project_id','asking_price_vnd','area_m2','bedrooms','bathrooms','from_error_audit','current_value_source','prior_proof_reused']}|{
        'proposed_action':action,'blocking_review_rules':'|'.join(blocking),'rule_ids':'|'.join(flags),'evidence_json':json.dumps(r['_evidence'],ensure_ascii=False),'snapshot_sha256':snapshots.get(str(r['source_listing_id']),{}).get('sha256'),
        'parser_version':r['_raw'].get('parser_version'),'selected_amount_roles': '|'.join(sorted({m['role'] for m in r['_role']})),'source_url':r['_raw'].get('url'),
        'price_per_sqm_vnd':r['_ppsqm'],'city_robust_z':r.get('city_ppsqm_robust_z'),'project_robust_z':r.get('project_id_ppsqm_robust_z')})
save('data_cleaning_v2_all_rows.csv',ledger)
candidate=[r for r in ledger if r['rule_ids']];save('data_cleaning_v2_candidate_rows.csv',candidate)
rule_rows=[];distributions=[];overlap=[]
for rid,stage,failure,logic,action,evidence,status,risk in RULES:
    hit=[r for r in ledger if rid in r['rule_ids'].split('|')]
    rule_rows.append({'rule_id':rid,'stage':stage,'failure_mode':failure,'detection_logic':logic,'action':action,'evidence_basis':evidence,'model_independent':True,'rows_flagged':len(hit),'listings_flagged':len({r['source_listing_id'] for r in hit}),'DEV_A_rows':sum(r['scope']=='DEV_A' for r in hit),'NEW_CLEAN_rows':sum(r['scope']=='NEW_CLEAN_DEV_B_ONLY' for r in hit),'HISTORICAL_TEST_rows':sum(r['scope']=='HISTORICAL_TEST' for r in hit),'outside_final_scopes_rows':sum(r['scope']=='SOURCE_OUTSIDE_FINAL_SCOPES' for r in hit),'new_rows_outside_error_audit':sum(not r['from_error_audit'] for r in hit),'false_positive_risk':risk,'status':status})
    for field in ['scope','source_group','observation_type','city','parser_version']:
        for label,n in Counter(str(r.get(field)) for r in hit).items():distributions.append({'rule_id':rid,'dimension':field,'group':label,'rows':n})
for i,(a,*_) in enumerate(RULES):
    for b,*_ in RULES[i:]:
        h=[r for r in ledger if a in r['rule_ids'].split('|') and b in r['rule_ids'].split('|')]
        overlap.append({'rule_a':a,'rule_b':b,'rows':len(h),'listings':len({r['source_listing_id'] for r in h})})
save('data_cleaning_v2_rules.csv',rule_rows);save('data_cleaning_v2_rule_distributions.csv',distributions);save('data_cleaning_v2_rule_overlap.csv',overlap)
(OUT/'distribution_qc_parameters.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
(OUT/'input_manifest.json').write_text(json.dumps(PIN,indent=2),encoding='utf8')
# Deterministic sample allocation, before any source inspection.
sampling=[];sampled=set()
for rid,*_ in RULES:
    hit=[r for r in ledger if rid in r['rule_ids'].split('|')]
    hit=sorted(hit,key=lambda r:hashlib.sha256(('cleaning-v2-sample20261014|'+rid+'|'+r['observation_id']).encode()).hexdigest())
    n=20 if rid.startswith('H') else 8
    for r in hit[:n]:sampling.append({'rule_id':rid,'sample_type':'HASH_RANDOM_POSITIVE','observation_id':r['observation_id']});sampled.add(r['observation_id'])
    if rid in ['R07','R08']:
        key='city_robust_z' if rid=='R07' else 'project_robust_z'
        near=sorted([r for r in ledger if r.get(key) is not None],key=lambda r:abs(abs(r[key])-5))[:8]
        for r in near:sampling.append({'rule_id':rid,'sample_type':'BOUNDARY_ABOVE_AND_BELOW','observation_id':r['observation_id']});sampled.add(r['observation_id'])
    if rid in ['H02','H03','H04']:
        near=[r for r in ledger if rid not in r['rule_ids'].split('|') and ('R01' if rid!='H02' else 'R06') in r['rule_ids'].split('|')]
        near=sorted(near,key=lambda r:hashlib.sha256(('negative|'+rid+'|'+r['observation_id']).encode()).hexdigest())[:12]
        for r in near:sampling.append({'rule_id':rid,'sample_type':'HASH_RANDOM_NEAR_NEGATIVE','observation_id':r['observation_id']});sampled.add(r['observation_id'])
save('source_review_sample_plan.csv',sampling)
summary=pd.DataFrame(ledger).groupby(['scope','proposed_action']).size().unstack(fill_value=0)
save('before_after_partition_counts.csv',summary.reset_index().to_dict('records'))
print(summary.to_string());print('SAMPLED_UNIQUE',len(sampled));print('HARD_COUNTS',[(r['rule_id'],r['rows_flagged']) for r in rule_rows if r['rule_id'].startswith('H')]);print('CANDIDATE_ROWS',len(candidate))
