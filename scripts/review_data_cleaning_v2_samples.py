"""Bounded source evidence checks for policy samples, not a model-error audit."""
from pathlib import Path
import csv,hashlib,json,re,unicodedata
import pandas as pd
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'reports/avm/data_cleaning_v2_design_20261014/final_policy'
BASE=ROOT/'data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895'
raw={r['listing_id']:r for r in json.loads((BASE/'frozen_raw.json').read_text(encoding='utf8'))['records']}
d=pd.read_csv(P/'data_cleaning_v2_all_rows.csv',dtype={'source_listing_id':str}).set_index('observation_id')
samples=pd.read_csv(P/'source_review_sample_plan.csv')
ids=set(samples.observation_id)|set(d[d.proposed_action.eq('HARD_EXCLUDE') & d.scope.ne('SOURCE_OUTSIDE_FINAL_SCOPES')].index)
output=[]
def clean(text):
    text=re.sub(r'(?<!\d)(?:\+?84|0)(?:[ .-]?\d|\*){8,12}(?!\d)','[CONTACT REDACTED]',str(text or ''))
    return re.sub(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}','[EMAIL REDACTED]',text)
for i,oid in enumerate(sorted(ids),1):
    row=d.loc[oid];lid=row.source_listing_id;r=raw[lid]
    path=ROOT/str(r['_snapshot_path']).replace('\\','/');payload=path.read_bytes();h=hashlib.sha256(payload).hexdigest()
    expected=r['_listing_revision_provenance']['snapshot_sha256'];assert h==expected
    soup=BeautifulSoup(payload,'html.parser')
    body=soup.select_one('.re__detail-content');title=soup.select_one('h1.re__pr-title, h1')
    bodytext=body.get_text(' ',strip=True) if body else ''
    breadcrumbs=[a.get_text(' ',strip=True) for a in soup.select('.re__breadcrumb a, .re__breadcrumbs a, [class*=breadcrumb] a')]
    flags=str(row.rule_ids).split('|');status='REVIEW_TRIGGER_ONLY_NOT_INVALIDITY_EVIDENCE'
    evidence=json.loads(row.evidence_json)
    if 'H02' in flags:status='SOURCE_URL_CATEGORY_OUTSIDE_APARTMENT_SALE_SCOPE'
    elif 'H03' in flags:
        ev=evidence['H03'];assert ' '.join(ev.split()) in ' '.join(bodytext.split())
        status='SOURCE_BOUND_SELECTED_PAYMENT_CONFIRMED'
    elif 'H01' in flags:status='CURRENT_TYPED_PAIR_NOT_ADMISSIBLE_NO_RECOVERY_ATTEMPTED'
    if 'R01' in flags and not any(x in flags for x in ['H02','H03','H04']):
        status='FINANCE_CONTEXT_ALONE_DOES_NOT_EXCLUDE'
    spans=[]
    # Record compact exact evidence; never invent a raw byte offset for normalized text.
    for rid in ['H03','H04']:
        if rid not in evidence:continue
        q=evidence[rid];b=q.encode('utf8');start=payload.find(b)
        if start>=0:spans.append({'rule_id':rid,'quote':q,'byte_start':start,'byte_end_exclusive':start+len(b)})
    # Category evidence is the pinned raw URL; DOM body sample is cross-check context.
    kinds=samples[samples.observation_id.eq(oid)]
    output.append({'observation_id':oid,'source_listing_id':lid,'scope':row.scope,'rules_triggered':row.rule_ids,
        'sampling_rules':'|'.join(sorted(set(kinds.rule_id))),'sampling_types':'|'.join(sorted(set(kinds.sample_type))),
        'current_price_vnd':row.asking_price_vnd,'current_area_m2':row.area_m2,
        'source_url':r['url'],'source_price_text':r.get('price_text'),'source_title':clean(title.get_text(' ',strip=True) if title else r.get('title')),
        'source_body_excerpt':clean(bodytext[:650]),'breadcrumb_labels':json.dumps(breadcrumbs,ensure_ascii=False),
        'source_snapshot_path':path.relative_to(ROOT).as_posix(),'snapshot_sha256':h,'snapshot_hash_match':True,
        'exact_spans_json':json.dumps(spans,ensure_ascii=False),'review_result':status,
        'review_method':'Pinned snapshot/hash + DOM scope + current numeric/selected tuple facts; review-only rules do not prove invalidity',
        'manual_full_row_semantics_verified':False})
    if i%25==0:print('SOURCE_CHECKED',i,flush=True)
pd.DataFrame(output).to_csv(P/'data_cleaning_v2_source_review.csv',index=False,encoding='utf-8-sig')
print('SOURCE_SAMPLE_ROWS',len(output),'HARD_IN_SCOPE_CHECKED',int((d.proposed_action.eq('HARD_EXCLUDE') & d.scope.ne('SOURCE_OUTSIDE_FINAL_SCOPES')).sum()))
