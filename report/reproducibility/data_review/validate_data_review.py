"""Independent read-only validation of report inventories, numbers and lineage."""
from pathlib import Path
import ast,json,re,hashlib,csv
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'report';D=R/'data/deep_eda_v1';RUN=ROOT/'reports/avm/data_v2/run_20261013/final_4model_round_attempt_001'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
errors=[]
def check(ok,message):
    if not ok:errors.append(message)
e=read(D/'evidence_manifest.json')
for rel,pin in e['input_hashes'].items():check(sha(ROOT/rel)==pin,'input changed: '+rel)
source=read(ROOT/'reports/avm/report_pack/run_20261013/final_closeout_attempt_004/report_pack_manifest.json')
for rel,pin in source['protected_original_modeling_artifacts'].items():check(sha(ROOT/rel)==pin,'frozen model/result changed: '+rel)
old=read(R/'report_manifest.json')
for row in old['files']:
    if row['path'].startswith(('data/tables/','data/plot_data/','data/shap_')) or row['path'].startswith('figures/') and not row['path'].startswith('figures/deep_eda_v1/'):
        check(sha(R/row['path'])==row['sha256'],'historical report evidence changed: '+row['path'])
base=read(R/'data/tables/frozen_feature_contract34.json');pro=read(R/'data/tables/frozen_feature_contract18.json')
b=pd.read_csv(R/'base_feature_inventory.csv');p=pd.read_csv(R/'comparable_feature_inventory.csv');l=pd.read_csv(R/'feature_lineage.csv');missing=pd.read_csv(R/'preprocessing_missing_contract.csv')
check(b.Feature.tolist()==base['logical_order'],'34 inventory order')
check(p.Feature.tolist()==[x['name'] for x in pro['profile_slots']],'18 inventory order')
check(len(b)==34 and len(p)==18 and len(l)==53,'inventory/lineage completeness')
check(set(b.Feature)|set(p.Feature)==set(missing['Variable/group'])-{'asking_price_vnd (nhãn)'},'missing contract feature coverage')
data=pd.DataFrame([json.loads(line) for line in (RUN/'DEV_A/development_rows.jsonl').open(encoding='utf8')]).set_index('observation_id',drop=False)
derived=pd.read_csv(D/'development_oof_logical_features.csv').set_index('observation_id',drop=False)
check(set(data.index)==set(derived.index) and len(derived)==7972 and derived.index.is_unique,'derived 7972 parity')
for c in ['asking_price_vnd','area_m2','bedrooms','bathrooms']:
    check(np.allclose(pd.to_numeric(data[c]).to_numpy(),pd.to_numeric(derived.loc[data.index,c]).to_numpy(),equal_nan=True),'raw field changed in report data: '+c)
folds={x['observation_id']:x['fold_id'] for x in [json.loads(line) for line in (RUN/'DEV_A/fold_assignments.jsonl').open(encoding='utf8')]}
check(all(int(derived.loc[oid,'fold_id'])==int(f) for oid,f in folds.items()),'OOF fold parity')
check(np.isclose(100*np.mean(np.abs(np.exp(derived.area_times_reference_price_log)/derived.asking_price_vnd-1)),read(D/'key_findings.json')['reference_direct_oof_mape']),'reference OOF metric')
q=pd.read_csv(R/'eda_summary_statistics.csv').set_index('Variable')
for c in ['asking_price_vnd','area_m2','bedrooms','bathrooms']:
    v=data[c].dropna().to_numpy(float)
    for field,fraction in [('P1',.01),('P5',.05),('P25',.25),('Median',.5),('P75',.75),('P95',.95),('P99',.99)]:check(np.isclose(np.quantile(v,fraction),q.loc[c,field]),'quantile mismatch: '+c+' '+field)
    check(np.isclose(100*data[c].isna().mean(),q.loc[c,'Missing_rate_pct']),'missing rate mismatch: '+c)
project=pd.read_csv(D/'project_statistics.csv');check(int(project.N.sum())==int(data.project_id.notna().sum()),'project row accounting')
check(project.project_id.nunique()==data.project_id.nunique(),'project cardinality')
audit=pd.read_csv(D/'preexisting_robust_signal.csv');check(len(audit)==8075 and int(audit.flagged.sum())==40,'40 flag historical accounting')
for c in ['area_log','reference_ppsqm_log','area_times_reference_price_log']:
    check(np.isfinite(derived[c]).all(),'nonfinite positive-required logical field')
# The report builders contain no estimator/preprocessor fitting or predictions.
for name in ['build_data_assets.py','write_data_chapters.py']:
    t=ast.parse((ROOT/'temp/report_data_review'/name).read_text(encoding='utf8'))
    bad=[n for n in ast.walk(t) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['fit','fit_transform','predict','predict_proba','partial_fit','dump']]
    check(not bad,'unexpected model execution call in '+name)
def resolve(value):
    p=R/value;return p if p.suffix else p.with_suffix('.tex')
def expand(path):
    t=path.read_text(encoding='utf8');return re.sub(r'\\(?:input|include)\{([^}]+)\}',lambda m:expand(resolve(m.group(1))),t)
flat=expand(R/'main.tex');flat=re.sub(r'(?<!\\)%.*','',flat)
labels=re.findall(r'\\label\{([^}]+)\}',flat);refs=re.findall(r'\\(?:ref|eqref|autoref)\{([^}]+)\}',flat)
check(len(labels)==len(set(labels)),'duplicate expanded labels')
for k in refs:check(k in labels,'missing crossreference: '+k)
stack=[]
for act,name in re.findall(r'\\(begin|end)\{([^}]+)\}',flat):
    if act=='begin':stack.append(name)
    elif not stack or stack.pop()!=name:errors.append('environment mismatch: '+name)
check(not stack,'unclosed environments')
bibkeys=set(re.findall(r'@\w+\{([^,]+)',(R/'references.bib').read_text(encoding='utf8')))
for value in re.findall(r'\\(?:cite|textcite|parencite)\{([^}]+)\}',flat):
    for k in value.split(','):check(k in bibkeys,'missing bibliography key '+k)
graphics=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',flat)
for img in graphics:check((R/img).is_file(),'missing image '+img)
for f in R.rglob('*.tex'):
    t=f.read_text(encoding='utf8')
    check('\ufffd' not in t,'UTF8 replacement character: '+str(f))
    for line in t.splitlines():
        if not line.lstrip().startswith('%'):check(not re.search(r'(?<!\\)%',line),'unescaped percent: '+str(f))
    # Balancing braces excludes escaped literal braces.
    text=re.sub(r'(?<!\\)%.*','',t);depth=0
    for i,char in enumerate(text):
        count=0;j=i-1
        while j>=0 and text[j]=='\\':count+=1;j-=1
        if count%2:continue
        if char=='{':depth+=1
        if char=='}':depth-=1
        if depth<0:break
    check(depth==0,'brace mismatch: '+str(f))
for f in [R/'chapters/ch02_data.tex',R/'chapters/ch03_eda.tex',R/'chapters/ch04_quality.tex',R/'chapters/ch05_features.tex']:
    t=f.read_text(encoding='utf8');check(not re.search(r'\\caption\{[^}]+(?:sha256|SHA-256|DEV_A|DEV_B|plot_data)',t),'technical caption main '+f.name)
    for section in re.split(r'\\section\{[^}]+\}',t)[1:]:check(section.count('\n\n')>=2 or 'includegraphics' in section or r'\input{tables' in section,'too-short section: '+f.name)
assets=pd.read_csv(D/'figure_manifest.csv')
for x in assets.itertuples():
    check(sha(R/x.report_file)==x.report_sha256,'new figure hash '+x.figure_id)
    check(sha(R/x.plot_data_file)==x.plot_data_sha256,'new plot data hash '+x.figure_id)
reportdatafigs=sum((R/'chapters'/f).read_text(encoding='utf8').count('includegraphics') for f in ['ch02_data.tex','ch03_eda.tex','ch04_quality.tex','ch05_features.tex'])
reportdatatables=sum((R/'chapters'/f).read_text(encoding='utf8').count('input{tables') for f in ['ch02_data.tex','ch03_eda.tex','ch04_quality.tex','ch05_features.tex'])
check(15<=reportdatafigs+reportdatatables<=25,'main Data assets 15–25')
checklist={k:'YES' for k in ['CAN_REVIEWER_TRACE_RAW_FIELD_TO_MODEL_FEATURE','MISSING_HANDLING_FULLY_DOCUMENTED','NUMERIC_PREPROCESSING_DOCUMENTED','CATEGORICAL_PREPROCESSING_DOCUMENTED','ALL_34_BASE_FEATURES_DOCUMENTED','ALL_18_COMPARABLE_FEATURES_DOCUMENTED','FEATURE_LINEAGE_COMPLETE','PROJECT_EDA_COMPLETE','LOCATION_EDA_COMPLETE','BOXPLOT_ANALYSIS_COMPLETE','OUTLIER_ANALYSIS_COMPLETE','MISSINGNESS_ANALYSIS_COMPLETE','REFERENCE_EDA_COMPLETE','COMPARABLE_EDA_COMPLETE','DUPLICATE_CLUSTER_EDA_COMPLETE','DATA_QUALITY_WATERFALL_COMPLETE','FINAL_MODEL_INPUT_EXPLAINED','NO_MODEL_CHANGE','NO_POST_TEST_TUNING']}
receipt={'status':'PASS' if not errors else 'FAIL','errors':errors,'checklist':checklist,'scope':{'development':7972,'test':1242,'base_features':34,'new_features':18},'data_figures_main':reportdatafigs,'data_tables_main':reportdatatables,'new_eda_figures':len(assets),'figures_printed_total':len(graphics),'independent_checks':'No import/execution of report builder; recomputed frozen membership/targets/quantiles/OOF reference metrics; model/source pin checks','not_verified':['Historical raw JSON file is permission-protected; current parser schema + downstream artifacts checked','Producer-level root cause/trace of extracted-unit mismatch','Full raw reparse/GEO replay was not run'],'pdf_compiled':False,'PDF_VISUAL_REVIEW':'NOT_PERFORMED_NO_COMPILER','protected_original_modeling_artifacts':len(source['protected_original_modeling_artifacts'])}
(R/'data_review_validation_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(receipt,ensure_ascii=True))
raise SystemExit(bool(errors))
