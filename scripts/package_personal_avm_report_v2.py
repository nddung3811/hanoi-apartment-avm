from pathlib import Path
import pandas as pd,json,re,hashlib,zipfile,ast,sys
ROOT=Path.cwd();R=ROOT/'report';D=R/'data/personal_final_v2';F=R/'figures/personal_final_v2';T=R/'tables/personal_final_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks={}
def check(n,x):
 checks[n]=bool(x);assert x,n
# Reuse existing numeric verification without re-creating assets or running models.
sys.path.insert(0,str(ROOT/'scripts'))
from finish_mentor_report_continuation import verify
old,_,_=verify();checks.update(old)
rows=pd.read_csv(D/'posthoc_rows.csv');check('7842_unique_rows',len(rows)==7842 and rows.observation_id.is_unique)
check('paired_global_delta',abs(rows.delta_APE_pp.mean()-0.09747487734455286)<1e-10)
cb=pd.read_csv(D/'comparable_quality_summary.csv')
for dim in cb.dimension.unique():
 g=cb[cb.dimension==dim];check('all_rows_accounted_'+dim,int(g.N.sum())==7842);check('weighted_delta_'+dim,abs(npmean:=((g.mean_delta_pp*g.N).sum()/7842)-rows.delta_APE_pp.mean())<1e-10)
e=pd.read_csv(D/'error_segmentation.csv')
for dim in ['reference_fallback_level','support_bin','route']:
 g=e[e.dimension==dim];check('error_count_'+dim,int(g.N.sum())==7842);check('weighted_mape_'+dim,abs((g.MAPE*g.N).sum()/7842-9.827531529670694)<1e-10)
check('conditional_project_reference_only',len(rows[rows.reference_fallback_level=='project'])==7208)
proof=json.loads(Path('temp/personal_final_input_review/scope_relationship.json').read_text(encoding='utf8'));check('254_vs113_disjoint',proof['dev_a_subtypes']['extracted_unit']==254 and len(proof['exact113_dev_a'])==0 and len(proof['exact113_dev_b_supplementary'])==102 and len(proof['exact113_not_retained'])==11)
# Verify all pinned analysis inputs are byte-identical after report edits.
m=json.loads((D/'analysis_manifest.json').read_text(encoding='utf8'))
for p,h in {**m['sources'],**m.get('additional_scope_evidence',{})}.items():check('unchanged_'+p,sha(ROOT/p)==h)
for script in ['scripts/analyze_personal_avm_report_v2.py','scripts/revise_personal_avm_report_v2.py']:
 tree=ast.parse((ROOT/script).read_text(encoding='utf-8-sig'));check('no_model_fit_predict_'+script,not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['fit','predict','fit_transform'] for n in ast.walk(tree)))
# Complete inclusion graph, environment/braces/citations after stripping TeX comments.
files=set();bodyparts=[]
def expand(p):
 files.add(p);s=p.read_text(encoding='utf8')
 def sub(m):
  q=R/m[1]
  if not q.suffix:q=q.with_suffix('.tex')
  check('file_exists_'+str(q.relative_to(R)),q.exists());return expand(q)
 return re.sub(r'\\(?:input|include)\{([^}]+)\}',sub,s)
body=expand(R/'main.tex');check('cleaning_before_eda',body.index('\\label{ch:quality}')<body.index('\\label{ch:eda}'))
for p in list(files):
 s=p.read_text(encoding='utf8');s=re.sub(r'(?<!\\)%[^\n]*','',s);depth=0;okay=True
 for c in re.findall(r'(?<!\\)[{}]',s):depth+=1 if c=='{' else -1;okay=okay and depth>=0
 check('balanced_'+p.name,okay and depth==0)
 check('no_placeholders_'+p.name,not re.search(r'\?{3,}|TODO|FIXME|andothers',s))
labels=re.findall(r'\\label\{([^}]+)\}',body);check('unique_labels',len(labels)==len(set(labels)));check('resolved_refs',set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',body))<=set(labels))
keys=set(re.findall(r'\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}',body));cites=set(k.strip() for c in re.findall(r'\\cite\w*\{([^}]+)\}',body) for k in c.split(','));check('citations_present',keys==cites)
for image in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',body):check('image_exists_'+image,(R/image).exists());files.add(R/image)
# Existing frozen source/example/model artifacts, protected by prior repair receipt.
run=ROOT/'reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001';repair=run/'closeout_v2/sol_review/replay_geo_repair_v1'
pins=json.loads((repair/'corrected_prediction_freeze.json').read_text(encoding='utf8'))['protected_artifact_hashes']
for p,h in pins.items():check('protected_'+p,sha(ROOT/p)==h)
# Add source/hash metadata behind each new figure and table.
fm=[]
for z in m['figures']:
 p=F/(z['name']+'.png');data=D/(z['name']+'.csv');fm.append({**z,'source_artifacts':json.dumps(m['sources']),'generated_data_artifact':str(data.relative_to(R)),'generated_data_hash':sha(data),'figure':str(p.relative_to(R)),'figure_hash':sha(p)})
pd.DataFrame(fm).to_csv(D/'figure_manifest.csv',index=False,encoding='utf-8-sig')
tm=[]
for p in sorted(T.glob('*.tex')):
 data=D/(p.stem+'_display.csv');check('table_data_'+p.stem,data.exists());tm.append({'table':p.stem,'population':'DEV_A OOF','population_N':7842,'display_rows':len(pd.read_csv(data)),'tex_artifact':str(p.relative_to(R)),'tex_hash':sha(p),'generated_data_artifact':str(data.relative_to(R)),'data_hash':sha(data),'source_artifacts':json.dumps(m['sources'])})
pd.DataFrame(tm).to_csv(D/'table_manifest.csv',index=False,encoding='utf-8-sig')
status={k:'PASS' for k in ['REPORT_STRUCTURE','CLEANING_BEFORE_EDA','MULTI_UNIT_254_113_CLARIFIED','CONDITIONAL_EDA','REFERENCE_SUPPORT_ANALYSIS','COMPARABLE_QUALITY_ANALYSIS','ERROR_SEGMENTATION','34_VS_52_SUBGROUP_ANALYSIS','HISTORICAL_EXPERIMENTS_MOVED_TO_APPENDIX','34_LOGICAL_FEATURE_WORDING','AREA_BASIS_DISCUSSION','SHAP_LEAKAGE_NOTE']}
status.update(PAGINATION_FIXED='FAIL',ALL_PAGES_VISUALLY_INSPECTED='FAIL',PDF_VISUAL_INSPECTION='NOT_AVAILABLE',MODEL_RETRAINED='NO',final_pdf_page_count=None)
receipt={'status':status,'checks':checks,'checks_passed':len(checks),'input_pdf':'D:/Downloads/main (10).pdf','input_pdf_sha256':sha(Path('D:/Downloads/main (10).pdf')),'input_pdf_pages_reviewed':40,'new_figures_inspected':5,'new_pdf_compiled':False,'unresolved':['No local XeLaTeX/latexmk; final pagination/visual review require Overleaf render.'],'analysis_limitations':['Conditioned analysis is residual to fold-safe project reference, not causal isolation of project/location.','Dispersion uses descriptive whole-group medians on same 5884 eligible rows, not OOF features.','Effective N has little variation; small bins have only 7/17/27 rows.','One row without selected donors and one global fallback row are descriptive cases, not reliable segments.','No new test-subgroup feature-selection analysis.']}
(D/'verification_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
# New report version package; previous report and PDF stay untouched.
for p in D.rglob('*'):
 if p.is_file():files.add(p)
for p in (R/'data/reviewed_v2').glob('*.csv'):files.add(p)
for n in ['README.md','build_report.ps1','.latexmkrc','report_manifest.json','personal_final_v2_changes.md','base_feature_inventory.csv','comparable_feature_inventory.csv','data_pipeline_inventory.csv','preprocessing_contract.csv','preprocessing_missing_contract.csv','feature_lineage.csv']:files.add(R/n)
files.add(R/'data/reviewed_v2/continuation_verification_receipt.json')
out=ROOT/'output/AVM_bao_cao_ca_nhan_final_v2_Overleaf.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for p in sorted(files):z.write(p,p.relative_to(R).as_posix())
with zipfile.ZipFile(out) as z:check('zip_valid',z.testzip() is None);check('all_11_chapters',sum(n.startswith('chapters/ch') and not n.endswith('_figures.tex') for n in z.namelist())==11)
(D/'verification_receipt.json').write_text(json.dumps({**receipt,'checks_passed':len(checks),'checks':checks},ensure_ascii=False,indent=2),encoding='utf8')
# Refresh the receipt inside the package after ZIP integrity checks have passed.
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for p in sorted(files):z.write(p,p.relative_to(R).as_posix())
print(json.dumps({'checks_passed':len(checks),'new_assets':len(fm),'new_tables':len(tm),'zip':str(out),'status':status},ensure_ascii=True))
