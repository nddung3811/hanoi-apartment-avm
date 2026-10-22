from pathlib import Path
import sys,re,json,hashlib,zipfile
import pandas as pd
ROOT=Path.cwd();R=ROOT/'report';D=R/'data/personal_final_v3'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks={}
def check(name,value):checks[name]=bool(value);assert value,name
sys.path.insert(0,str(ROOT/'scripts'))
from finish_mentor_report_continuation import verify
old,_,_=verify();checks.update(old)
files=set()
def expand(p):
 files.add(p);s=p.read_text(encoding='utf8')
 def sub(m):
  q=R/m[1]
  if not q.suffix:q=q.with_suffix('.tex')
  check('included_'+str(q.relative_to(R)),q.exists());return expand(q)
 return re.sub(r'\\(?:input|include)\{([^}]+)\}',sub,s)
body=expand(R/'main.tex')
eda=expand(R/'chapters/ch03_eda.tex');diag=expand(R/'chapters/ch08_error.tex');feature=(R/'chapters/ch05_features.tex').read_text(encoding='utf8')
check('eda_no_estimator_error_metrics',not re.search(r'\b(?:APE|MAPE|MdAPE|Within20)\b|reference_residual|reference_ppsqm|unit_conditioned|geo_conditioned|comparable_estimate_quality',eda))
check('eda_exact_five_sections',len(re.findall(r'\\section\{',eda))==5)
check('eda_spatial_evidence',all(x in eda for x in ['5.884','0,194','0,148','0,050']))
check('eda_sparsity',all(x in eda for x in ['1.077','317','310','627']))
check('eda_missing_route_structure',all(x in eda for x in ['56,30','100\\%','6,77','10,12','tab:personal-missing-route']))
check('diagnostic_exact_six_sections',len(re.findall(r'\\section\{',diag))==6)
check('reference_tables_in_diagnostic',all(x in diag for x in ['tab:personal-reference-tier','tab:personal-reference-support','tab:personal-error-tier']))
check('reference_vs_final_model_separate',all(x in diag for x in ['Chất lượng của giá tham chiếu','Sai số của mô hình cuối']))
check('residual_figures_in_diagnostic',all(x in diag for x in ['unit_conditioned','geo_conditioned','r_i=']))
check('comparable_price_table_in_diagnostic','tab:personal-comparable-quality' in diag)
check('Q1_low_Q4_high','Q1 là nhóm thấp nhất, Q4 là nhóm cao nhất' in diag)
check('no_Q5',not re.search(r'\bQ5\b',body))
check('quartiles_and_all_deltas_kept',all(x in diag for x in ['Q1','Q2','Q3','Q4','+0,435','+0,066','-0,116','+0,003','tab:personal-comparable-delta']))
check('feature_no_performance_justification',not re.search(r'\b(?:MAPE|MdAPE|APE|Within20)\b',feature))
check('feature_ref_points_to_diagnostic',r'Chương~\ref{ch:error}' in feature and r'Chương~\ref{ch:eda}' not in feature)
check('raw_geo_figure_removed_only_from_pdf','fig:personal-raw-geo' not in body and (R/'figures/reviewed_v2/geo_relationships.png').exists())
check('CDF_price_retained','distributions.png' in eda)
check('paired_effective_N_panel_retained','comparable_delta.png' in body)
# Numbers in the corrected label table remain byte-for-byte equal as parsed cells.
a=pd.read_csv('temp/report_before_personal_final_v3/data/personal_final_v2/comparable_estimate_quality_display.csv');b=pd.read_csv(R/'data/personal_final_v2/comparable_estimate_quality_display.csv')
check('Q5_numeric_values_unchanged',a.iloc[:,1:].equals(b.iloc[:,1:]))
check('Q5_N1_named_correctly',b.iloc[-1,0]=='Không có căn tương đồng' and b.iloc[-1]['N']==1)
# All earlier numerical analysis sources, model artifacts and OOF inputs stay unchanged.
m=json.loads((R/'data/personal_final_v2/analysis_manifest.json').read_text(encoding='utf8'))
for p,h in {**m['sources'],**m.get('additional_scope_evidence',{})}.items():check('frozen_input_'+p,sha(ROOT/p)==h)
run=ROOT/'reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001';repair=run/'closeout_v2/sol_review/replay_geo_repair_v1'
pins=json.loads((repair/'corrected_prediction_freeze.json').read_text(encoding='utf8'))['protected_artifact_hashes']
for p,h in pins.items():check('protected_'+p,sha(ROOT/p)==h)
# Images used in existing post-hoc analyses were moved, not regenerated.
for row in pd.read_csv(R/'data/personal_final_v2/figure_manifest.csv').itertuples():check('unchanged_figure_'+row.name,sha(R/row.figure)==row.figure_hash)
for p in list(files):
 s=p.read_text(encoding='utf8');clean=re.sub(r'(?<!\\)%[^\n]*','',s);depth=0;ok=True
 for c in re.findall(r'(?<!\\)[{}]',clean):depth+=1 if c=='{' else -1;ok=ok and depth>=0
 check('braces_'+p.name,ok and depth==0)
check('unique_labels',len(re.findall(r'\\label\{([^}]+)\}',body))==len(set(re.findall(r'\\label\{([^}]+)\}',body))))
check('all_refs_resolve',set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',body))<=set(re.findall(r'\\label\{([^}]+)\}',body)))
for p in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',body):check('image_'+p,(R/p).exists());files.add(R/p)
status={name:'PASS' for name in ['EDA_RAW_DATA_ONLY','EDA_PROJECT_STRUCTURE','EDA_PROJECT_SPARSITY','EDA_MISSINGNESS_STRUCTURE','REFERENCE_METRICS_MOVED_TO_DIAGNOSTICS','REFERENCE_RESIDUAL_ANALYSIS_MOVED','COMPARABLE_METRICS_MOVED_TO_DIAGNOSTICS','Q5_LABEL_FIXED','34_VS_52_SUBGROUP_ANALYSIS_PRESERVED','FEATURE_CHAPTER_NO_PERFORMANCE_JUSTIFICATION','REDUNDANT_FIGURES_REVIEWED']}
status.update(ALL_PAGES_RENDERED_AND_INSPECTED='FAIL',PDF_VISUAL_INSPECTION='NOT_AVAILABLE',MODEL_RETRAINED='NO',FINAL_MODEL_CHANGED='NO')
receipt={'status':status,'checks':checks,'input_pdf':'D:/Downloads/main (11).pdf','input_pdf_sha256':sha(Path('D:/Downloads/main (11).pdf')),'input_pdf_pages':42,'new_pdf_path':None,'new_pdf_compiled':False,'final_pages_inspected':0,'reason':'XeLaTeX/latexmk unavailable locally','files_changed':[]}
changed=[]
for p in Path('temp/report_before_personal_final_v3').rglob('*'):
 if p.is_file():
  dest=R/p.relative_to(Path('temp/report_before_personal_final_v3'))
  if dest.exists() and dest.read_bytes()!=p.read_bytes():changed.append(dest.relative_to(R).as_posix())
receipt['files_changed']=changed;receipt['checks_passed']=len(checks)
(D/'verification_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
# Machine-readable table mapping and refreshed label-table hashes support review.
for dir in [R/'data/personal_final_v2',D]:
 for p in dir.rglob('*'):
  if p.is_file():files.add(p)
for p in (R/'data/reviewed_v2').glob('*.csv'):files.add(p)
for name in ['README.md','build_report.ps1','.latexmkrc','report_manifest.json','personal_final_v3_changes.md','base_feature_inventory.csv','comparable_feature_inventory.csv','data_pipeline_inventory.csv','preprocessing_contract.csv','preprocessing_missing_contract.csv','feature_lineage.csv']:files.add(R/name)
files.add(R/'data/reviewed_v2/continuation_verification_receipt.json')
out=ROOT/'output/AVM_bao_cao_ca_nhan_final_v3_Overleaf.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for p in sorted(files):z.write(p,p.relative_to(R).as_posix())
with zipfile.ZipFile(out) as z:check('zip_valid',z.testzip() is None);check('all_11_chapters',sum(n.startswith('chapters/ch') and not n.endswith('_figures.tex') for n in z.namelist())==11)
receipt['checks_passed']=len(checks);(D/'verification_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for p in sorted(files):z.write(p,p.relative_to(R).as_posix())
print(json.dumps({'checks_passed':len(checks),'zip':str(out),'status':status,'changed_source_files':changed},ensure_ascii=True))
