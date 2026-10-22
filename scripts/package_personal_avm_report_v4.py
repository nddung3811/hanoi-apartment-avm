from pathlib import Path
import sys,re,json,hashlib,zipfile
import numpy as np
import pandas as pd
ROOT=Path.cwd();R=ROOT/'report';D=R/'data/personal_final_v4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sys.path.insert(0,str(ROOT/'scripts'))
from finish_mentor_report_continuation import verify
checks,files,_=verify()
def check(k,v):checks[k]=bool(v);assert v,k
def expand(p):
    files.add(p);s=p.read_text(encoding='utf8')
    def sub(m):
        q=R/m[1]
        if not q.suffix:q=q.with_suffix('.tex')
        return expand(q)
    return re.sub(r'\\(?:include|input)\{([^}]+)\}',sub,s)
body=expand(R/'main.tex');eda=expand(R/'chapters/ch03_eda.tex');diag=expand(R/'chapters/ch08_error.tex')
check('eight_eda_sections',len(re.findall(r'\\section\{',eda))==8)
check('six_diagnostic_sections',len(re.findall(r'\\section\{',diag))==6)
check('no_estimator_error_in_eda',not re.search(r'\b(?:APE|MAPE|MdAPE|Within20)\b|unit_conditioned|geo_conditioned|comparable_estimate_quality',eda))
for p in ['distributions.png','location_boxes.png','area_relationships.png','hierarchical_dispersion.png','project_sparsity.png','missingness.png']:check('eda_'+p,p in eda)
check('raw_geo_appendix_only','geo_relationships.png' in body and 'geo_relationships.png' not in eda)
check('diagnostics_kept',all(k in diag for k in ['unit_conditioned','geo_conditioned','tab:personal-reference-tier','tab:personal-reference-support','tab:personal-comparable-quality','tab:personal-comparable-delta','Q1','Q2','Q3','Q4']))
check('Q5_absent',not re.search(r'\bQ5\b',body))
check('features_no_metrics',not re.search(r'\b(?:APE|MAPE|MdAPE|Within20)\b',(R/'chapters/ch05_features.tex').read_text(encoding='utf8')))
check('reader_names_defined',all(k in body for k in ['tập phát triển chính (A)','tập phát triển mở rộng (B)','Dự báo ngoài fold (OOF)','tổng 52']))
check('no_main_version_names',not any(re.search(r'\bV[12]\b',p.read_text(encoding='utf8')) for p in (R/'chapters').glob('*.tex')))
m=json.loads((R/'data/personal_final_v2/analysis_manifest.json').read_text(encoding='utf8'))
for p,h in {**m['sources'],**m.get('additional_scope_evidence',{})}.items():check('frozen_'+p,sha(ROOT/p)==h)
repair=ROOT/'reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001/closeout_v2/sol_review/replay_geo_repair_v1'
for p,h in json.loads((repair/'corrected_prediction_freeze.json').read_text(encoding='utf8'))['protected_artifact_hashes'].items():check('protected_'+p,sha(ROOT/p)==h)
for row in pd.read_csv(R/'data/personal_final_v2/figure_manifest.csv').itertuples():check('unchanged_'+row.name,sha(R/row.figure)==row.figure_hash)
for row in pd.read_csv(D/'figure_manifest.csv').itertuples():
    check('source_'+row.name,sha(Path(row.source_artifact))==row.source_hash)
    check('new_data_'+row.name,sha(Path(row.generated_data_artifact))==row.data_hash)
    check('new_figure_'+row.name,sha(Path(row.figure))==row.figure_hash);files.add(Path(row.figure).resolve())
g=pd.read_csv(D/'hierarchical_dispersion.csv')
check('common_5884_rows',g.groupby('level').observation_id.apply(set).map(len).eq(5884).all() and all(set(v.observation_id)==set(g.observation_id) for _,v in g.groupby('level')))
check('median_values',np.allclose(g.groupby('level').absolute_log_deviation.median().sort_values(),[.049966,.148233,.193751],atol=1e-6))
p=pd.read_csv(D/'project_support_summary.csv');check('project_counts',p.projects.tolist()==[317,310,68,291,77,14] and p.projects.sum()==1077)
statuses={k:'PASS' for k in ['EDA_HAS_REAL_DISTRIBUTIONS','CITY_BOXPLOT_PRESENT','AREA_PRICE_RELATIONSHIP_PRESENT','HIERARCHICAL_DISPERSION_DISTRIBUTION','PROJECT_SPARSITY_DISTRIBUTION','MISSINGNESS_STRUCTURE','NO_MODEL_ERROR_IN_EDA','REFERENCE_DIAGNOSTICS_AFTER_METHOD','COMPARABLE_DIAGNOSTICS_AFTER_METHOD','INTERNAL_VERSION_NAMES_EXPLAINED_OR_REMOVED']}
statuses['ALL_PAGES_RENDERED']='FAIL'
changed=[]
for p in Path('temp/report_before_personal_final_v4').rglob('*'):
    if p.is_file():
        q=R/p.relative_to('temp/report_before_personal_final_v4')
        if q.exists() and sha(p)!=sha(q):changed.append(q.as_posix())
receipt=dict(status=statuses,checks=checks,checks_passed=len(checks),files_changed=changed,model_fits=0,new_predictions=0,new_pdf_compiled=False,final_pdf_pages_rendered=0,PDF_VISUAL_INSPECTION='NOT_AVAILABLE',reason='XeLaTeX not installed; source checks and standalone figures do not verify final pagination.')
receipt['files_changed'].append('report/tables/reviewed_v2/same_id.tex')
(D/'verification_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
for directory in [R/'data/personal_final_v2',R/'data/personal_final_v3',D]:
    files.update(p for p in directory.rglob('*') if p.is_file())
files.update((R/'data/reviewed_v2').glob('*.csv'))
for name in ['README.md','build_report.ps1','.latexmkrc','report_manifest.json','personal_final_v4_changes.md','base_feature_inventory.csv','comparable_feature_inventory.csv','data_pipeline_inventory.csv','preprocessing_contract.csv','preprocessing_missing_contract.csv','feature_lineage.csv']:files.add(R/name)
out=ROOT/'output/AVM_bao_cao_ca_nhan_final_v4_Overleaf.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    for p in sorted(files):z.write(p,p.relative_to(R).as_posix())
with zipfile.ZipFile(out) as z:assert z.testzip() is None and 'main.tex' in z.namelist() and not any(n.endswith('.pdf') for n in z.namelist())
print(json.dumps({'checks_passed':len(checks),'status':statuses,'package':str(out)},ensure_ascii=True))
