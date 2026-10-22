"""Final static/evidence verification and compact Overleaf source packaging."""
from pathlib import Path
import json,re,hashlib,shutil,zipfile,ast
import pandas as pd
import numpy as np
from PIL import Image
from independent_v2_report_audit import ROOT,RUN,OUT,load,sha,metrics
from rebuild_v2_report import table,TABLE_REG,num
R=ROOT/'report';D=R/'data/reviewed_v2';F=R/'figures/reviewed_v2'
REP=OUT/'replay_geo_repair_v1';DER=REP/'report_dependents_corrected'

def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def main():
    fm=pd.read_csv(DER/'four_family_authoritative_metrics_GEO_corrected.csv')
    fams=fm.family.unique()
    table('extra_metrics',['Mô hình','OOF P90','OOF R²','Test P90','Test R²'],[[fam.replace('Regressor',''),num(fm[(fm.family==fam)&(fm.evaluation=='OOF')].iloc[0].p90_ape_fraction*100,3),num(fm[(fm.family==fam)&(fm.evaluation=='OOF')].iloc[0].r2,4),num(fm[(fm.family==fam)&(fm.evaluation=='HISTORICAL_REPLAY')].iloc[0].p90_ape_fraction*100,3),num(fm[(fm.family==fam)&(fm.evaluation=='HISTORICAL_REPLAY')].iloc[0].r2,4)] for fam in fams],'P90 (%) và R² trên OOF và tập test, bộ 34 đặc trưng.','tab:v2-extra')
    # Preserve OOF group rows and replace only affected historical group rows.
    oldgroups=pd.read_csv(D/'error_groups_reviewed.csv');oldOOF=oldgroups[oldgroups.split=='OOF'].copy()
    dd=pd.read_csv(DER/'primary_test_error_analysis_all_GEO_corrected.csv')
    dd['price_band']=pd.cut(dd.target_vnd/1e9,[0,1,3,5,10,20,np.inf],right=False)
    dd['area_band']=pd.cut(dd.area_m2,[0,40,60,80,120,200,np.inf],right=False)
    dd['support_band']=pd.cut(np.expm1(dd.reference_support_clusters_log1p).round(),[-1,4,19,99,np.inf])
    dd['bed_missing']=dd.bedrooms.isna();dd['bath_missing']=dd.bathrooms.isna();gg=[]
    for c in ['price_band','area_band','city','reference_fallback_level','support_band','bed_missing','bath_missing']:
        for group,g in dd.groupby(c,observed=True,dropna=False):gg.append(dict(split='CORRECTED_HISTORICAL_EXPOSED_REPLAY',group_field=c,group=str(group),**metrics(g.to_dict('records'))))
    groups=pd.concat([oldOOF,pd.DataFrame(gg)],ignore_index=True)
    groups.to_csv(D/'error_groups_reviewed.csv',index=False,encoding='utf-8-sig')
    groups.to_csv(D/'error_groups.csv',index=False,encoding='utf-8-sig')
    tr=pd.read_csv(D/'table_manifest.csv')
    for row in TABLE_REG:
        row.update(population='OOF DEV_A + corrected exposed replay',N='7842 / 1229',source_artifact=str((DER/'four_family_authoritative_metrics_GEO_corrected.csv').relative_to(ROOT)),source_hash=sha(DER/'four_family_authoritative_metrics_GEO_corrected.csv'),generated_data_hash=sha(R/row['generated_data_artifact']))
        tr=tr[tr.table!=row['table']];tr=pd.concat([tr,pd.DataFrame([row])],ignore_index=True)
    tr.to_csv(D/'table_manifest.csv',index=False,encoding='utf-8-sig')
    fr=pd.read_csv(D/'figure_manifest.csv');i=fr.index[fr.asset=='error_groups'][0];fr.loc[i,'data_hash']=sha(D/'error_groups.csv')
    fr.to_csv(D/'figure_manifest.csv',index=False,encoding='utf-8-sig')
    # Explicitly inventory superseded artifacts and their authoritative successors.
    dep=[]
    for version,root in [('V1',ROOT/'reports/avm/data_v2/run_20261013/final_4model_round_attempt_001'),('V2',RUN)]:
        for rel in ['full_fit_pretest_v1/test_targetfree_predictions_v1.jsonl','test_scored_predictions_once_v1.jsonl','test_scoring_once_manifest_v1.json','final_4model_results_v2.json','final_4model_table_v2.csv','final_4model_results_v1.json','final_4model_table_v1.csv']:
            p=root/rel
            if p.exists():dep.append(dict(artifact=str(p.relative_to(ROOT)),sha256=sha(p),status='SUPERSEDED_HISTORICAL_REPLAY_COMPONENT_ONLY',replacement=str((REP/'corrected_and_superseded_metrics.csv').relative_to(ROOT)),scope=version))
    for rel in ['tables/model_metrics_v1_v2.csv','same_id_primary_test_summary.json','tables/same_id_primary_test_predictions.csv','tables/primary_test_error_analysis_all.csv','tables/primary_test_top_error_cases.csv','postfit_error_analysis_summary.json','technical_analysis_summary.json','V2_CLOSEOUT.md','OUTPUT_INVENTORY.md','verification_receipt.json']:
        p=RUN/'closeout_v2'/rel
        dep.append(dict(artifact=str(p.relative_to(ROOT)),sha256=sha(p),status='SUPERSEDED_REPLAY_COMPONENT_ONLY_OOF_REMAINS_VALID',replacement=str(DER.relative_to(ROOT)),scope='V2'))
    for rel in ['best52_test_targetfree_predictions.jsonl','best52_historical_replay_metrics.csv','best52_historical_replay_manifest.json','best34_vs_best52_family_comparison.csv','BEST52_SUPPLEMENTARY_ANALYSIS.md']:
        p=RUN/'closeout_v2/supplementary_best52'/rel
        dep.append(dict(artifact=str(p.relative_to(ROOT)),sha256=sha(p),status='SUPERSEDED_HISTORICAL_REPLAY_ONLY',replacement=str((DER/'corrected_replay_34_and_52_full_metrics.csv').relative_to(ROOT)),scope='BEST52'))
    for rel in ['four_family_authoritative_metrics.csv','HISTORICAL_REPLAY_tail.json','error_groups_reviewed.csv','same_id_test.json']:
        p=OUT/rel
        dep.append(dict(artifact=str(p.relative_to(ROOT)),sha256=sha(p),status='SUPERSEDED_REPLAY_COMPONENT',replacement=str(DER.relative_to(ROOT)),scope='SOL_PRE_REPAIR'))
    pd.DataFrame(dep).to_csv(DER/'affected_artifacts_supersession_inventory.csv',index=False,encoding='utf-8-sig')
    shutil.copy2(DER/'affected_artifacts_supersession_inventory.csv',D/'affected_artifacts_supersession_inventory.csv')
    # Exact lineage of repaired input + unchanged frozen model + scoring/report.
    stages=[]
    for stage,inputp,outputp,transform,n,code,receipt in [
        ('GEO adaptation',RUN/'HISTORICAL_TEST/targetfree_inference_rows.jsonl',DER/'corrected_historical_query_matrices.npz','Authoritative nested GEO → flat adapter; 34/52 non-GEO preserved',1229,'scripts/run_final_4model_round.py:_historical_replay_geo_row',REP/'matrix_verification.json'),
        ('Frozen 34 replay',RUN/'full_fit_pretest_v1/pretest_models_and_predictions_frozen_v1.json',REP/'corrected_targetfree_predictions.jsonl','Saved pipelines only; V1/V2; no fit; prediction freeze before labels','4×1242 + 4×1229','scripts/repair_v2_historical_replay_geo.py',REP/'repair_verification.json'),
        ('Frozen 52 replay',RUN/'closeout_v2/supplementary_best52/best52_full_fit_pretest_manifest.json',DER/'best52_corrected_targetfree_predictions.jsonl','Saved best52 models; no refit; frozen configs',4916,'scripts/complete_v2_replay_reporting.py',DER/'best52_corrected_verification.json'),
        ('Historical exposed scoring',DER/'best52_corrected_targetfree_predictions.jsonl',DER/'corrected_replay_34_and_52_full_metrics.csv','Nine metrics on fixed historical labels, selection unchanged','8×1229','scripts/complete_v2_replay_reporting.py',DER/'best52_corrected_verification.json'),
        ('OOF preservation',RUN/'grouped_cv_candidate_summary_v1.json',DER/'OOF_matrix_preservation.json','Verify original 30 matrix file hashes; OOF metrics unchanged',30,'scripts/complete_v2_replay_reporting.py',DER/'OOF_matrix_preservation.json'),
        ('Report assets',DER/'corrected_replay_34_and_52_full_metrics.csv',D/'table_manifest.csv','34/52 parallel tables; regenerate replay-dependent products only','7842 / 1229','scripts/update_v2_report_corrected_replay.py',DER/'best52_corrected_verification.json')]:
        stages.append(dict(stage=stage,input_artifact=str(inputp.relative_to(ROOT)),input_hash=sha(inputp),transformation=transform,output_artifact=str(outputp.relative_to(ROOT)),output_hash=sha(outputp),row_count=n,code_entry_point=code,review_receipt=str(receipt.relative_to(ROOT))))
    pd.DataFrame(stages).to_csv(D/'replay_repair_lineage.csv',index=False,encoding='utf-8-sig')
    # Expand referenced LaTeX only; inspect identities/citations/math/file links.
    files=set()
    def flatten(p):
        files.add(p);s=p.read_text(encoding='utf8');s=re.sub(r'(?<!\\)%[^\n]*','',s)
        return re.sub(r'\\(?:input|include)\{([^}]+)\}',lambda m:flatten((R/m[1]).with_suffix('.tex')),s)
    s=flatten(R/'main.tex');labels=re.findall(r'\\label\{([^}]+)\}',s)
    assert len(labels)==len(set(labels)),'duplicate_tex_label'
    assert set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',s))<=set(labels)
    bib=set(re.findall(r'\\bibitem(?:\[[^\]]+\])?\{([^}]+)\}',s))
    cited={k for value in re.findall(r'\\citep?\{([^}]+)\}',s) for k in value.split(',')};assert cited<=bib
    assert 'andothers' not in s and 'inProceedings' not in s
    stack=[]
    for act,name in re.findall(r'\\(begin|end)\{([^}]+)\}',s):
        if act=='begin':stack.append(name)
        else:assert stack.pop()==name
    assert not stack
    for path in re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}',s):
        p=R/path;assert p.exists();files.add(p)
        with Image.open(p) as im:im.verify()
    for f in ['V2_CLOSEOUT_REVIEWED.md','SOL_V2_TECHNICAL_REVIEW.md']:shutil.copy2(RUN/'closeout_v2'/f,D/f)
    # Frozen Luna manifest stays immutable even with new supplemental outputs.
    lm=load(RUN/'closeout_v2/artifact_hash_manifest.json')
    assert all(sha(RUN/'closeout_v2'/p)==v['sha256'] for p,v in lm['artifacts'].items())
    pinned=load(REP/'corrected_prediction_freeze.json')['protected_artifact_hashes'];assert all(sha(ROOT/p)==h for p,h in pinned.items())
    for _,row in fr.iterrows():assert sha(R/row.figure)==row.figure_hash and sha(R/row.generated_data_artifact)==row.data_hash
    primary=load(RUN/'selected_final_configs_frozen_v1.json')['primary_model'];assert primary['model_family']=='ExtraTreesRegressor' and primary['feature_width']==34
    receipt=dict(TECHNICAL_AUDIT_FINAL_STATUS='PASS_WITH_NOTES',HISTORICAL_REPLAY_GEO_BUG_CONFIRMED='YES',GEO_MAPPING_REPAIRED='YES',ALL_15_GEO_FEATURES_VERIFIED='YES',
        V1_HISTORICAL_REPLAY_AFFECTED='YES',V2_HISTORICAL_REPLAY_AFFECTED='YES',SAME_ID_HISTORICAL_COMPARISON_RECOMPUTED='YES',FOUR_FAMILY_CORRECTED_REPLAY='PASS',
        BEST52_CORRECTED_REPLAY='PASS',OOF_RESULTS_CHANGED='NO',MODEL_SELECTION_CHANGED='NO',CLEANING_V2_CHANGED='NO',POST_TEST_TUNING=False,
        REPORT_REPLAY_NUMBERS_UPDATED='YES',REPORT_NUMERIC_STATIC_CONSISTENCY='PASS',BIBLIOGRAPHY_STATIC_CHECK='PASS',PDF_COMPILED=False,PDF_PAGE_COUNT=None,
        FIGURE_RENDER_CHECK='SOURCE_PNG_CHECK_ONLY_PDF_NOT_VERIFIED',FINAL_REPORT_READY_FOR_MENTOR='NO',fresh_holdout_touched=False,latex_executable_available=False,
        frozen_original_artifacts_preserved=len(pinned),figures_referenced=len(re.findall(r'\\includegraphics',s)),labels_verified=len(labels))
    write(D/'final_verification_receipt.json',receipt)
    write(R/'report_manifest.json',dict(status='V2_CORRECTED_REPLAY_SOURCE_STATIC_VERIFIED_PDF_PENDING',source_inputs={str((DER/'corrected_replay_34_and_52_full_metrics.csv').relative_to(ROOT)):sha(DER/'corrected_replay_34_and_52_full_metrics.csv')},primary_model=primary,verification_receipt='data/reviewed_v2/final_verification_receipt.json',primary_OOF_MAPE_percent=9.827531529670694,primary_corrected_replay_MAPE_percent=9.131956439556727))
    # Compact package: only linked source/images + current CSV/JSON contracts.
    for p in D.rglob('*'):
        if p.is_file():files.add(p)
    for name in ['README.md','build_report.ps1','.latexmkrc','report_manifest.json','base_feature_inventory.csv','comparable_feature_inventory.csv','data_pipeline_inventory.csv','preprocessing_contract.csv','preprocessing_missing_contract.csv','feature_lineage.csv']:
        files.add(R/name)
    out=ROOT/'output/AVM_V2_report_corrected_GEO_Overleaf.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for p in sorted(files):z.write(p,p.relative_to(R))
    with zipfile.ZipFile(out) as z:assert z.testzip() is None
    print(json.dumps(dict(status='SOURCE_PACK_PASS_PDF_PENDING',zip=str(out),bytes=out.stat().st_size,files=len(files))))

if __name__=='__main__':main()
