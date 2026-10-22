"""Correct frozen best-52 replay and derive affected report assets only."""
from pathlib import Path
import sys,json,hashlib,csv,ast
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from repair_v2_historical_replay_geo import ROOT,V2,V1,OUT,read,jread,sha,metrics,equal
import scripts.run_final_4model_round as runner
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import historical_matrix_hash
import scripts.closeout_data_cleaning_v2 as closeout

SUP=V2/'closeout_v2/supplementary_best52'; DER=OUT/'report_dependents_corrected'; DER.mkdir(exist_ok=True)
def write(name,obj):
    (DER/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def jsonl(p,rr):
    with p.open('x',encoding='utf8') as f:
        for r in rr:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')

def main():
    assert jread(OUT/'repair_verification.json')['status']=='PASS'
    supmanifest=jread(SUP/'artifact_hash_manifest.json')
    assert all(sha(SUP/p)==h['sha256'] for p,h in supmanifest['artifacts'].items())
    before={str(p.relative_to(ROOT)):sha(p) for p in (SUP/'models').glob('*.joblib')}
    contract=feature_contract(runner.load_anchor(ROOT/runner.ANCHOR_PATH,repo_root=ROOT).payload)
    query=read(V2/'HISTORICAL_TEST/targetfree_inference_rows.jsonl');fixed=[runner._historical_replay_geo_row(r) for r in query]
    train=read(V2/'DEV_A/development_rows.jsonl')
    old34,old52,_=runner._build_outer_query_matrices(train,query,contract,include_profile=True,outer_fold=99,audit_path=None)
    x34,x52,construction=runner._build_outer_query_matrices(train,fixed,contract,include_profile=True,outer_fold=99,audit_path=None)
    oldinfo=jread(SUP/'best52_full_fit_pretest_manifest.json')
    assert all(historical_matrix_hash(old52)==e['test_query_matrix_52_sha256'] for e in oldinfo['models'].values())
    names=list(contract.logical_order)+list(runner.PROFILE_NAMES)
    np.savez_compressed(DER/'corrected_historical_query_matrices.npz',observation_ids=[q['observation_id'] for q in query],logical_names=names,matrix34=x34,matrix52=x52)
    previous={(r['model_family'],r['observation_id']):r['prediction_vnd'] for r in read(SUP/'best52_test_targetfree_predictions.jsonl')}
    predicted=[];checks=[]
    cfg={'LightGBM':'lgbm_t00_anchor','XGBoost':'xgb_depth5_leaf2','CatBoost':'cat_depth6_l2_10','ExtraTreesRegressor':'extra_320_leaf3_80pct'}
    for fam,e in oldinfo['models'].items():
        assert e['config_id']==cfg[fam] and e['feature_width']==52 and e['population']=='DEV_A'
        p=ROOT/e['pipeline_path'];assert sha(p)==e['pipeline_sha256']
        model=joblib.load(p)
        old=np.exp(np.asarray(model.predict(old52),float));expect=np.array([previous[(fam,q['observation_id'])] for q in query]);assert np.array_equal(old,expect)
        new=np.exp(np.asarray(model.predict(x52),float));assert np.isfinite(new).all() and (new>0).all()
        predicted.extend(dict(observation_id=q['observation_id'],family=fam,logical_features=52,prediction_vnd=float(y),model_sha256=e['pipeline_sha256']) for q,y in zip(query,new))
        checks.append(dict(family=fam,config=e['config_id'],previous_buggy_replay_exact=True,model_unchanged=True))
    pp=DER/'best52_corrected_targetfree_predictions.jsonl';jsonl(pp,predicted)
    # Prediction file exists and is pinned before historical label read below.
    write('best52_corrected_prediction_freeze.json',dict(status='PREDICTIONS_FROZEN_BEFORE_LABEL_READ',predictions_sha256=sha(pp),rows=len(predicted),construction=construction,
        models=before,config_checks=checks,no_refit=True,no_selection=True,primary_unchanged='ExtraTrees DEV_A/34 extra_320_leaf3_80pct'))
    labels={r['observation_id']:r['target_vnd'] for r in read(V2/'test_scored_predictions_once_v1.jsonl')}
    scored=[dict(r,target_vnd=labels[r['observation_id']]) for r in predicted]
    jsonl(DER/'best52_corrected_scored_predictions.jsonl',scored)
    rr=pd.read_csv(OUT/'corrected_and_superseded_metrics.csv')
    base=rr[(rr.version=='V2')&(rr.evaluation=='CORRECTED_HISTORICAL_EXPOSED_REPLAY')].copy();base['logical_features']=34
    extra=pd.DataFrame([dict(version='V2',family=fam,evaluation='CORRECTED_HISTORICAL_EXPOSED_REPLAY',logical_features=52,**metrics([r for r in scored if r['family']==fam])) for fam in cfg])
    full=pd.concat([base,extra],ignore_index=True)
    full.to_csv(DER/'corrected_replay_34_and_52_full_metrics.csv',index=False,encoding='utf-8-sig')
    cv=pd.read_csv(V2/'closeout_v2/sol_review/all_48_independent_metrics.csv')
    paired=[]
    for fam in cfg:
        row={'Family':fam}
        for w in [34,52]:
            c=cv[(cv.population=='DEV_A')&(cv.family==fam)&(cv.logical_features==w)].sort_values('mape_fraction').iloc[0]
            assert c.config==cfg[fam]
            m=full[(full.family==fam)&(full.logical_features==w)].iloc[0]
            row['OOF_'+str(w)]=float(c.mape_fraction*100);row['corrected_replay_'+str(w)]=float(m.mape_fraction*100)
        paired.append(row)
    pd.DataFrame(paired).to_csv(DER/'family_34_52_compact_comparison.csv',index=False,encoding='utf-8-sig')
    # Updated base metrics table retains frozen OOF rows unchanged.
    original=pd.read_csv(V2/'closeout_v2/sol_review/four_family_authoritative_metrics.csv')
    authoritative=original.copy()
    for ix,r in authoritative.iterrows():
        if r.evaluation=='HISTORICAL_REPLAY':
            m=base[base.family==r.family].iloc[0]
            for c in ['n','mape_fraction','mdape_fraction','mae_vnd','rmse_vnd','p90_ape_fraction','p95_ape_fraction','signed_percentage_bias','within_20_fraction','r2']:authoritative.loc[ix,c]=m[c]
    authoritative.to_csv(DER/'four_family_authoritative_metrics_GEO_corrected.csv',index=False,encoding='utf-8-sig')
    # Current input matrices provide real reference and structured test context.
    ids=[q['observation_id'] for q in query];by={q['observation_id']:q for q in query}
    features34={oid:dict(zip(contract.logical_order,row)) for oid,row in zip(ids,x34)}
    features52={oid:dict(zip(runner.PROFILE_NAMES,row[34:])) for oid,row in zip(ids,x52)}
    preds=[r for r in read(OUT/'corrected_scored_predictions.jsonl') if r['version']=='V2' and r['model_family']=='ExtraTreesRegressor']
    pc=pd.Series([r.get('project_id') for r in train]).value_counts().to_dict()
    dc=pd.Series([(r.get('city'),r.get('district')) for r in train]).value_counts().to_dict()
    error=closeout._enrich_errors(preds,by,features34,features52,pc,dc,'CORRECTED_HISTORICAL_EXPOSED_REPLAY')
    error_df=pd.DataFrame(error);error_df['canonical_project_id']=error_df.observation_id.map({q['observation_id']:q.get('project_id') for q in query})
    error_df.to_csv(DER/'primary_test_error_analysis_all_GEO_corrected.csv',index=False,encoding='utf-8-sig')
    top=pd.concat([error_df.nlargest(20,'ape_fraction'),error_df.nlargest(20,'absolute_error_vnd')]).drop_duplicates('observation_id')
    top.to_csv(DER/'primary_test_top_error_cases_GEO_corrected.csv',index=False,encoding='utf-8-sig')
    tail=error_df[error_df.ape_fraction>=error_df.ape_fraction.quantile(.95)]
    write('HISTORICAL_REPLAY_tail_corrected.json',dict(n=len(error_df),APE_over_50=int((error_df.ape_fraction>.5).sum()),APE_over_100=int((error_df.ape_fraction>1).sum()),
        P95_rows=len(tail),P95_share_sum_APE=float(tail.ape_fraction.sum()/error_df.ape_fraction.sum()),top5_SSE_share=float(error_df.nlargest(5,'absolute_error_vnd').absolute_error_vnd.pow(2).sum()/error_df.absolute_error_vnd.pow(2).sum())))
    # Verify frozen training/OOF matrices directly against original pins.
    matrix_checks=[]
    for cache in ['fold_feature_cache_attempt_004','fold_feature_cache_devb_shared_v1']:
        man=jread(V2/cache/'feature_cache_manifest.json')
        for pop,fs in man['families'].items():
            for f in fs['folds']:
                p=V2/f['matrix_npz_path'];ok=sha(p)==f['matrix_npz_sha256'];assert ok;matrix_checks.append(dict(path=str(p.relative_to(ROOT)),sha256_match=True))
    ec=jread(V2/'encoded_cv_cache_v1/encoded_cv_cache_manifest.json')
    for pop,fs in ec['families'].items():
        for f in fs['folds']:
            for e in f['features'].values():
                p=V2/e['npz_path'];assert sha(p)==e['npz_sha256'];matrix_checks.append(dict(path=str(p.relative_to(ROOT)),sha256_match=True))
    write('OOF_matrix_preservation.json',dict(status='PASS',files=matrix_checks,OOF_results_changed=False,model_selection_changed=False))
    assert all(sha(ROOT/p)==h for p,h in before.items())
    write('best52_corrected_verification.json',dict(status='PASS',rows=1229,all_four_frozen_best52_replayed=True,old_best52_metrics_superseded=True,
        OOF_34_52_unchanged=True,no_refit=True,no_tuning=True,primary_model_unchanged=True,matrices_hash_verified=len(matrix_checks),checks=checks))
    print('BEST52_CORRECTED_REPLAY=PASS; OOF_MATRICES_UNCHANGED=PASS')

if __name__=='__main__':main()
