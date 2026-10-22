"""Supplement frozen V2 closeout: reporting corrections and bounded source reuse."""
from pathlib import Path
import json, csv, hashlib
import numpy as np
import pandas as pd
from independent_v2_report_audit import RUN, OLD, ROOT, OUT, rows, load, metrics, sha, write, table

def main():
    d=pd.read_csv(RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv')
    current=d.set_index('observation_id')
    evidence=pd.read_csv(ROOT/'report/postfreeze_outlier_analysis_v1/exact_source_evidence.csv')
    cases=pd.read_csv(ROOT/'report/postfreeze_outlier_analysis_v1/selected_cases_source_review.csv')
    verified=[]
    for oid in ['46014954:confirmed_unit','46128699:confirmed_unit']:
        assert oid in current.index
        old=cases[cases.observation_id==oid].iloc[0]; new=current.loc[oid]
        assert old.actual_vnd==new.target_vnd and old.area_m2==new.area_m2
        ee=evidence[evidence.observation_id==oid]
        assert len(ee)>0
        for _,e in ee.iterrows():
            p=ROOT/e.snapshot_path; b=p.read_bytes()
            assert hashlib.sha256(b).hexdigest()==e.snapshot_sha256
            assert b[int(e.byte_offset_start):int(e.byte_offset_end_exclusive)].decode('utf8')==e.exact_raw_quote
        verified.append(dict(observation_id=oid,source_status='REUSED_CURRENT_PAIR_HASH_BYTE_SPANS_VERIFIED',target_vnd=new.target_vnd,
            area_m2=new.area_m2,prediction_vnd=new.prediction_vnd,APE_percent=100*new.ape_fraction,
            source_note=old.source_review_note_vi,snapshot_sha256=ee.iloc[0].snapshot_sha256,verified_spans=len(ee)))
    table('source_examples_reverified.csv',verified)
    corrections=rows(ROOT/'reports/avm/round2_extension/run_20261012/new_clean_extracted_unit_complete_review_attempt_001/effective113_proposed_corrections_v4.jsonl')
    b={r['observation_id']:r for r in rows(RUN/'DEV_B/development_rows.jsonl')}
    for r in corrections:
        if r['observation_id'] in b:
            v=b[r['observation_id']]; expected=r['proposed_new_pair']
            assert v['asking_price_vnd']==expected['asking_price_vnd'] and v['area_m2']==expected['area_m2']
    policy=pd.read_csv(ROOT/'reports/avm/data_cleaning_v2_design_20261014/final_policy/data_cleaning_v2_all_rows.csv')
    for action,file in [('HARD_EXCLUDE','data_v2_excluded_rows.csv'),('QUARANTINE_REVIEW','data_v2_quarantine_rows.csv')]:
        expected=set(policy[(policy.scope!='SOURCE_OUTSIDE_FINAL_SCOPES')&(policy.proposed_action==action)].observation_id)
        observed=pd.read_csv(RUN/file)
        assert observed.observation_id.is_unique and set(observed.observation_id)==expected
    # Exact proposal field names are retained in supplemental receipt.
    write('previous_corrections.json',[dict(proposal=r,retained=r['observation_id'] in b,current_row=b.get(r['observation_id'])) for r in corrections])
    # Reclassify logical groups using the reviewed existing feature inventory.
    inventory=pd.read_csv(ROOT/'report/base_feature_inventory.csv')
    mapping=dict(zip(inventory.Feature,inventory['Nhóm']))
    importance=pd.read_csv(RUN/'closeout_v2/tables/shap_oof_logical_importance.csv')
    importance['feature_family']=importance.logical_feature.map(mapping)
    assert importance.feature_family.notna().all() and len(importance)==34
    importance.to_csv(OUT/'shap_logical_importance_reviewed.csv',index=False,encoding='utf-8-sig')
    fam=importance.groupby('feature_family').mean_abs_grouped_shap_log_price.sum().reset_index()
    fam['share_of_sum_mean_abs_logical_SHAP']=fam.mean_abs_grouped_shap_log_price/fam.mean_abs_grouped_shap_log_price.sum()
    fam.to_csv(OUT/'shap_family_shares_reviewed.csv',index=False,encoding='utf-8-sig')
    z=np.load(RUN/'closeout_v2/shap_oof_logical_values.npz')
    ref=[i for i,n in enumerate(z['logical_feature_names']) if mapping[n]=='reference/price-anchor']
    refsum=z['shap_values_log_price'][:,ref].astype(float).sum(axis=1)
    pd.DataFrame(dict(observation_id=z['observation_ids'],reference_block_SHAP_log_price=refsum)).to_csv(OUT/'reference_block_reviewed.csv',index=False)
    # Error bins descriptive only, never change row action.
    summary=[]
    for split,name in [('OOF','primary_oof_error_analysis_all.csv'),('HISTORICAL_REPLAY','primary_test_error_analysis_all.csv')]:
        dd=pd.read_csv(RUN/'closeout_v2/tables'/name)
        if split=='HISTORICAL_REPLAY':
            query=pd.DataFrame(rows(RUN/'HISTORICAL_TEST/targetfree_inference_rows.jsonl')).set_index('observation_id')
            for c in ['bedrooms','bathrooms']:
                dd[c]=dd.observation_id.map(query[c])
        dd['price_band']=pd.cut(dd.target_vnd/1e9,[0,1,3,5,10,20,np.inf],right=False)
        dd['area_band']=pd.cut(dd.area_m2,[0,40,60,80,120,200,np.inf],right=False)
        if 'reference_support_clusters_log1p' in dd:
            dd['support_band']=pd.cut(np.expm1(dd.reference_support_clusters_log1p).round(),[-1,4,19,99,np.inf])
        dd['bed_missing']=dd.bedrooms.isna();dd['bath_missing']=dd.bathrooms.isna()
        for col in ['price_band','area_band','city','reference_fallback_level','support_band','bed_missing','bath_missing']:
            if col not in dd: continue
            for group,g in dd.groupby(col,observed=True,dropna=False):
                summary.append(dict(split=split,group_field=col,group=str(group),**metrics(g.to_dict('records'))))
        a=dd.ape_fraction; tail=dd[a>=a.quantile(.95)]
        write(split+'_tail.json',dict(n=len(dd),APE_over_50=int((a>.5).sum()),APE_over_100=int((a>1).sum()),
            P95_rows=len(tail),P95_share_sum_APE=float(tail.ape_fraction.sum()/a.sum()),
            top5_SSE_share=float(dd.nlargest(5,'absolute_error_vnd').absolute_error_vnd.pow(2).sum()/dd.absolute_error_vnd.pow(2).sum())))
    table('error_groups_reviewed.csv',summary)
    # Exact tested configurations; lexical config labels do not override params.
    grid=load(RUN/'search_config_manifest_v1.json')['search_grid']
    table('tested_hyperparameters_reviewed.csv',[dict(family=k,config=v['config_id'],params=json.dumps(v['params'],sort_keys=True)) for k,vs in grid.items() for v in vs])
    for cache in ['fold_feature_cache_attempt_004','fold_feature_cache_devb_shared_v1']:
        man=load(RUN/cache/'feature_cache_manifest.json')
        pop=next(iter(man['families']))
        for f in man['families'][pop]['folds']:
            rr=rows(RUN/f['nested_fit_audit_path']); inner={r['observation_id']:r['inner_fold'] for r in rr}
            assert len(rr)==len(inner)==f['fit_rows']
            assert all(all(inner[x]!=r['inner_fold'] for x in r['selected_donor_ids']) for r in rr)
    write('supplemental_verification.json',dict(status='PASS',nested_V6_donor_isolation_verified=True,source_examples=2,
        SHAP_family_mapping_corrected=True,model_rerun=False,cohort_change=False,policy_change=False))
    print('SUPPLEMENTAL_REVIEW=PASS')

if __name__=='__main__':main()
