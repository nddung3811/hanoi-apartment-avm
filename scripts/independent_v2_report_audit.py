"""Independent read-only verification of frozen V2 predictions and identities.

Writes supplementary audit evidence only; never fits, scores new predictions,
changes source/cohorts, or invokes the modeling runner.
"""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001'
OLD = ROOT / 'reports/avm/data_v2/run_20261013/final_4model_round_attempt_001'
OUT = RUN / 'closeout_v2/sol_review'

def load(p):
    return json.loads(p.read_text(encoding='utf8'))

def rows(p):
    return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def metrics(rr):
    y=np.array([r['target_vnd'] for r in rr],float)
    p=np.array([r['prediction_vnd'] for r in rr],float)
    e=p-y; a=abs(e)/y
    return dict(n=len(y), mape_fraction=float(a.mean()), mdape_fraction=float(np.median(a)),
        mae_vnd=float(abs(e).mean()), rmse_vnd=float(np.sqrt(np.mean(e**2))),
        p90_ape_fraction=float(np.quantile(a,.9)), p95_ape_fraction=float(np.quantile(a,.95)),
        signed_percentage_bias=float(np.mean(e/y)*100), within_20_fraction=float(np.mean(a<=.2)),
        r2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)) if np.sum((y-y.mean())**2)>0 and len(y)>1 else None)

def write(name, obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def table(name, rr):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    checks={}; failures=[]
    def check(k,v):
        checks[k]=bool(v)
        if not v: failures.append(k)
    baseline=load(RUN/'closeout_v2/report_tree_preservation_baseline.json')
    diffs=[p for p,h in baseline['files_sha256'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
    check('report_unchanged_before_review',not diffs)
    manifest=load(RUN/'closeout_v2/artifact_hash_manifest.json')
    check('luna_closeout_hashes',all(sha(RUN/'closeout_v2'/p)==v['sha256'] for p,v in manifest['artifacts'].items()))
    pre=load(RUN/'pretest_v2_manifest.json')
    # Artifact pins use path + hash objects; inspect without executing code.
    pin_results=[]
    for p,v in pre['artifacts'].items():
        h=v['sha256'] if isinstance(v,dict) else v
        pin_results.append(sha(RUN/p)==h)
    check('pretest_artifact_hashes',all(pin_results))
    a=rows(RUN/'DEV_A/development_rows.jsonl'); b=rows(RUN/'DEV_B/development_rows.jsonl')
    sets={}; folds={}; by={}
    for pop,rr in [('DEV_A',a),('DEV_B',b)]:
        by[pop]={r['observation_id']:r for r in rr}; sets[pop]=set(by[pop])
        folds[pop]={r['observation_id']:r['fold_id'] for r in rows(RUN/pop/'fold_assignments.jsonl')}
        check(pop+'_unique',len(by[pop])==len(rr))
        check(pop+'_fold_id_coverage',sets[pop]==set(folds[pop]) and set(folds[pop].values())==set(range(5)))
        oldname='fold_assignments_extend_dev_a_v1.jsonl' if pop=='DEV_B' else 'fold_assignments.jsonl'
        oldfold={r['observation_id']:r['fold_id'] for r in rows(OLD/pop/oldname)}
        check(pop+'_surviving_fold_parity',all(oldfold[i]==f for i,f in folds[pop].items()))
        for k in ['source_listing_id','property_cluster_id']:
            ff={}
            for r in rr: ff.setdefault(r[k],set()).add(folds[pop][r['observation_id']])
            check(pop+'_'+k+'_fold_isolation',all(len(v)==1 for v in ff.values()))
    check('shared_fold_parity',sets['DEV_A']<sets['DEV_B'] and all(folds['DEV_A'][i]==folds['DEV_B'][i] for i in sets['DEV_A']))
    policy=list(csv.DictReader((ROOT/'reports/avm/data_cleaning_v2_design_20261014/final_policy/data_cleaning_v2_all_rows.csv').open(encoding='utf-8-sig')))
    scope=[r for r in policy if r['scope']!='SOURCE_OUTSIDE_FINAL_SCOPES']
    # Field names are pinned by CSV producer.
    action_key='proposed_action' if 'proposed_action' in policy[0] else 'final_action'
    actions=Counter(r[action_key] for r in scope)
    check('policy_scope_10216',len(scope)==10216)
    check('policy_37_hard_131_review',actions['HARD_EXCLUDE']==37 and actions['QUARANTINE_REVIEW']==131)
    keep={r['observation_id'] for r in scope if r[action_key] not in ['HARD_EXCLUDE','QUARANTINE_REVIEW']}
    test=rows(RUN/'test_scored_predictions_once_v1.jsonl')
    tids={r['observation_id'] for r in test}
    check('retained_coverage',len(keep)==10048 and keep==sets['DEV_B']|tids and not sets['DEV_B']&tids)
    check('counts',len(a)==7842 and len(b)==8819 and len(tids)==1229)
    summary=load(RUN/'grouped_cv_candidate_summary_v1.json'); candidates=summary['candidates']
    check('48_candidates_240_fits',len(candidates)==48 and summary['total_estimator_fits']==240)
    result=[]; pred={}; keys=set()
    for c in candidates:
        key=(c['population'],c['feature_width'],c['model_family'],c['config_id']); keys.add(key)
        p=RUN/c['oof_predictions_path']; rr=rows(p); ids=[r['observation_id'] for r in rr]
        check('candidate_'+p.stem,len(ids)==len(set(ids)) and set(ids)==sets[key[0]] and all(
            (r['population'],r['feature_width'],r['model_family'],r['config_id'])==key and r['fold_id']==folds[key[0]][r['observation_id']]
            and r['target_vnd']==by[key[0]][r['observation_id']]['asking_price_vnd'] for r in rr))
        m=metrics(rr); check('metrics_'+p.stem,all(np.isclose(v,c['pooled_oof_metrics'][k],rtol=1e-12,atol=1e-12) for k,v in m.items() if k!='n'))
        check('hash_'+p.stem,sha(p)==c['oof_predictions_sha256'])
        result.append(dict(population=key[0],logical_features=key[1],family=key[2],config=key[3],**m));pred[key]={r['observation_id']:r for r in rr}
    check('grid_coverage',len(keys)==48)
    selected=load(RUN/'selected_final_configs_frozen_v1.json')
    winner=selected['primary_model']; minrow=min(result,key=lambda r:r['mape_fraction'])
    check('primary_global_oof_minimum',minrow['config']==winner['config_id'] and minrow['family']==winner['model_family'] and minrow['population']==winner['population'] and minrow['logical_features']==winner['feature_width'])
    family_metrics=[]
    for family,c in selected['selected_models'].items():
        oo=metrics(list(pred[(c['population'],c['feature_width'],family,c['config_id'])].values()))
        tt=[r for r in test if r['model_family']==family]
        check('test_'+family,len(tt)==1229 and len({r['observation_id'] for r in tt})==1229)
        for typ,mm in [('OOF',oo),('HISTORICAL_REPLAY',metrics(tt))]:family_metrics.append(dict(family=family,cohort=c['population'],logical_features=c['feature_width'],config=c['config_id'],evaluation=typ,**mm))
    score=load(RUN/'test_scoring_once_manifest_v1.json')
    check('freeze_before_scoring',pre['created_at_utc']<score['created_at_utc'] and not score['post_test_tuning'])
    paired=[]; effects=[]
    for key,pp in pred.items():
        if key[0]=='DEV_A':
            qq=pred[('DEV_B',*key[1:])]
            shared=[qq[i] for i in pp]; ma=metrics(list(pp.values()));mb=metrics(shared)
            paired.append(dict(family=key[2],logical_features=key[1],config=key[3],n=len(shared),DEV_A_MAPE=ma['mape_fraction']*100,DEV_B_shared_MAPE=mb['mape_fraction']*100,delta_pp=(mb['mape_fraction']-ma['mape_fraction'])*100,DEV_B_full_MAPE=metrics(list(qq.values()))['mape_fraction']*100))
        if key[1]==34:
            mm=metrics(list(pp.values()));nn=metrics(list(pred[(key[0],52,*key[2:])].values()))
            effects.append(dict(population=key[0],family=key[2],config=key[3],delta_52_minus_34_pp=(nn['mape_fraction']-mm['mape_fraction'])*100))
    oldpred=rows(OLD/'cv_predictions_v1/DEV_A__34__ExtraTreesRegressor__extra_320_leaf3_80pct.jsonl')
    current=pred[('DEV_A',34,'ExtraTreesRegressor','extra_320_leaf3_80pct')]
    shared=[dict(r,target_vnd=current[r['observation_id']]['target_vnd']) for r in oldpred if r['observation_id'] in current]
    removed=[r for r in oldpred if r['observation_id'] not in current]
    write('same_id_and_removed.json',dict(V1_full=metrics(oldpred),V1_shared=metrics(shared),V2_shared=metrics(list(current.values())),V1_removed=metrics(removed)))
    oldtest=[r for r in rows(OLD/'test_scored_predictions_once_v1.jsonl') if r['model_family']=='ExtraTreesRegressor' and r['observation_id'] in tids]
    targets={r['observation_id']:r['target_vnd'] for r in test}
    write('same_id_test.json',metrics([dict(r,target_vnd=targets[r['observation_id']]) for r in oldtest]))
    z=np.load(RUN/'closeout_v2/shap_oof_logical_values.npz')
    zids=z['observation_ids'].tolist(); vals=z['shap_values_log_price']; base=z['expected_values_log_price']
    delta=abs(base+vals.sum(axis=1)-np.log([current[i]['prediction_vnd'] for i in zids]))
    # Saved NPZ intentionally uses float32; do not apply the in-memory float64
    # TreeSHAP tolerance to its quantized representation.
    check('shap_1000_compressed_sample_additivity',len(zids)==1000 and len(set(zids))==1000 and float(delta.max())<3e-6 and Counter(z['fold_ids'].tolist())==Counter({i:200 for i in range(5)}))
    for directory in ['fold_feature_cache_attempt_004','fold_feature_cache_devb_shared_v1']:
        man=load(RUN/directory/'feature_cache_manifest.json')
        pop=next(iter(man['families']))
        for f in man['families'][pop]['folds']:
            check(directory+str(f['fold_id'])+'_strip',f['all_outer_query_targets_removed'] and f['fit_construction']['query_targets_stripped'])
            for field in ['matrix_npz','nested_fit_audit','outer_query_audit']:
                check(directory+str(f['fold_id'])+'_'+field,sha(RUN/f[field+'_path'])==f[field+'_sha256'])
            for field in ['nested_fit_audit','outer_query_audit']:
                for rr in rows(RUN/f[field+'_path']):
                    i=rr['observation_id']; donors=rr['selected_donor_ids']
                    assert i not in donors
                    assert all(d in sets[pop] and folds[pop][d]!=f['fold_id'] for d in donors)
                    assert by[pop][i]['source_listing_id'] not in rr['selected_donor_listings']
                    assert by[pop][i]['property_cluster_id'] not in rr['selected_donor_clusters']
    table('all_48_independent_metrics.csv',result);table('four_family_authoritative_metrics.csv',family_metrics)
    table('DEV_A_DEV_B_same_ID_24_pairs.csv',paired);table('feature_34_52_24_pairs.csv',effects)
    write('independent_verification.json',dict(checks=checks,failures=failures,report_baseline_differences=diffs,actions=dict(actions),shap_additivity_max=float(delta.max()),status='PASS' if not failures else 'BLOCKER',no_model_fit=True))
    print(json.dumps(dict(status='PASS' if not failures else 'BLOCKER',failures=failures,checks=len(checks))))

if __name__=='__main__':main()
