"""Targeted frozen-model historical replay repair. No fitting or selection.

Prepares and verifies matrices, freezes target-free predictions, then reads
already exposed historical labels solely to compute corrected diagnostics.
"""
from pathlib import Path
import json,sys,hashlib,csv
from datetime import datetime,timezone
import numpy as np
import joblib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
import scripts.run_final_4model_round as runner
from scripts.run_data_v2_t00_closeout_7023_v1 import GEO_FIELDS
from avm.modeling.features.contracts import feature_contract

V2=ROOT/'reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001'
V1=ROOT/'reports/avm/data_v2/run_20261013/final_4model_round_attempt_001'
OUT=V2/'closeout_v2/sol_review/replay_geo_repair_v1'

def read(p):return [json.loads(l) for l in p.read_text(encoding='utf8').splitlines() if l]
def jread(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    p=OUT/name
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def jsonl(name,rr):
    p=OUT/name
    with p.open('x',encoding='utf8') as f:
        for r in rr:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(name,rr):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def missing(v):return v is None or isinstance(v,(float,np.floating)) and np.isnan(v)
def equal(a,b):return (missing(a) and missing(b)) or (not missing(a) and not missing(b) and a==b)
def metrics(rr):
    y=np.array([r['target_vnd'] for r in rr]);p=np.array([r['prediction_vnd'] for r in rr]);e=p-y;a=abs(e)/y
    return dict(n=len(rr),mape_fraction=float(a.mean()),mdape_fraction=float(np.median(a)),mae_vnd=float(abs(e).mean()),rmse_vnd=float(np.sqrt(np.mean(e**2))),
        p90_ape_fraction=float(np.quantile(a,.9)),p95_ape_fraction=float(np.quantile(a,.95)),signed_percentage_bias=float(np.mean(e/y)*100),
        within_20_fraction=float(np.mean(a<=.2)),r2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)))

def main():
    assert (OUT/'original_run_final_4model_round.py').is_file()
    assert not (OUT/'corrected_targetfree_predictions.jsonl').exists(),'append_only_repair_already_executed'
    before_pins={}
    for root in [V1,V2]:
        for p in list((root/'cv_predictions_v1').glob('*.jsonl'))+list((root/'full_fit_pretest_v1').glob('*.joblib'))+[root/'selected_final_configs_frozen_v1.json',root/'DEV_A/development_rows.jsonl',root/'DEV_B/development_rows.jsonl']:
            before_pins[str(p.relative_to(ROOT))]=sha(p)
    contract=feature_contract(runner.load_anchor(ROOT/runner.ANCHOR_PATH,repo_root=ROOT).payload)
    geo_indices=[contract.logical_order.index(c) for c in GEO_FIELDS]
    # Focused synthetic regression: authoritative nested values, no imputation,
    # no mutation, structural identity unchanged, label-bearing input rejected.
    q={'observation_id':'synthetic:confirmed_unit','area_m2':60.,'_geo_values':{c:0. for c in GEO_FIELDS}}
    q['_geo_values'][GEO_FIELDS[0]]=None;q[GEO_FIELDS[1]]=999.
    source=json.loads(json.dumps(q));fixed=runner._historical_replay_geo_row(q)
    assert q==source and fixed[GEO_FIELDS[0]] is None and fixed[GEO_FIELDS[1]]==0.
    assert fixed['area_m2']==q['area_m2'] and fixed['_geo_values']==q['_geo_values']
    try:runner._historical_replay_geo_row({**q,'asking_price_vnd':1.})
    except ValueError:pass
    else:raise AssertionError('label_input_not_rejected')
    predictions=[];parity=[];v1_checks=[];matrices={}
    for version,root in [('V2',V2),('V1',V1)]:
        query_path=root/'HISTORICAL_TEST/targetfree_inference_rows.jsonl' if version=='V2' else ROOT/runner.HELDOUT_ROOT/'targetfree_inference_rows.jsonl'
        qq=read(query_path)
        if version=='V1':
            prov=read(ROOT/runner.HELDOUT_ROOT/'partition_provenance.jsonl')
            testids={r['observation_id'] for r in prov if r['partition']=='test'}
            qq=[r for r in qq if r['observation_id'] in testids]
            assert len(qq)==1242
        else:assert len(qq)==1229
        assert all(not(runner.TARGET_FIELD_ALIASES&set(r)) for r in qq)
        ids=[r['observation_id'] for r in qq]
        repaired=[runner._historical_replay_geo_row(r) for r in qq]
        assert ids==[r['observation_id'] for r in repaired] and len(set(ids))==len(ids)
        assert all(all(equal(r.get(k),repaired[i].get(k)) for k in r if k not in GEO_FIELDS) for i,r in enumerate(qq))
        train=read(root/'DEV_A/development_rows.jsonl')
        runner._assert_no_identity_overlap(train,qq,version+'_historical_replay')
        old34,old52,_=runner._build_outer_query_matrices(train,qq,contract,include_profile=True,outer_fold=99,audit_path=None)
        new34,new52,construction=runner._build_outer_query_matrices(train,repaired,contract,include_profile=True,outer_fold=99,audit_path=None)
        assert construction['query_targets_stripped'] and new34.shape==(len(qq),34) and new52.shape==(len(qq),52)
        for width,old,new in [(34,old34,new34),(52,old52,new52)]:
            non=[j for j in range(width) if j not in geo_indices]
            assert all(equal(a,b) for a,b in zip(old[:,non].flat,new[:,non].flat))
        for name,j in zip(GEO_FIELDS,geo_indices):
            assert all(equal(r['_geo_values'].get(name),v) for r,v in zip(qq,new34[:,j]))
            parity.append(dict(version=version,feature=name,N=len(qq),previous_missing=sum(missing(v) for v in old34[:,j]),
                corrected_missing=sum(missing(v) for v in new34[:,j]),packet_coverage=sum(not missing(r['_geo_values'].get(name)) for r in qq),
                corrected_matrix_coverage=sum(not missing(v) for v in new34[:,j])))
        matrices[version]=(ids,new34,new52)
        model_info=jread(root/'full_fit_pretest_v1/pretest_models_and_predictions_frozen_v1.json')
        frozen={(r['model_family'],r['observation_id']):r['prediction_vnd'] for r in read(root/'full_fit_pretest_v1/test_targetfree_predictions_v1.jsonl')}
        for family,entry in model_info['selected_models'].items():
            assert entry['population']=='DEV_A'
            model_path=root/entry['pipeline_path'];assert sha(model_path)==entry['pipeline_sha256']
            model=joblib.load(model_path);width=entry['feature_width']
            previous=np.exp(np.asarray(model.predict(old34 if width==34 else old52),float))
            expected=np.array([frozen[(family,oid)] for oid in ids])
            exact=bool(np.array_equal(previous,expected));assert exact,(version,family,'old_path_replay_not_exact')
            v1_checks.append(dict(version=version,family=family,old_frozen_parity=exact,old_max_delta_vnd=float(abs(previous-expected).max()),classification='AFFECTED_AND_SUPERSEDED_GEO_MISSING'))
            corrected=np.exp(np.asarray(model.predict(new34 if width==34 else new52),float))
            assert np.isfinite(corrected).all() and (corrected>0).all()
            predictions.extend(dict(version=version,model_family=family,observation_id=oid,prediction_vnd=float(p),logical_features=width,model_sha256=sha(model_path)) for oid,p in zip(ids,corrected))
    csvwrite('geo_parity_before_after.csv',parity)
    write('matrix_verification.json',dict(status='PASS',rows_V2=1229,rows_V1=1242,features_34_and_52_verified=True,all_15_GEO_verified=True,
        non_GEO_unchanged=True,row_order_and_ids_unchanged=True,query_labels_used=False,synthetic_regression_PASS=True,
        original_runner_sha256=sha(OUT/'original_run_final_4model_round.py'),repaired_runner_sha256=sha(ROOT/'scripts/run_final_4model_round.py'),
        V1_and_V2_old_prediction_replay=v1_checks))
    # Freeze all corrected predictions BEFORE opening historical label records.
    jsonl('corrected_targetfree_predictions.jsonl',predictions)
    write('corrected_prediction_freeze.json',dict(status='FROZEN_BEFORE_LABEL_READ',created_at_utc=datetime.now(timezone.utc).isoformat(),
        predictions_sha256=sha(OUT/'corrected_targetfree_predictions.jsonl'),row_count=len(predictions),primary_selection_unchanged='ExtraTreesRegressor DEV_A/34 extra_320_leaf3_80pct',
        no_fit=True,no_tuning=True,no_label_access_in_feature_construction=True,protected_artifact_hashes=before_pins))
    # Labels have already been exposed; no fresh/future holdout is accessed.
    score_rows=[];ms=[];same=[]
    target2={r['observation_id']:r['target_vnd'] for r in read(V2/'test_scored_predictions_once_v1.jsonl')}
    target1={r['observation_id']:r['target_vnd'] for r in read(V1/'test_scored_predictions_once_v1.jsonl')}
    assert len(target2)==1229 and len(target1)==1242
    for version,targets,root in [('V2',target2,V2),('V1',target1,V1)]:
        for family in ['LightGBM','XGBoost','CatBoost','ExtraTreesRegressor']:
            rr=[dict(r,target_vnd=targets[r['observation_id']]) for r in predictions if r['version']==version and r['model_family']==family]
            score_rows.extend(rr);ms.append(dict(version=version,family=family,evaluation='CORRECTED_HISTORICAL_EXPOSED_REPLAY',**metrics(rr)))
            old=[r for r in read(root/'test_scored_predictions_once_v1.jsonl') if r['model_family']==family]
            ms.append(dict(version=version,family=family,evaluation='SUPERSEDED_GEO_MISSING_REPLAY',**metrics(old)))
            shared=[dict(r,target_vnd=target2[r['observation_id']]) for r in rr if r['observation_id'] in target2]
            assert len(shared)==1229
            same.append(dict(version=version,family=family,evaluation='CORRECTED_SAME_1229_IDS_V2_TARGETS',**metrics(shared)))
    jsonl('corrected_scored_predictions.jsonl',score_rows);csvwrite('corrected_and_superseded_metrics.csv',ms);csvwrite('same_ID_1229_corrected_metrics.csv',same)
    assert all(sha(ROOT/p)==h for p,h in before_pins.items())
    write('repair_verification.json',dict(status='PASS',created_at_utc=datetime.now(timezone.utc).isoformat(),HISTORICAL_REPLAY_GEO_BUG_CONFIRMED='YES',
        GEO_MAPPING_REPAIRED='YES',ALL_15_GEO_FEATURES_VERIFIED='YES',V1_HISTORICAL_REPLAY_AFFECTED='YES',V2_HISTORICAL_REPLAY_AFFECTED='YES',
        SAME_ID_HISTORICAL_COMPARISON_RECOMPUTED='YES',FOUR_FAMILY_CORRECTED_REPLAY='PASS',OOF_RESULTS_CHANGED='NO',MODEL_SELECTION_CHANGED='NO',
        CLEANING_V2_CHANGED='NO',POST_TEST_TUNING=False,NO_REFIT=True,protected_artifacts_verified=len(before_pins),
        predictions_sha256=sha(OUT/'corrected_targetfree_predictions.jsonl'),metrics_sha256=sha(OUT/'corrected_and_superseded_metrics.csv')))
    print('CORRECTED_HISTORICAL_REPLAY=PASS; V1_AFFECTED=YES; NO_REFIT=YES')

if __name__=='__main__':main()
