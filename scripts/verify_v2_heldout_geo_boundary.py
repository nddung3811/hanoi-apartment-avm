"""Verify actual frozen heldout GEO handoff; no fit/predict/label access."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import joblib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
import scripts.run_final_4model_round as runner
from avm.modeling.features.contracts import feature_contract

RUN=ROOT/'reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001'
def read(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

query=read(RUN/'HISTORICAL_TEST/targetfree_inference_rows.jsonl')
train=read(RUN/'DEV_A/development_rows.jsonl')
assert len(query)==1229
assert all(not (runner.TARGET_FIELD_ALIASES&set(r)) for r in query)
prepared=runner._feature_rows(query)
fields=list(prepared[0]['_geo_values'])
counts=[]
for name in fields:
    counts.append(dict(field=name,packet_nested_nonmissing=sum(r.get('_geo_values',{}).get(name) is not None for r in query),
        packet_flat_nonmissing=sum(r.get(name) is not None for r in query),
        prepared_nonmissing=sum(r['_geo_values'].get(name) is not None for r in prepared)))
contract=feature_contract(runner.load_anchor(ROOT/runner.ANCHOR_PATH,repo_root=ROOT).payload)
x,_,detail=runner._build_outer_query_matrices(train,query,contract,include_profile=False,outer_fold=99,audit_path=None)
for row in counts:
    col=contract.logical_order.index(row['field'])
    row['actual_query_matrix_nonmissing']=int(np.isfinite(np.asarray(x[:,col],float)).sum())
bad=[r for r in counts if r['packet_nested_nonmissing']>0 and r['actual_query_matrix_nonmissing']==0]
assert len(bad)==15
frozen={ (r['model_family'],r['observation_id']):r['prediction_vnd'] for r in read(RUN/'full_fit_pretest_v1/test_targetfree_predictions_v1.jsonl')}
model_info=json.loads((RUN/'full_fit_pretest_v1/pretest_models_and_predictions_frozen_v1.json').read_text(encoding='utf8'))
replay=[]
for family,entry in model_info['selected_models'].items():
    pipeline=joblib.load(RUN/entry['pipeline_path'])
    p=np.exp(np.asarray(pipeline.predict(x),dtype=float))
    expected=np.array([frozen[(family,r['observation_id'])] for r in query])
    exact=bool(np.array_equal(p,expected))
    replay.append(dict(family=family,rows=len(p),exact_frozen_prediction_parity=exact,max_delta_vnd=float(abs(p-expected).max())))
    assert exact
receipt=dict(status='BLOCKER',issue='HELDOUT_GEO_DROPPED_BEFORE_MODEL_MATRIX',historical_test_rows=1229,
    affected_logical_GEO_fields=len(bad),fields=counts,actual_outer_query_path=detail,
    causal_code_boundary='run_final_4model_round._build_outer_query_matrices -> run_data_v2_t00_closeout_7023_v1._feature_rows',
    explanation='Frozen query packet has GEO only nested under _geo_values; _feature_rows reconstructs GEO from absent top-level keys.',
    affected_family_models=['LightGBM','XGBoost','CatBoost','ExtraTreesRegressor'],
    unchanged_or_unaffected='DEV_A/DEV_B frozen membership and OOF have flat GEO; no evidence of this handoff defect there.',
    no_pipeline_change=True,no_model_fit=True,prediction_replay_verification_only=True,no_test_scoring=True,no_test_label_read=True,
    saved_model_parity_using_defective_GEO_handoff=replay,
    pins={str(p.relative_to(ROOT)):sha(p) for p in [RUN/'HISTORICAL_TEST/targetfree_inference_rows.jsonl',ROOT/'scripts/run_final_4model_round.py',ROOT/'scripts/run_data_v2_t00_closeout_7023_v1.py',ROOT/'scripts/run_data_cleaning_v2_final_round.py']})
p=RUN/'closeout_v2/sol_review/heldout_geo_boundary_blocker.json'
p.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(status=receipt['status'],affected_fields=len(bad),N=1229,no_fit=True,replay_only=True,no_test_scoring=True)))
