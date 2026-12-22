from sklearn.base import clone
from src.train import make_bundle,evaluate
from src.features import matrix
import pandas as pd


def update_candidate(chosen,parts,cfg):
    train=pd.concat([parts['train'],parts['replay'],parts['update_train']],ignore_index=True)
    cutoff=pd.Timestamp(cfg['splits']['update_cal'][0],tz='UTC')
    train=train[train.label_ready_at<=cutoff]
    model=clone(chosen['model']) if chosen['model'] is not None else None
    if model is not None: model.fit(matrix(train),train.fraud)
    b=make_bundle(model,train,parts['update_cal'],parts['update_policy'],cfg,'v3')
    return b, len(train)


def gate(current,candidate,gate_data,cfg,perf):
    old,*_=evaluate(current,gate_data,cfg); new,*_=evaluate(candidate,gate_data,cfg)
    checks={'cost':new['cost']<=old['cost'],'brier':new['brier']<=old['brier']+.001,'capacity':new['reviews']<=int(len(gate_data)*cfg['quota']),'latency':perf['p95_ms']<=cfg['p95_limit_ms'],'technical':perf.get('max_score_delta',0)<=1e-10,'schema':candidate['schema']==current['schema'] and candidate['feature_version']==current['feature_version']}
    return dict(current=old,candidate=new,checks=checks,approved=bool(all(checks.values())),action='eligible_for_new_shadow_canary_not_auto_promotion' if all(checks.values()) else 'keep_v1')
