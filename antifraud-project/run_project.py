"""One-command reproduction. Run with BLAS/OMP threads fixed to one."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['NUMEXPR_NUM_THREADS']='1'
import hashlib
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn, scipy, threadpoolctl
from data.generate import generate
from src.features import matrix
from src.train import split,fit_candidates,make_bundle,evaluate,cost,policy,predict
from src.evaluate import compare
from src.service import snapshot
from src.benchmark import benchmark
from src.replay import replay,cohorts,validate_switch
from src.retrain import update_candidate,gate

ROOT=Path(__file__).resolve().parent
R=ROOT/'reports'; A=ROOT/'artifacts'

def jsonwrite(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def code_hash():
    h=hashlib.sha256()
    paths=sorted([*ROOT.glob('src/*.py'),*ROOT.glob('data/*.py'),*ROOT.glob('tests/*.py'),ROOT/'run_project.py',ROOT/'configs/base.json',ROOT/'requirements.txt'])
    for p in paths: h.update(str(p.relative_to(ROOT)).encode()+b'\0'+p.read_bytes()+b'\0')
    return h.hexdigest()

def data_hashes(df):
    all_hash=hashlib.sha256(); result={}
    for k,g in df.groupby('period',sort=False):
        h=hashlib.sha256()
        for start in range(0,len(g),10000):
            b=g.iloc[start:start+10000].to_csv(index=False,header=start==0,float_format='%.17g',lineterminator='\n').encode('utf-8'); h.update(b); all_hash.update(b)
        result[k]=h.hexdigest()
    return result,all_hash.hexdigest()

def save_bundle(bundle,meta):
    version=bundle['version']; file=A/f'{version}.joblib'; joblib.dump(bundle,file,compress=3)
    jsonwrite(A/f'{version}.manifest.json',dict(version=version,model_type=type(bundle['model']).__name__,artifact_sha256=sha(file),artifact_bytes=file.stat().st_size,schema=bundle['schema'],feature_version=bundle['feature_version'],features=['amount','age','payment','orders_1h','device_risk'],threshold=bundle['threshold'],fallback=bundle['fallback'],monthly_cap=bundle['cap'],**meta))
    loaded=joblib.load(file)
    validate_switch(loaded,bundle)
    return loaded

def main():
    R.mkdir(exist_ok=True); A.mkdir(exist_ok=True)
    cfg=json.loads((ROOT/'configs/base.json').read_text()); print('Generating data',flush=True)
    df,intercept=generate(cfg); hashes,total_hash=data_hashes(df); parts,excluded=split(df,cfg)
    meta={'code_sha256':code_hash(),'config_sha256':sha(ROOT/'configs/base.json'),'data_sha256':total_hash,'seed':cfg['seed']}
    env=dict(python=platform.python_version(),platform=platform.platform(),cpu=platform.processor(),machine=platform.machine(),logical_cpus=os.cpu_count(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__,threadpoolctl=threadpoolctl.__version__,threadpools=threadpoolctl.threadpool_info())
    try:
        env['cpu_model']=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
    except (OSError,StopIteration): pass
    jsonwrite(R/'environment.json',env)
    rows=[]
    for k,g in parts.items():
        end=pd.Timestamp(cfg['splits'][k][1],tz='UTC'); cutoff=end+pd.Timedelta(days=cfg['label_days'])
        rows.append(dict(period=k,start=cfg['splits'][k][0],end_exclusive=cfg['splits'][k][1],label_cutoff=cutoff.isoformat(),n=len(g),positive=int(g.fraud.sum()),unready_at_period_end=int((g.label_ready_at>end).sum()),excluded_at_consumption=excluded[k],sha256=hashes[k]))
    pd.DataFrame(rows).to_csv(R/'splits.csv',index=False)
    jsonwrite(R/'data_manifest.json',dict(**meta,period_hashes=hashes,total_rows=len(df),intercept=intercept,expected_train_prevalence=.005,serialization='CSV UTF-8 LF, %.17g floats, one header per period; concatenation of periods in configuration order'))
    # Freeze selection before test evaluation; training and all calibration use only declared earlier periods.
    print('Training model ladder',flush=True); start=time.perf_counter()
    models,chosen,ladder=fit_candidates(parts['train'],parts['valid_select'],cfg)
    train_s=time.perf_counter()-start; pd.DataFrame(ladder).to_csv(R/'ladder.csv',index=False)
    baseline='linear' if chosen=='boosting' else 'constant'
    v1=make_bundle(models[baseline],parts['train'],parts['valid_cal'],parts['valid_policy'],cfg,'v1')
    v2=make_bundle(models[chosen],parts['train'],parts['valid_cal'],parts['valid_policy'],cfg,'v2')
    model_meta={**meta,'train_period':'train','calibration_period':'valid_cal','policy_period':'valid_policy'}
    v1=save_bundle(v1,{**model_meta,'candidate_name':baseline}); v2=save_bundle(v2,{**model_meta,'candidate_name':chosen})
    jsonwrite(R/'selection.json',dict(chosen=chosen,stable=baseline,selection=cfg['selection'],selected_on='valid_select',threshold_fitted_on='valid_policy',calibration='isotonic on valid_cal',train_seconds=train_s,threshold_v1=v1['threshold'],threshold_v2=v2['threshold'],**meta))
    print('Final test and calibration',flush=True)
    comparison,slices,calibration=compare(v1,v2,parts['test'],cfg)
    constant=make_bundle(None,parts['train'],parts['valid_cal'],parts['valid_policy'],cfg,'constant')
    comparison['constant']=evaluate(constant,parts['test'],cfg)[0]
    comparison['no_review']=cost(parts['test'].fraud,np.zeros(len(parts['test']),bool),cfg)
    # Also compare raw vs calibrated Brier on untouched test, never tune using it.
    from sklearn.metrics import brier_score_loss
    from src.train import raw
    comparison['uncalibrated_candidate_brier']=float(brier_score_loss(parts['test'].fraud,raw(v2,matrix(parts['test']))))
    jsonwrite(R/'offline.json',comparison); pd.DataFrame(slices).to_csv(R/'slices.csv',index=False); pd.DataFrame(calibration).to_csv(R/'calibration.csv',index=False)
    # A compact artifact for actual local service and HTTP benchmark, never containing labels.
    demo=parts['test'].iloc[:max(240,cfg['benchmark_requests'])]; store={int(r.order_id):snapshot(r) for _,r in demo.iterrows()}
    requests=[dict(request_id=f'demo-{int(r.order_id)}',order_id=int(r.order_id),user_id=int(r.user_id),as_of=r.as_of.timestamp()) for _,r in demo.iterrows()]
    joblib.dump(store,A/'demo_store.joblib',compress=3); jsonwrite(A/'demo_request.json',requests[0]); jsonwrite(R/'demo_manifest.json',{'store_sha256':sha(A/'demo_store.joblib'),'n':len(store),'labels_in_store':False})
    print('Measuring local HTTP candidate, baseline and optimized paths',flush=True)
    perf,raw_times=benchmark(v2,store,requests,cfg); pd.DataFrame(perf).to_csv(R/'benchmark.csv',index=False); pd.DataFrame(raw_times).to_csv(R/'benchmark_raw.csv',index=False)
    print('Measuring stable version readiness',flush=True)
    stable_perf,stable_raw=benchmark(v1,store,requests,cfg,modes=(True,)); jsonwrite(R/'stable_benchmark.json',stable_perf[0]); pd.DataFrame(stable_raw).to_csv(R/'stable_benchmark_raw.csv',index=False)
    ready=stable_perf[0]['p95_ms']<=cfg['p95_limit_ms'] and perf[-1]['p95_ms']<=cfg['p95_limit_ms'] and not stable_perf[0]['missed_schedule'] and not perf[-1]['missed_schedule']
    if not ready: print('WARNING: measured readiness gate not passed; replay is separate simulation',flush=True)
    jsonwrite(R/'release_gate.json',{'local_readiness':ready,'stable_p95_ms':stable_perf[0]['p95_ms'],'candidate_p95_ms':perf[-1]['p95_ms'],'synthetic_replay_independent':True})
    print('Replaying monthly flow and rollback',flush=True)
    decisions,windows,events=replay(parts['replay'],v1,v2,parts['train'],cfg)
    pd.DataFrame(windows).to_csv(R/'windows.csv',index=False)
    (R/'events.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False,allow_nan=False)+'\n' for e in events),encoding='utf-8')
    # Raw per-order replay kept compressed; separate outcomes from the online log.
    decisions.drop(columns=['fraud']).to_csv(R/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.10g')
    decisions[['order_id','fraud','label_ready_at']].to_csv(R/'labels.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    as_of=pd.Timestamp(cfg['splits']['replay'][1],tz='UTC'); cohort_rows,cohort_summary=cohorts(decisions,as_of,cfg); pd.DataFrame(cohort_rows).to_csv(R/'cohorts.csv',index=False); jsonwrite(R/'cohorts_summary.json',cohort_summary)
    final_rows,final_summary=cohorts(decisions,as_of+pd.Timedelta(days=cfg['label_days']),cfg); pd.DataFrame(final_rows).to_csv(R/'cohorts_final.csv',index=False); jsonwrite(R/'cohorts_final_summary.json',final_summary)
    print('Training new candidate on matured labels',flush=True)
    updated,n=update_candidate(v2,parts,cfg); updated=save_bundle(updated,{**meta,'candidate_name':chosen,'train_period':'train + replay + update_train; labels ready before update_cal','calibration_period':'update_cal','policy_period':'update_policy','n_train':n})
    up_perf,up_raw=benchmark(updated,store,requests,cfg,modes=(True,)); pd.DataFrame(up_raw).to_csv(R/'update_benchmark_raw.csv',index=False)
    report=gate(v1,updated,parts['update_gate'],cfg,up_perf[0]); report.update(training_rows=n,benchmark=up_perf[0],evaluated_on='update_gate',active_before='v1',active_after='v1',note='Approval only permits new shadow/canary; no auto-promotion')
    jsonwrite(R/'update.json',report)
    print('Complete',flush=True)

if __name__=='__main__': main()
