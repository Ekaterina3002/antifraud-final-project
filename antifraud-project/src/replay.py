"""Deterministic event simulation. Durations are declared synthetic, not benchmark measurements."""
import hashlib
import math
import numpy as np
import pandas as pd
from src.features import matrix
from src.train import predict,cost


def route(user_id,share):
    n=int.from_bytes(hashlib.sha256(str(user_id).encode()).digest()[:8],'big')
    return 'v2' if n<share*2**64 else 'v1'


def psi(ref,cur,bins=10):
    edges=np.r_[-np.inf,np.unique(np.quantile(ref,np.arange(1,bins)/bins)),np.inf]
    a=np.histogram(ref,edges)[0]+.5; b=np.histogram(cur,edges)[0]+.5
    p=a/a.sum(); q=b/b.sum()
    return float(np.sum((q-p)*np.log(q/p)))


def p95(a):
    return float(np.sort(a)[math.ceil(.95*len(a))-1]) if len(a) else None


def validate_switch(bundle,stable):
    for key in ('schema','feature_version','fallback','cap'):
        if bundle[key]!=stable[key]: raise ValueError('incompatible '+key)


def transition(active,streak,n,error_rate,latency,cfg):
    if active!='canary': return active,0,'observe_stable'
    if n<cfg['min_window']: return active,0,'insufficient_observations'
    if latency is not None and latency>cfg['p95_limit_ms']: return 'rollback',0,'latency_budget'
    streak=streak+1 if error_rate>cfg['error_limit'] else 0
    if streak>=cfg['error_streak']: return 'rollback',streak,'technical_errors'
    return active,streak,'hold_error_signal' if streak else 'hold'


def replay(df,stable,candidate,reference,cfg):
    validate_switch(candidate,stable)
    if len(df)!=cfg['monthly_orders']: raise ValueError('expected full monthly replay')
    X=matrix(df); p1=predict(stable,X); p2=predict(candidate,X)
    # Windows of 25,000 on a 200,000-order month; candidate >=1,000 per window at 5% in this run.
    chunks=np.array_split(np.arange(len(df)),8); active='shadow'; streak=0; used=0; events=[]; windows=[]; decisions=[]; alert_streak=0; drift_active=False
    def emit(**kw): events.append(kw)
    emit(event='preflight',active='v1',compatible=True,readiness='simulated ready; measured local HTTP budget checked separately',thresholds={'error_rate':cfg['error_limit'],'p95_ms':cfg['p95_limit_ms'],'degraded_rate':cfg['degraded_limit'],'min_candidate':cfg['min_window'],'error_streak':cfg['error_streak'],'psi':cfg['drift_psi']})
    for wi,idx in enumerate(chunks):
        start=df.iloc[idx[0]].as_of.isoformat()
        end_time = df.iloc[chunks[wi+1][0]].as_of if wi+1<len(chunks) else pd.Timestamp(cfg['splits']['replay'][1],tz='UTC')
        end=end_time.isoformat()
        share=cfg['canary_share'] if active=='canary' else 0.
        versions=np.array([route(u,share) for u in df.iloc[idx].user_id]); is2=versions=='v2'
        scores=np.where(is2,p2[idx],p1[idx]); threshold=np.where(is2,candidate['threshold'],stable['threshold'])
        # Explicit source contract fault (common missing input) in window 3;
        # independent candidate transport fault in windows 4 and 5.
        missing=np.zeros(len(idx),bool)
        if wi==2: missing[::16]=True
        error=np.zeros(len(idx),bool)
        if wi in (3,4): error[np.flatnonzero(is2)[::10]]=True
        degraded=missing & ~error
        latency=np.where(is2,45.,40.); latency[degraded]=60.; latency[error]=90.
        wanted=((scores>=threshold)|degraded)&~error
        chosen=np.zeros(len(idx),bool); elig=np.flatnonzero(wanted); chosen[elig[:max(0,cfg['monthly_cap']-used)]]=True; used+=int(chosen.sum())
        # Model errors cannot be counted as negative fraud outcomes; independent labels remain separate.
        d=df.iloc[idx][['order_id','user_id','as_of','label_ready_at','fraud']].copy()
        d['request_id']='req-'+d.order_id.astype(str); d['window']=wi+1; d['assigned_version']=versions; d['served_version']=versions
        d['score']=np.where(missing|error,np.nan,scores); d['review']=chosen; d['technical_error']=error; d['degraded']=degraded; d['latency_ms']=latency
        d['reason']=np.where(error,'candidate_transport_error',np.where(degraded,'missing_device_risk',np.where(wanted & ~chosen,'capacity_exhausted','model')))
        d['source']=np.where(error,'none',np.where(degraded,'fallback','model'))
        d['finished_at']=d.as_of+pd.to_timedelta(latency,unit='ms')
        if not (d.finished_at<=end_time).all(): raise RuntimeError('window has unfinished requests; extend the window or wait for completion')
        decisions.append(d)
        s=psi(reference.amount.to_numpy(),df.iloc[idx].amount.to_numpy()); previous=active
        if missing.any():
            emit(event='data_quality',window=wi+1,time=end,feature='device_risk',count=int(missing.sum()),n=len(idx),rate=float(missing.mean()),action='fallback_and_hold'); alert_streak=0
        else:
            alert_streak=alert_streak+1 if s>cfg['drift_psi'] else 0
            if alert_streak>=2 and not drift_active:
                emit(event='drift',window=wi+1,time=end,feature='amount',psi=s,consecutive=alert_streak,action='investigate; wait for mature labels'); drift_active=True
            if alert_streak==0: drift_active=False
        for version in ('all','v1','v2'):
            m=np.ones(len(idx),bool) if version=='all' else versions==version
            n=int(m.sum()); windows.append(dict(window=wi+1,start=start,end=end,version=version,assigned_share=share,n=n,actual_share=n/len(idx),errors=int(error[m].sum()),error_rate=float(error[m].mean()) if n else None,degraded=int(degraded[m].sum()),degraded_rate=float(degraded[m].mean()) if n else None,p95_ms=p95(latency[m]),reviews=int(chosen[m].sum()),price_psi=s,cumulative_reviews=used,source_fault=bool(missing.any())))
        n2=int(is2.sum()); er=float(error[is2].mean()) if n2 else None; lat=p95(latency[is2]); n1=int((~is2).sum()); stable_healthy=n1>=cfg['min_window'] and p95(latency[~is2])<=cfg['p95_limit_ms'] and float(error[~is2].mean())<=cfg['error_limit'] and float(degraded[~is2].mean())<=cfg['degraded_limit']
        if active=='shadow':
            # Candidate scores in shadow never affect decisions.
            emit(event='shadow',window=wi+1,time=end,n=len(idx),mean_absolute_score_delta=float(np.mean(abs(p1[idx]-p2[idx]))),candidate_scored=len(idx),action='observe_only')
            if stable_healthy and np.isfinite(p2[idx]).all(): active='canary'; reason='shadow_ready'
            else: reason='shadow_hold'
        elif active=='canary':
            if missing.any(): reason='shared_input_fault_hold'; streak=0
            else: active,streak,reason=transition(active,streak,n2,er,lat,cfg)
            if active=='rollback':
                validate_switch(stable,stable)
                if not stable_healthy: raise RuntimeError('stable not healthy; manual intervention required')
                emit(event='rollback',window=wi+1,time=end,from_version='v2',to_version='v1',schema=stable['schema'],feature_version=stable['feature_version'],reason=reason,policy='drain existing requests under original version; no new v2 assignments')
        else:
            reason='recovery_confirmed' if stable_healthy and not missing.any() and float(degraded.mean())<=cfg['degraded_limit'] else 'recovery_pending'
        emit(event='decision',window=wi+1,time=end,before=previous,after=active,reason=reason,n_v1=n1,n_v2=n2,canary_error_rate=er,canary_p95_ms=lat,error_streak=streak,stable_healthy=bool(stable_healthy),degraded_rate=float(degraded.mean()),price_psi=s,review_used=used,next_share=cfg['canary_share'] if active=='canary' else 0.)
    return pd.concat(decisions,ignore_index=True),windows,events


def cohorts(decisions,as_of,cfg):
    rows=[]; total=[]; ready=[]
    for day,g in decisions.groupby(decisions.as_of.dt.floor('D')):
        mature=g.label_ready_at<=as_of
        status='ready' if mature.all() else 'immature'
        row=dict(day=day.isoformat(),n=len(g),labels_ready=int(mature.sum()),coverage=float(mature.mean()),status=status,score_coverage=float(g.score.notna().mean()),used_in_cost=int(len(g) if status=='ready' else 0))
        if status=='ready':
            row.update(cost(g.fraud,g.review,cfg)); scored=g[g.score.notna()]; row['brier']=float(np.mean((scored.score-scored.fraud)**2)) if len(scored) else None; row['n_scored']=len(scored); ready.append(g)
        else: row.update(positive=None,reviews=None,tp=None,fp=None,fn=None,cost=None,brier=None,n_scored=0)
        rows.append(row)
    combined=pd.concat(ready,ignore_index=True) if ready else decisions.iloc[:0]; result=cost(combined.fraud,combined.review,cfg)
    scored=combined[combined.score.notna()]; result.update(as_of=as_of.isoformat(),n_total=len(decisions),label_coverage=len(combined)/len(decisions),n_scored=len(scored),brier=float(np.mean((scored.score-scored.fraud)**2)) if len(scored) else None)
    return rows,result
