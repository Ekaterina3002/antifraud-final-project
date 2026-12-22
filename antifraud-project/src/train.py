import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score,brier_score_loss,log_loss
from src.features import matrix


def split(df,cfg):
    import pandas as pd
    parts={}; excluded={}
    for key,(start,end) in cfg['splits'].items():
        rows=df[df.period==key]
        # For model selection use labels available before the next stage that consumes them.
        # Each partition is consumed after its own 7-day closure, not at event end.
        cutoff=pd.Timestamp(end,tz='UTC')+pd.Timedelta(days=cfg['label_days'])
        ok=rows.label_ready_at<=cutoff
        parts[key]=rows[ok].copy(); excluded[key]=int((~ok).sum())
    return parts,excluded

def cost(y,chosen,cfg):
    y=np.asarray(y,dtype=bool); chosen=np.asarray(chosen,dtype=bool)
    tp=int((y&chosen).sum()); fp=int((~y&chosen).sum()); fn=int((y&~chosen).sum())
    return dict(n=len(y),positive=int(y.sum()),reviews=int(chosen.sum()),tp=tp,fp=fp,fn=fn,cost=fn*cfg['fn_cost']+fp*cfg['fp_cost'])

def policy(scores,threshold,cap):
    eligible=np.asarray(scores)>=threshold
    ids=np.flatnonzero(eligible)[:cap]; out=np.zeros(len(scores),bool); out[ids]=True
    return out

def threshold(scores,y,cfg):
    cap=int(len(y)*cfg['quota']); scores=np.asarray(scores)
    candidates=np.r_[np.nextafter(1.,2.),np.unique(np.quantile(scores,np.linspace(.95,1,201))),0.]
    return float(min(candidates,key=lambda t:(cost(y,policy(scores,t,cap),cfg)['cost'],-t)))

def fit_candidates(train,valid,cfg):
    X=matrix(train); y=train.fraud.to_numpy(); V=matrix(valid); vy=valid.fraud.to_numpy()
    models={'constant':None,'linear':make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,random_state=cfg['seed'])),'boosting':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=2,random_state=cfg['seed'])}
    results=[]
    for name,m in models.items():
        if m is not None: m.fit(X,y)
        p=np.full(len(vy),y.mean()) if m is None else m.predict_proba(V)[:,1]
        t=threshold(p,vy,cfg); r=cost(vy,policy(p,t,int(len(vy)*cfg['quota'])),cfg)
        results.append(dict(model=name,ap=float(average_precision_score(vy,p)),threshold=t,**r))
    best=min(results,key=lambda r:(r['cost'],list(models).index(r['model'])))['model']
    return models,best,results

def raw(bundle,X):
    return np.full(len(X),bundle['prior']) if bundle['model'] is None else bundle['model'].predict_proba(X)[:,1]

def predict(bundle,X):
    return bundle['calibrator'].predict(raw(bundle,X))

def make_bundle(model,train,cal,pol,cfg,version):
    b={'model':model,'prior':float(train.fraud.mean()),'version':version,'schema':'fraud-v1','feature_version':'snapshot-v1','fallback':'manual_review_if_capacity','cap':cfg['monthly_cap']}
    b['calibrator']=IsotonicRegression(out_of_bounds='clip').fit(raw(b,matrix(cal)),cal.fraud)
    b['threshold']=threshold(predict(b,matrix(pol)),pol.fraud,cfg)
    return b

def evaluate(b,df,cfg):
    p=predict(b,matrix(df)); y=df.fraud.to_numpy(); selected=policy(p,b['threshold'],int(len(y)*cfg['quota']))
    return dict(**cost(y,selected,cfg),ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1]))),p,selected
