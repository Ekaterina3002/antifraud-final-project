import numpy as np
import pandas as pd
from src.train import evaluate,cost


def compare(base,candidate,df,cfg):
    a,pa,da=evaluate(base,df,cfg); b,pb,db=evaluate(candidate,df,cfg)
    y=df.fraud.to_numpy().astype(bool)
    def per(d): return np.where(y & ~d,cfg['fn_cost'],np.where(~y & d,cfg['fp_cost'],0))
    delta=per(da)-per(db)
    rng=np.random.default_rng(cfg['seed']); samples=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(cfg['bootstrap_repeats'])])
    slices=[]
    for name,mask in [('age<30',df.age<30),('age>=30',df.age>=30),('wallet',df.payment=='wallet'),('risk>=0.65',df.device_risk>=.65),('orders_1h>=3',df.orders_1h>=3)]:
        mask=mask.to_numpy(); z=cost(y[mask],db[mask],cfg); z['slice']=name; z['recall']=z['tp']/z['positive'] if z['positive'] else None; slices.append(z)
    calibration=[]
    for lo,hi in zip([0,.001,.005,.01,.05,.1,.3,.6],[.001,.005,.01,.05,.1,.3,.6,1.00001]):
        m=(pb>=lo)&(pb<hi)
        if m.any(): calibration.append(dict(low=lo,high=hi,n=int(m.sum()),positive=int(y[m].sum()),mean_score=float(pb[m].mean()),observed=float(y[m].mean())))
    return dict(baseline=a,candidate=b,paired_savings_rub_per_order=float(delta.mean()),ci95_rub_per_order=np.quantile(samples,[.025,.975]).tolist(),bootstrap_unit='unique synthetic user/order; fixed realized chronological decisions',bootstrap_repeats=cfg['bootstrap_repeats']),slices,calibration
