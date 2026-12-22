import numpy as np
import math

FIELDS=('amount','age','payment','orders_1h','device_risk')
CATEGORIES=('card','wallet','cash')

def history_count(base, delta, event_at, ingested_at, as_of):
    valid = (as_of-3600 <= event_at) & (event_at < as_of) & (ingested_at <= as_of)
    return base + delta * valid

def encode(row):
    if any(k not in row for k in FIELDS): raise ValueError('missing feature')
    a,b,c,d=(row[k] for k in ('amount','age','orders_1h','device_risk'))
    if any(isinstance(v,bool) or not isinstance(v,(int,float,np.number)) or not math.isfinite(v) for v in (a,b,c,d)): raise ValueError('invalid numeric feature')
    if a<0 or b<0 or c<0 or not 0<=d<=1: raise ValueError('out of range')
    if not isinstance(row['payment'],str): raise ValueError('payment must be string')
    return [math.log1p(a/1000), b, c, d, *(float(row['payment']==x) for x in CATEGORIES), float(row['payment'] not in CATEGORIES)]

def matrix(df):
    p=df.payment
    # The same time predicate used by the online path, evaluated for the entire batch.
    if {'history_base','history_delta','history_event_at','history_ingested_at','as_of'}.issubset(df.columns):
        seconds=lambda k: df[k].astype('int64').to_numpy()/1e9
        orders=history_count(df.history_base.to_numpy(),df.history_delta.to_numpy(),seconds('history_event_at'),seconds('history_ingested_at'),seconds('as_of'))
    else: orders=df.orders_1h.to_numpy()
    return np.column_stack([np.log1p(df.amount.to_numpy()/1000),df.age,orders,df.device_risk,*[(p==x).astype(float) for x in CATEGORIES],(~p.isin(CATEGORIES)).astype(float)])
