import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq


def generate(cfg):
    rng = np.random.default_rng(cfg['seed'])
    counts = cfg['history_counts'] + [cfg['monthly_orders']] + cfg['update_counts']
    frames, offset, intercept = [], 0, None
    for (period, (start, end)), n in zip(cfg['splits'].items(), counts):
        start, end = pd.Timestamp(start, tz='UTC'), pd.Timestamp(end, tz='UTC')
        ts = start + pd.to_timedelta(np.arange(n) * ((end-start).total_seconds()/n), unit='s')
        age = rng.integers(0, 1000, n)
        amount = np.round(rng.lognormal(*cfg['generator']['amount_lognormal'], n), 2)
        if period == 'replay':
            amount[n//2:] *= cfg['generator']['replay_price_multiplier']
            amount = np.round(amount, 2)
        risk = rng.beta(*cfg['generator']['risk_beta'], n)
        pay = rng.choice(cfg['categories'], n, p=cfg['generator']['payment_probs'])
        # Snapshot of preceding-hour activity, available before the decision.
        previous = rng.poisson(cfg['generator']['previous_poisson'], n)
        recent = rng.poisson(cfg['generator']['recent_poisson'], n)
        late = rng.random(n) < cfg['generator']['late_probability']
        observed = previous + recent * (~late)
        # A rare high-risk subpopulation with frequent orders.
        special = rng.random(n) < (cfg['generator']['update_special_probability'] if period.startswith('update') else cfg['generator']['special_probability'])
        observed += special * rng.integers(3, 8, n)
        risk = np.maximum(risk, special * rng.uniform(.65, 1, n))
        signal = .35*np.log1p(amount/1000) + .65*(age<30) + .25*(pay=='wallet') + .15*observed + 1.5*risk + 1.1*observed*risk
        if intercept is None:
            intercept = float(brentq(lambda b: expit(b+signal).mean()-.005, -40, 0))
        p = expit(intercept+signal)
        y = rng.binomial(1,p)
        ids = np.arange(offset,offset+n); offset += n
        frames.append(pd.DataFrame(dict(order_id=ids,user_id=ids,period=period,event_time=ts,ingested_at=ts,as_of=ts,label_ready_at=ts+pd.Timedelta(days=cfg['label_days']),amount=amount,age=age,payment=pay,orders_1h=observed,device_risk=risk,history_base=observed-recent*(~late),history_delta=recent,history_event_at=ts-pd.Timedelta(minutes=2),history_ingested_at=ts+pd.to_timedelta(np.where(late,60,-30),unit='s'),fraud=y)))
    return pd.concat(frames,ignore_index=True), intercept
