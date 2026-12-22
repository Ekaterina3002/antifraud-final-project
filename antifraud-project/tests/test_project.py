import json
import math
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from src.features import encode,matrix,history_count
from src.train import policy,cost,split,threshold
from src.service import Service,get_features
from src.replay import transition,route,p95,psi,validate_switch,cohorts

CFG=json.loads(Path('configs/base.json').read_text())

def bundle():
    return dict(model=None,prior=.1,calibrator=IsotonicRegression(out_of_bounds='clip').fit([0,1],[0,1]),schema='fraud-v1',feature_version='snapshot-v1',version='v1',threshold=.05,fallback='manual_review_if_capacity',cap=2)

def request(i=0): return dict(request_id=f'r{i}',order_id=i,user_id=i,as_of=10000.)

def snapshot(i=0): return dict(owner=i,decision_at=10000.,available_at=10000.,amount=100.,age=5,payment='card',device_risk=.5,history_base=2,history_delta=3,history_event_at=9900.,history_ingested_at=10001.)

class Contracts(unittest.TestCase):
    def test_point_in_time(self):
        self.assertEqual(history_count(2,3,9900,10001,10000),2)
        self.assertEqual(history_count(2,3,9900,10000,10000),5)
        self.assertEqual(history_count(2,3,10000,10000,10000),2)
        self.assertEqual(history_count(2,3,6399,6400,10000),2)
        self.assertEqual(history_count(2,3,6400,6400,10000),5)
        self.assertEqual(get_features({0:snapshot()},0,10000,0)['orders_1h'],2)
    def test_late_event_does_not_change_prediction(self):
        from sklearn.linear_model import LogisticRegression
        model=LogisticRegression().fit([[0,0,i,0,0,0,0,0] for i in range(10)],[0]*5+[1]*5)
        s=Service(dict(bundle(),model=model),{0:snapshot()}); first=s.respond(request())
        s.store[0]['history_delta']=999; second=s.respond(dict(request(),request_id='r2'))
        self.assertEqual(first['score'],second['score'])
        self.assertEqual(get_features(s.store,0,10000)['orders_1h'],2)
    def test_parity_and_unknown_category(self):
        r=get_features({0:snapshot()},0,10000); r['payment']='new'
        self.assertTrue(np.allclose(encode(r),matrix(pd.DataFrame([r]))[0])); self.assertEqual(encode(r)[-1],1.)
        a=Service(bundle(),{},False); b=Service(bundle(),{},True)
        self.assertEqual(a.score(r),b.score(r)); self.assertEqual(b.score(dict(reversed(list(r.items())))),b.score(r))
    def test_missing_fields_and_numeric(self):
        r=get_features({0:snapshot()},0,10000); del r['amount']
        with self.assertRaises(ValueError): encode(r)
        with self.assertRaises(ValueError): Service(bundle(),{}).respond({'request_id':'x'})
        r['amount']=float('nan')
        with self.assertRaises(ValueError): encode(r)
    def test_timeout_and_capacity(self):
        s=Service(bundle(),{},cap=1); s.source_ok=False
        a=s.respond(request()); b=s.respond(request(1)); self.assertTrue(a['degraded'] and a['review']); self.assertFalse(b['review']); self.assertEqual(b['reason'],'capacity_exhausted'); self.assertIn('TimeoutError',b['degradation_reason']); self.assertEqual(s.used,1)
    def test_idempotence(self):
        s=Service(bundle(),{0:snapshot()}); self.assertEqual(s.respond(request()),s.respond(request())); self.assertEqual(s.used,1)
        with self.assertRaises(ValueError): s.respond(dict(request(),user_id=12))
    def test_http_and_schema(self):
        import http.client, threading
        from src.service import server
        httpd=server(Service(bundle(),{0:snapshot()})); thread=threading.Thread(target=httpd.serve_forever,daemon=True); thread.start()
        conn=http.client.HTTPConnection('127.0.0.1',httpd.server_port,timeout=3)
        try:
            conn.request('POST','/predict',json.dumps(request()),{'Content-Type':'application/json'}); res=conn.getresponse(); self.assertEqual(res.status,200); self.assertEqual(json.loads(res.read())['version'],'v1')
            conn.request('POST','/predict','{}',{'Content-Type':'application/json'}); res=conn.getresponse(); self.assertEqual(res.status,400); res.read()
        finally:
            conn.close(); httpd.shutdown(); httpd.server_close(); thread.join()
    def test_generated_point_in_time_parity(self):
        from data.generate import generate
        from src.service import snapshot as make_snapshot
        small=dict(CFG,history_counts=[300,100,100,100,100],monthly_orders=1600,update_counts=[100,100,100,100])
        data,_=generate(small); first=data.iloc[:300]
        np.testing.assert_array_equal(matrix(first)[:,2],first.orders_1h)
        for _,r in first.iloc[::15].iterrows():
            row=get_features({int(r.order_id):make_snapshot(r)},int(r.order_id),r.as_of.timestamp(),int(r.user_id))
            self.assertTrue(np.allclose(encode(row),matrix(first[first.order_id==r.order_id])[0]))
        again,_=generate(small); pd.testing.assert_frame_equal(data,again)
    def test_replay_integration(self):
        from data.generate import generate
        from src.replay import replay
        small=dict(CFG,history_counts=[300,100,100,100,100],monthly_orders=16000,monthly_cap=240,update_counts=[100,100,100,100],min_window=30)
        data,_=generate(small); b=bundle(); v1=dict(b,cap=240); v2=dict(v1,version='v2')
        rows,windows,events=replay(data[data.period=='replay'],v1,v2,data[data.period=='train'],small)
        self.assertTrue(rows.request_id.is_unique and rows.order_id.is_unique)
        for w in windows:
            if w['version']=='all': self.assertTrue((rows[rows.window==w['window']].finished_at<=pd.Timestamp(w['end'])).all())
        self.assertTrue((rows.assigned_version==rows.served_version).all())
        self.assertTrue(rows[rows.window==3].degraded.any()); self.assertTrue(any(e.get('reason')=='shared_input_fault_hold' for e in events))
        self.assertTrue(any(e['event']=='rollback' for e in events)); self.assertTrue((rows[rows.window>5].assigned_version=='v1').all())
        self.assertLessEqual(rows.review.sum(),240); self.assertTrue(any(e.get('reason')=='recovery_confirmed' for e in events))
    def test_quota_order(self):
        self.assertEqual(policy([.4,.9,.8],.3,1).tolist(),[True,False,False]); self.assertEqual(cost([1,0],[False,True],CFG)['cost'],8150)
    def test_route_stability(self):
        self.assertTrue(all(route(i,0)=='v1' and route(i,1)=='v2' for i in range(100)))
        self.assertTrue(all(route(i,.05)!='v2' or route(i,.25)=='v2' for i in range(1000)))
    def test_rollback_two_windows_and_small(self):
        a,streak,_=transition('canary',0,1000,.02,40,CFG); self.assertEqual((a,streak),('canary',1))
        self.assertEqual(transition(a,streak,1000,.02,40,CFG)[0],'rollback'); self.assertEqual(transition('canary',1,20,.8,150,CFG),('canary',0,'insufficient_observations'))
        self.assertEqual(transition('canary',0,1000,0,101,CFG)[0],'rollback')
    def test_compatibility(self):
        validate_switch(bundle(),bundle())
        with self.assertRaises(ValueError): validate_switch(dict(bundle(),feature_version='bad'),bundle())
    def test_nearest_rank_and_psi(self):
        self.assertEqual(p95(np.r_[np.full(95,40),np.full(5,150)]),40)
        self.assertIsNone(p95(np.array([]))); self.assertAlmostEqual(psi(np.arange(100),np.arange(100)),0); self.assertGreater(psi(np.arange(100),np.arange(100)+200),.1)
    def test_maturity(self):
        t=pd.Timestamp('2026-01-01',tz='UTC'); df=pd.DataFrame({'as_of':[t,t+pd.Timedelta(hours=1)],'label_ready_at':[t+pd.Timedelta(days=7),t+pd.Timedelta(days=7,hours=1)],'fraud':[1,0],'review':[True,False],'score':[.8,.1]})
        _,a=cohorts(df,t+pd.Timedelta(days=7),CFG); self.assertEqual(a['n'],0)
        _,b=cohorts(df,t+pd.Timedelta(days=7,hours=1),CFG); self.assertEqual(b['n'],2); self.assertAlmostEqual(b['brier'],.025)

if __name__=='__main__': unittest.main()
