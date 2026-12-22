"""Local HTTP service and shared single-request inference contract."""
import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.features import encode, matrix, FIELDS, history_count
from src.train import predict


def snapshot(row):
    return {**{k: row[k] for k in FIELDS if k!='orders_1h'}, 'history_base':int(row['history_base']), 'history_delta':int(row['history_delta']), 'history_event_at':pd.Timestamp(row['history_event_at']).timestamp(), 'history_ingested_at':pd.Timestamp(row['history_ingested_at']).timestamp(), 'owner':int(row['user_id']), 'decision_at':pd.Timestamp(row['as_of']).timestamp(), 'available_at':pd.Timestamp(row['ingested_at']).timestamp()}


def get_features(store, order_id, as_of, user_id=None):
    r=store[order_id]
    if r['available_at']>as_of: raise TimeoutError('snapshot not arrived')
    if user_id is not None and (r['owner']!=user_id or abs(r['decision_at']-as_of)>1e-5): raise ValueError('snapshot identity/time mismatch')
    return {**{k:r[k] for k in FIELDS if k!='orders_1h'},'orders_1h':int(history_count(r['history_base'],r['history_delta'],r['history_event_at'],r['history_ingested_at'],as_of))}


class Service:
    def __init__(self,bundle,store,optimized=True,cap=None):
        if bundle['schema']!='fraud-v1' or bundle['feature_version']!='snapshot-v1': raise ValueError('incompatible artifact')
        self.bundle=bundle; self.store=store; self.optimized=optimized
        self.cap=bundle['cap'] if cap is None else cap
        self.used=0; self.lock=threading.Lock(); self.ledger={}; self.source_ok=True
    def score(self, row):
        values=encode(row)  # validation shared by both paths
        X=np.array([values]) if self.optimized else matrix(pd.DataFrame([row]))
        return float(predict(self.bundle,X)[0])
    def respond(self,request):
        if not isinstance(request,dict): raise ValueError('object expected')
        for k in ('request_id','order_id','user_id','as_of'):
            if k not in request: raise ValueError('missing '+k)
        if not isinstance(request['request_id'],str) or not request['request_id']: raise ValueError('invalid request_id')
        if type(request['order_id']) is not int or type(request['user_id']) is not int: raise ValueError('invalid id')
        if type(request['as_of']) not in (int,float) or not math.isfinite(request['as_of']): raise ValueError('invalid as_of')
        # Request ID is a retry key; do not charge capacity twice.
        with self.lock:
            if request['request_id'] in self.ledger:
                previous, response=self.ledger[request['request_id']]
                if previous!=request: raise ValueError('request_id conflict')
                return dict(response)
        reason='model'; p=None; degraded=False; degradation_reason=None
        try:
            if not self.source_ok: raise TimeoutError('feature source unavailable')
            row=get_features(self.store,request['order_id'],request['as_of'],request['user_id'])
            p=self.score(row); wanted=p>=self.bundle['threshold']
        except (KeyError, TimeoutError, ValueError) as e:
            reason='feature_unavailable_or_invalid'; degradation_reason=type(e).__name__+': '+str(e); degraded=True; wanted=True
        with self.lock:
            if request['request_id'] in self.ledger:
                previous,response=self.ledger[request['request_id']]
                if previous!=request: raise ValueError('request_id conflict')
                return dict(response)
            review=wanted and self.used<self.cap
            self.used+=int(review)
            result=dict(request_id=request['request_id'],order_id=request['order_id'],version=self.bundle['version'],feature_version=self.bundle['feature_version'],score=p,review=review,degraded=degraded,degradation_reason=degradation_reason,reason=('capacity_exhausted' if wanted and not review else reason),source=('fallback' if degraded else 'model'))
            self.ledger[request['request_id']]=(dict(request),dict(result))
        return result


def server(service,port=0):
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args): pass
        def setup(self):
            super().setup()
            import socket
            self.connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        def do_GET(self):
            if self.path=='/health': self.send_json(200,{'ready':service.source_ok,'version':service.bundle['version']})
            else: self.send_json(404,{'error':'not found'})
        def send_json(self,status,payload):
            body=json.dumps(payload,allow_nan=False).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            if self.path!='/predict': return self.send_json(404,{'error':'not found'})
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=65536: raise ValueError('invalid body length')
                body=json.loads(self.rfile.read(length)); response=service.respond(body)
                self.send_json(200,response)
            except (ValueError,TypeError) as e: self.send_json(400,{'error':str(e)})
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,default=8000); p.add_argument('--artifact',default='artifacts/v1.joblib'); p.add_argument('--store',default='artifacts/demo_store.joblib'); args=p.parse_args()
    s=server(Service(joblib.load(args.artifact),joblib.load(args.store)),args.port)
    print(f'Listening on http://127.0.0.1:{args.port}',flush=True); s.serve_forever()

if __name__=='__main__': main()
