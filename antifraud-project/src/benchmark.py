import http.client
import json
import platform
import threading
import time
import tracemalloc
import pickle
import numpy as np
from src.service import Service,server


def quantiles(a):
    return {'p50_ms':float(np.median(a)),'p95_ms':float(np.quantile(a,.95,method='higher')),'max_ms':float(max(a))}


def benchmark(bundle,store,requests,cfg,modes=(False,True)):
    raw=[]; summary=[]; reference=None
    for optimized in modes:
        service=Service(bundle,store,optimized,cap=10**9)
        httpd=server(service); thread=threading.Thread(target=httpd.serve_forever,daemon=True); thread.start()
        conn=http.client.HTTPConnection('127.0.0.1',httpd.server_port,timeout=5)
        def send(req):
            conn.request('POST','/predict',json.dumps(req),{'Content-Type':'application/json'}); res=conn.getresponse(); body=json.loads(res.read()); assert res.status==200,body; return body
        try:
            for i,r in enumerate(requests[:20]): send(dict(r,request_id=f'warm-{i}'))
            scores=[]; times=[]; elapsed=[]; missed=0
            for rep in range(cfg['benchmark_repeats']):
                start=time.perf_counter()
                for i,r in enumerate(requests[:cfg['benchmark_requests']]):
                    scheduled=start+i/cfg['peak_rps']; delay=scheduled-time.perf_counter()
                    if delay>0: time.sleep(delay)
                    elif i and delay < -1/cfg['peak_rps']: missed+=1
                    t=time.perf_counter_ns(); res=send(dict(r,request_id=f'bench-{rep}-{i}')); ms=(time.perf_counter_ns()-t)/1e6
                    times.append(ms); scores.append(res['score']); raw.append(dict(optimized=optimized,repeat=rep,index=i,latency_ms=ms,score=res['score'],review=res['review']))
                elapsed.append(time.perf_counter()-start)
            if reference is None: reference=np.array(scores)
            difference=float(np.max(np.abs(reference-np.array(scores))))
            # Separate allocation measurement (not RSS, no latency timing under tracer).
            local=Service(bundle,store,optimized,cap=10**9)
            tracemalloc.start()
            for i,r in enumerate(requests[:20]): local.respond(dict(r,request_id=f'memory-{i}'))
            _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
            summary.append(dict(optimized=optimized,n=len(times),**quantiles(times),actual_rps=len(times)/sum(elapsed),scheduled_rps=cfg['peak_rps'],missed_schedule=missed,model_bytes=len(pickle.dumps(bundle,protocol=5)),python_peak_bytes_20_requests=peak,max_score_delta=difference))
        finally:
            conn.close(); httpd.shutdown(); httpd.server_close(); thread.join()
    return summary,raw
