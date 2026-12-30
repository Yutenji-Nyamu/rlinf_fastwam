import json, numpy as np,sys
from pathlib import Path
def collect(d):
    src=d.parents[2]/'handoff182/poolplus186/full/x186/eval/step-050000/scores'
    load=lambda p:json.loads((p/'result.json').read_bytes())
    rows=[]
    for t in range(5):
        q=src/f'core-{t}.json'
        s=str(json.loads(q.read_bytes())['rows'][0]['seed'])
        oa=src/'autonomous'/str(t)/'5'/s
        ob=d/'live_fast'/str(t)/s
        a,b=load(oa),load(ob)
        for k in ('task','text','scenes','checkpoint','limit','channel','seed','reactive'):assert a[k]==b[k],k
        def summary(z):
            return {k:v for k,v in z.items() if k in ('steps','success','stable')or k.endswith('_s')and isinstance(v,(int,float))}
        with np.load(oa/'tape.npz')as x,np.load(ob/'tape.npz')as y,np.load(ob/'fast_q_plans.npz')as q:
            first={key:float(np.max(abs(x[key][0].astype(float)-y[key][0].astype(float))))for key in ('raw','states','images','world')}
            assert len(q.files)==len(y['raw']) and all(q[key].shape==(160,14)for key in q.files)
        rows.append(dict(t=t,seed=int(s),original=summary(a),fast=summary(b),first_diff=first))
    return dict(rows=rows)
if __name__=='__main__':print(json.dumps(collect(Path(__file__).resolve().parent)))
