"""Real host gathers from A's rows. Synthetic compute interval is only for a CPU headroom test."""
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from retry_data148 import metadata
H=Path(__file__).resolve().parent
exec((H/'host150.py').read_text().split('def run(rank)')[0])
cfg=OmegaConf.load(max(job.glob('launches/*/size_ranking.yaml')))
ds=metadata(cfg)
clock=time.perf_counter
def rows(t,rank):
    ids=[select(ds.index(32*t+j*2+rank))for j in range(16)]
    return [banks[b][0][j]for b,j in ids],[banks[b][1][j]for b,j in ids]
def bench(rank):
    slips=[];stages=[np.empty((16,17842176),'u1') for _ in range(2)]
    checks=0
    with cf.ThreadPoolExecutor(2) as mem,cf.ThreadPoolExecutor(1)as prep:
        def gather(k,src,vis,method):
            a=clock()
            if method==0:
                imgs=[np.stack([v[i] for v in vis]) for i in range(3)]
            b=clock()
            target=stages[k]
            if method<2:
                for x,y in zip(target,src):np.copyto(x,y)
            else:list(mem.map(np.copyto,target,src))
            c=clock()
            return np.array([b-a,c-b,c-a])*1e3
        def check(k,src):
            nonlocal checks
            assert all(np.array_equal(a,b)for a,b in zip(stages[k],src))
            checks+=len(src)
        for i in range(28):
            src,vis=rows(6300+i,rank)
            x={}
            for method in (list(range(3))if i%2 else [2,1,0]):
                sync.wait()
                x[str(method)]=gather(i%2,src,vis,method).tolist()
                if i%6==1:check(i%2,src)
            sync.wait()
            a=clock();token=prep.submit(gather,1-i%2,src,vis,1)
            time.sleep(.25)
            b=clock();x['overlap']=token.result().tolist();x['wait']=(clock()-b)*1000
            check(1-i%2,src)
            if i>=4:slips.append(x)
    return slips,checks
with cf.ThreadPoolExecutor(2) as tp:
    (l,n),(r,m)=tp.map(bench,[0,1])
def stat(v):
    return np.percentile(v,[50,95,100]).round(4).tolist()
out=dict(checked=n+m,rows_per_rank=16,compute_mock_ms=250,steps=[6305,6328],times='ms p50 p95 max, slower rank')
for k in l[0]:
    a=np.array([x[k]for x in l]);b=np.array([x[k]for x in r])
    out[k]=stat(np.maximum(a,b)) if a.ndim==1 else [stat(y)for y in np.maximum(a,b).T]
(H/'host151.json').write_text(json.dumps(out,indent=1))
print(out)
