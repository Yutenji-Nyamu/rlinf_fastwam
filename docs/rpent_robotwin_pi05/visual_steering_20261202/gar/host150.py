"""CPU cost of one pair of 16-row gathers, read-only real banks; no GPU or loader changes."""
import concurrent.futures as cf
import json,os,time,threading
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
G=H.parent
def read(f):return json.loads(f.read_bytes())
job=Path(read(G/'finished.json')['raw']).parents[2]/'gar149a-one'
identity=read(job/'prefix125-rank-0.json')
vroot=Path('/dev/shm')/f'size-siglip-{os.getuid()}'
banks=[]
for key in ['raw','recovery','added']:
    d=vroot.parent/f'gar-kv130-{os.getuid()}'/identity[key]['prefix_key']
    spec=read(d/'identity.json')
    nv=spec['frames'];v=vroot/spec['vision']
    banks.append((np.memmap(d/'prefix.bf16','u1','r',shape=(nv,17842176)),
                  np.memmap(v/'features.bf16','u1','r',shape=(nv,3,1048576))))
assert [len(x[0])for x in banks]==[13460,5363,1257]
assert read(H/'applied150.json')['verified_after']['confirmed']==1245
def select(ix):
    return (0,ix) if ix<13460 else ((1,ix-13460) if ix<18823 else (2,ix-18823))
sync=threading.Barrier(2,timeout=60)
def run(rank):
    stage=np.empty((16,17842176),'u1')
    rows=[]
    with cf.ThreadPoolExecutor(2) as pool:
        for i in range(38):
            ids=[select(k) for k in np.random.default_rng([150,i,rank]).integers(20068,size=16)]
            src=[banks[b][0][j]for b,j in ids]
            def plain():
                for j in range(16):np.copyto(stage[j],src[j])
            def duo():list(pool.map(np.copyto,stage,src))
            def vision():
                return [np.stack([banks[b][1][j,k]for b,j in ids])for k in range(3)]
            result={}
            for method in ([plain,duo,vision]if i%2 else [vision,duo,plain]):
                sync.wait()
                start=time.perf_counter()
                y=method()
                result[method.__name__]=round(1000*(time.perf_counter()-start),4)
                if method!=vision and i in (1,8,31,37):assert all(np.array_equal(a,b)for a,b in zip(stage,src))
                del y
            if i>=6:rows.append(result)
    return rows
with cf.ThreadPoolExecutor(2)as p:
    a,b=p.map(run,[0,1])
out={}
for k in a[0]:
    v=[max(x[k],y[k])for x,y in zip(a,b)]
    out[k]={'ms':v,'mean':round(float(np.mean(v)),3),'median':round(float(np.median(v)),3),
            'p95':round(float(np.percentile(v,95)),3)}
    print(k,out[k]['mean'],out[k]['median'],out[k]['p95'])
(H/'host150.json').write_text(json.dumps(out,indent=1)+'\n')
