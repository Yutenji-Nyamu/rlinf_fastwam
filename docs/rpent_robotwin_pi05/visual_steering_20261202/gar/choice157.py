"""Build and sample a small independent example set. The live GAR loader stays unchanged."""
from switch155 import M,read,write
from routes157 import A,F,run
import numpy as np
from collections import Counter
import hashlib,time
def candidates(row,mid):
    raw=F/(row['source']+'-rgb.npy')
    frames=np.load(raw,mmap_mode='r')
    suffix='-mid' if mid else ''
    with np.load(A/(row['key']+suffix+'.npz')) as z:
        paths=[z[str(a)] for a in row['options']]
    views=[]
    for v in row['views']:
        s=v['start'];n=v['n'];k=v['mask'][0];j=row['col']
        im=frames[v['frame']]
        assert hashlib.sha256(im.tobytes()).hexdigest()==v['frame_sha']
        assert 0<=k<n<=50 and np.array_equal(paths[0][:s+1],paths[-1][:s+1])
        windows=[q[np.minimum(np.arange(1,51),n)+s]for q in paths]
        assert all(w.shape==(50,14) for w in windows)
        assert all(np.array_equal(q[s],paths[0][s]) for q in paths)
        priority=np.full((50,14),5,np.uint8)
        for z,h in enumerate(v['mask']):priority[h,j:j+6]=0 if z==0 else z+1
        for count in range(5):
            mask=priority<=count
            assert mask[k,j:j+6].all() and not mask[n:].any()
        degree=min(float(np.rad2deg(abs(u[k,j:j+6]-w[k,j:j+6])).max()) for u,w in zip(windows,windows[1:]))
        assert degree>=.999, (row['key'],s,degree)
        views.append((s,degree))
    return views
def project(mid):
    name='mid'if mid else 'ends'
    rows=read(A/(name+'.json'))
    uses=read(A/'visits.json')
    counts=Counter(); q=Counter(); group=Counter(); low=360.
    for row in rows:
        views=candidates(row,mid)
        low=min(low,min(x[1]for x in views))
        for absolute in uses[row['key']]:
            # Independent of zero-point requests, and stable under resume.
            rng=np.random.default_rng([157,absolute])
            ix=int(rng.integers(len(views)))
            route=row['options'][int(rng.integers(len(row['options'])))]
            counts[row['key'],ix,route]+=1
            q[str(route)]+=1
            group[row['stage']]+=1
    n=sum(len(r['options'])*len(r['views'])for r in rows)
    assert sum(counts.values())==66124 and n==len(counts)
    result=dict(middle=mid,pairs=len(rows),available=n,seen=len(counts),median_repeats=float(np.median(list(counts.values()))),
        min_repeats=min(counts.values()),max_repeats=max(counts.values()),cases=group,routes=q,
        min_gap=round(low,4),raw_inputs=sum(len(r['views']) for r in rows))
    write(M/f'choice-{name}157.json',result)
    print(result,flush=True)
if __name__=='__main__':
    for p in [A/'visits.json',M/'interval157.json']:
        for _ in range(1200):
            if p.exists():break
            time.sleep(2)
        else:raise TimeoutError(p.name)
        if p.name=='visits.json':project(False)
        else:run(True);project(True)
