"""Read-only audit of matched 3.2M draws. Args GAR root and handoff root. No model forward."""
from pathlib import Path
import sys, json
import numpy as np
g,H=map(Path,sys.argv[1:])
read=lambda f:json.loads(f.read_bytes())
refs={r['name']:r for r in read(g/'review146/xlong186/follow187/exposure.json')['rows']}
sel=read(H/'pi187/mid50/result.json')['rows']
keys={v['k']:(r['name'],r['slot']-1,r['col'])for r in sel for v in refs[r['name']]['branches']}
assert len(keys)==96
klist=np.array(sorted(keys))
for d,deck,b in [(H/'joint',g/'train182-joint-32-12',32),(H/'pi187/joint185',g/'main187-joint-64-12',64)]:
    sys.path.insert(0,str(deck))
    sys.modules.pop('guide182',None)
    import guide182
    c,n=tab=tuple(np.load(d/f'{f}.npy',mmap_mode='r') for f in ('catalog','lengths'))
    if b==32:old=c[klist].copy()
    print('keys aligned',b,np.array_equal(c[klist],old),sum(c[k,t,0 if a==0 else 1]==2 for k,(nm,t,a)in keys.items()))
    ids=np.load(d/f'draws{b}.npy',mmap_mode='r').reshape(-1,32)[:100000]
    hits=np.isin(ids,klist)
    where=np.flatnonzero(hits.any(axis=1))
    samp=set(range(0,100000,50))
    counts=[]
    hist={k:[] for k in keys}
    for i in sorted(samp|set(where)):
        for rank in [0,1]:
            chunk=ids[i,rank::2]
            flags=guide182.targets(tab,chunk,1000,rank,i)[:,:,[0,7,6,13]]
            count=flags.sum((1,2))
            if i in samp:counts.extend(count)
            for j in np.flatnonzero(hits[i,rank::2]):
                k=chunk[j]
                name,t,a=keys[k]
                if flags[j,t,0 if a==0 else 1]:hist[k].append((int(i*32//b),int(count[j])))
    by={}
    for r in sel:
        a,z=[hist[v['k']] for v in refs[r['name']]['branches']]
        by[r['name']]=[len(a),len(z),sum(d==1 for u,d in a+z),len({u for u,v in a}&{u for u,v in z})]
    counts=np.array(counts)
    print('EXPOSURE',json.dumps(dict(b=b,windows=len(counts),unique=len(np.unique(ids)),hist=np.bincount(counts,minlength=21).tolist(),rows=by,draws=int(hits.sum()))))
    sys.path.pop(0)
