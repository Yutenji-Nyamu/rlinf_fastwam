"""Counterfactual masks only. The installed deck and model are untouched."""
import json,sys
from pathlib import Path
import numpy as np
from unittest.mock import patch
R=Path(__file__).resolve().parent
G=R.parents[1]
J=G/'handoff182/pi187/joint185'
D=G/'main187-joint-64-12'
sys.path.insert(0,str(D))
import masks187,guide182
c,n=table=(np.load(J/'catalog.npy',mmap_mode='r'),np.load(J/'lengths.npy',mmap_mode='r'))
draws=np.load(J/'draws64.npy',mmap_mode='r').reshape(-1,32)[:100000:50]
def simulate(decay):
    a=decay**np.arange(20)
    counts=np.zeros(21,int)
    must=0; example=None
    starts,labels=masks187.timing()
    with patch.object(guide182,'PROB',np.r_[.10,.90*a/a.sum()]):
        for i,block in enumerate(draws):
            for rank in (0,1):
                ids=block[rank::2]
                x=guide182.targets(table,ids,1000,rank,i*50)[:,:,[0,7,6,13]]
                counts+=np.bincount(x.sum((1,2)),minlength=21)
                valid=np.arange(160)[None,:]<n[ids,None]
                required=(c[ids]==2)&valid[...,None]
                assert not (required&~x).any()
                must+=int(required.sum())
                if example is None and i<100:
                    raw=guide182.choose(np.random.default_rng([182,1000,rank,i*50]),c[ids],valid)
                    if raw.shape!=x.shape:continue
                    for j in range(len(ids)):
                        if not (x[j].sum()==raw[j].sum()==2 and not required[j].any() and not np.array_equal(x[j],raw[j])):continue
                        def desc(u):
                            return [[int(t+1),int(k),int(c[ids[j],t,k]),int(labels[starts[ids[j]]+t,k])]for t,k in zip(*np.where(u[j]))]
                        example=dict(index=int(ids[j]),micro=i*50,rank=rank,before=desc(raw),semantic=desc(x))
                        break
    print('DRAW',json.dumps(dict(decay=decay,count=counts.tolist(),mandatory=must,example=example)))
for decay in (.74,.82,.85,.88):
    simulate(decay)
