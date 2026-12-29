"""Compare alias-matched cached prefixes with physically skippable prebuild batches."""
from pathlib import Path
import sys, json, math
import numpy as np
from cross185 import keys, read


def inspect(a,root):
    alias=keys(a,root)
    orders=[]
    draws=np.load(root/'draws64.npy',mmap_mode='r').reshape(-1)
    assert len(draws)==8000000
    for i in range(30):
        folder=root/'active'/f'64-{i}'
        meta=read(folder/'map.json')
        order=np.load(folder/'order.npy')
        slots=np.load(folder/'slots.npy')
        labels=alias[order]
        assert len(labels)==meta['slots']==len(np.unique(labels))
        ids=draws[64*meta['lo']:64*meta['hi']]
        assert slots[ids].min()>=0 and np.array_equal(labels[slots[ids]],alias[ids])
        orders.append((order,labels))
    rows=[]
    for dest,((u,x),(v,y)) in enumerate(zip(orders,orders[1:]),2):
        _,i,j=np.intersect1d(x,y,assume_unique=True,return_indices=True)
        used=np.zeros(len(y),bool)
        used[j]=True
        batches=math.ceil(len(y)/32)
        old=np.pad(used,(0,32*batches-len(y)),constant_values=True).reshape(-1,32)
        # Old slots serve the intersection, a packed subset of next slots serves misses.
        missing=np.flatnonzero(~used)
        next_keys=np.empty_like(y)
        next_keys[j]=x[i]
        next_keys[missing]=alias[v[missing]]
        assert np.array_equal(next_keys,y)
        rows.append(dict(segment=dest,total=len(y),reused=len(j),identical_ids=int(np.sum(u[i]==v[j])),
              gib=round(len(j)*(17842176+3145728+36)/2**30,3),full_hits=int(old.all(-1).sum()),
              mixed=int((old.any(-1)&~old.all(-1)).sum()),batches=batches,
              required_if_packed=math.ceil(len(missing)/32)))
    return dict(windows=len(draws),slots=sum(len(x) for x,y in orders),segments=len(orders),overlap=rows)


if __name__=='__main__':
    result=inspect(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(result))
