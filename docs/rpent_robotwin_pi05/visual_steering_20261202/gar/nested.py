"""Nested order for an existing controller proposal. Never feed future recorded states at runtime."""
import numpy as np

CHANNELS=(slice(0,6),slice(7,13),slice(6,7),slice(13,14))

def ranks(series, depth, endpoint=None):
    """B x (H+1) x D, incl. current state. First keep target, next the worst missed turn."""
    batch,n,_=series.shape
    if not 0<=depth<n: raise ValueError("depth")
    ix=np.arange(batch)
    keep=np.zeros((batch,n),bool)
    keep[:,0]=True
    order=np.zeros((batch,depth),int)
    first=n-1 if endpoint is None else int(endpoint)
    if not 1<=first<n: raise ValueError("target")
    for j in range(depth):
        if j:
            diff=series-interpolate(series,keep)
            err=(diff**2).sum(2)
            step=np.argmax(np.where(keep,-1.,err),1)
        else:
            step=first
        keep[ix,step]=True
        order[:,j]=step
    return order

def interpolate(series,keep):
    n=series.shape[1]
    t=np.arange(n)[None,:]
    left=np.maximum.accumulate(np.where(keep,t,0),axis=1)
    right=np.minimum.accumulate(np.where(keep,t,n)[:,::-1],axis=1)[:,::-1]
    right=np.where(right==n,left,right)
    w=((t-left)/np.maximum(right-left,1))[:,:,None]
    ix=np.arange(len(series))[:,None]
    return (1-w)*series[ix,left]+w*series[ix,right]

def thin(current, proposal, budgets, endpoints=(None,)*4):
    """Four independent budgets for L arm, R arm, L jaw, R jaw. 0 = unspecified."""
    a=np.asarray(proposal)
    if a.ndim!=2 or a.shape[1]!=14 or len(budgets)!=4 or len(endpoints)!=4:raise ValueError("shape")
    full=np.vstack([current,a])[None]
    mask=np.zeros_like(a,dtype=bool)
    for sl,b,end in zip(CHANNELS,budgets,endpoints):
        rows=ranks(full[:,:,sl],b,end)[0]-1
        mask[rows,sl]=True
    return np.where(mask,a,0),mask

def audit(z):
    import json
    import pyarrow.parquet as pq
    pool=json.loads((z/'regrasp-v1/clean-pools.json').read_bytes())['raw']
    assert len(pool)==50
    budgets=[1,2,3,4,5,8,12,20,50]
    results={n:[] for n in budgets}
    for i,row in enumerate(pool):
        from pathlib import Path
        path=Path(row['root'])/f'data/chunk-000/episode_{i:06d}.parquet'
        cols=pq.read_table(path,columns=['observation.state','action'],use_threads=False)
        s,a=[np.stack(c.to_pylist())for c in cols.columns]
        assert np.array_equal(s[1:],a[:-1])
        keys=np.arange(len(a)-49)[:,None]
        full=np.concatenate((s[:len(keys),None],a[keys+np.arange(50)]),1).astype(float)
        order=[ranks(full[:,:,sl],20)for sl in CHANNELS]
        prev=np.zeros_like(full,bool)
        for n in budgets:
            predicted=np.zeros_like(full)
            mask=np.zeros_like(full,bool)
            for sl,rr in zip(CHANNELS,order):
                keep=np.zeros(full.shape[:2],bool)
                keep[:,0]=True
                if n==50:keep[:]=True
                else:keep[np.arange(len(rr))[:,None],rr[:,:n]]=True
                predicted[:,:,sl]=interpolate(full[:,:,sl],keep)
                mask[:,:,sl]=keep[:,:,None]
            assert (mask|~prev).all() and np.array_equal(predicted[mask],full[mask])
            prev=mask
            err=(predicted-full)[:,1:,[0,1,2,3,4,5,7,8,9,10,11,12]]
            degrees=np.rad2deg(np.sqrt(np.mean(err**2,axis=(1,2))))
            grip=np.any((predicted[:,1:,[6,13]]<=.5)!=(full[:,1:,[6,13]]<=.5),axis=(1,2))
            results[n].append(np.column_stack([degrees,grip]))
    answer=[]
    for n,records in results.items():
        v=np.vstack(records)
        answer.append(dict(per_channel=n,windows=len(v),median_deg=float(np.median(v[:,0])),
                           p90_deg=float(np.quantile(v[:,0],.9)),grip_mismatch=int(v[:,1].sum())))
    return answer

if __name__=='__main__':
    import json,sys
    from pathlib import Path
    print(json.dumps(audit(Path(sys.argv[1]))))
