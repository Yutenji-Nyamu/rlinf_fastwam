"""Known exact waypoints. Report arm interpolation and gripper thresholds separately."""
import json,sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.interpolate import PchipInterpolator

def sample(z):
    pool=json.loads((z/'regrasp-v1/clean-pools.json').read_bytes())['raw']
    assert len(pool)==50
    results={}
    arms=[0,1,2,3,4,5,7,8,9,10,11,12]
    for i,row in enumerate(pool):
        path=Path(row['root'])/f'data/chunk-000/episode_{i:06d}.parquet'
        t=pq.read_table(path,columns=['observation.state','action'],use_threads=False)
        s,a=[np.stack(c.to_pylist())for c in t.columns]
        assert np.array_equal(s[1:],a[:-1])
        keys=np.arange(len(a)-49)[:,None]
        actual=np.concatenate((s[:len(keys),None],a[keys+np.arange(50)]),1).astype(float)
        for n in [1,2,3,5,7,10]:
            kt=np.rint(np.linspace(0,50,n+1)).astype(int)
            query=np.arange(1,51)
            knot_vals=actual[:,kt]
            pch=PchipInterpolator(kt,knot_vals,axis=1)(query)
            hi=np.searchsorted(kt,query)
            u=((query-kt[hi-1])/(kt[hi]-kt[hi-1]))[None,:,None]
            lin=knot_vals[:,hi-1]*(1-u)+knot_vals[:,hi]*u
            for name,pred in [('linear',lin),('pchip',pch)]:
                ref=actual[:,1:]
                rms=np.rad2deg(np.sqrt(np.mean((pred[:,:,arms]-ref[:,:,arms])**2,axis=(1,2))))
                missed=np.any((pred[:,:,[6,13]]<=.5)!=(ref[:,:,[6,13]]<=.5),axis=2)
                results.setdefault((n,name),[]).append(np.column_stack((rms,missed.sum(1))))
    out=[]
    for (n,name),values in results.items():
        items=np.vstack(values)
        out.append(dict(count=n,knots=np.rint(np.linspace(0,50,n+1)).astype(int)[1:].tolist(),method=name,
            windows=len(items),median_deg=float(np.median(items[:,0])),p90_deg=float(np.quantile(items[:,0],.9)),
            grip_mismatch=int((items[:,1]>0).sum()),mean_wrong_steps=float(items[:,1].mean())))
    return out
if __name__=='__main__':print(json.dumps(sample(Path(sys.argv[1]))))
