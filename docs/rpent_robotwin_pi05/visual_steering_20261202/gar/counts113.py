"""How many distinct commands remain when static channels inherit their current target?"""
from pathlib import Path
import sys,json
import numpy as np
from semantic113 import proposal_order
from nested import CHANNELS,interpolate

def run(z):
    from demo_playback import demos
    from collections import Counter
    costs=[]
    counts=Counter()
    numeric=0.
    implicit=0
    for seed,actions in demos(z):
        actions=actions.astype(float)
        for t in range(1,len(actions),50):
            x=actions[t-1:t+50]
            rr=proposal_order(x,mode='edge',depth=2)
            npts,scalar,full,original=0,0,0,0
            kept=set()
            for c,sl in enumerate(CHANNELS):
                data=x[None,:,sl]
                keep=np.zeros((1,len(x)),bool)
                keep[0,[0,*rr[c]]]=True
                ref=interpolate(data,keep)
                original+=len(rr[c])
                full+=len(rr[c])*data.shape[-1]
                if (data==data[:,0:1]).all():
                    keep[0,1:]=False
                    counts[c]+=1
                out=interpolate(data,keep)
                numeric=max(numeric,float(np.abs(ref-out).max()))
                assert np.array_equal(ref.astype('f'),out.astype('f'))
                if not np.array_equal(ref,out):
                    implicit+=1
                k=int(keep.sum())-1
                npts+=k
                scalar+=k*data.shape[-1]
                kept.update(np.flatnonzero(keep[0,1:]).tolist())
            costs.append([original,npts,full,scalar,len(kept)])
    return dict(rounded_delta=numeric,changed_64_channels=implicit,windows=len(costs),total=np.sum(costs,axis=0).tolist(),constant_channels=[counts[i] for i in range(4)],
                order=['all_points','moving_points','all_scalars','moving_scalars','distinct_times'],
                cost_histogram=dict(Counter(v[3] for v in costs)))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]))))
