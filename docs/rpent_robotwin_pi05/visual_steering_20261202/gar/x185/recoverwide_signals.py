"""Prefix-only alerts. Use position/hold checks only as triggers for privileged reruns, never as policy inputs."""
import numpy as np
from pathlib import Path
import sys,json
from collections import Counter
from xremedy186_signals import flags
import failuremap186 as fm

def sustained(mask,n=10):
    if len(mask)<n:return None
    j=fm.first(np.convolve(mask.astype(int),np.ones(n),mode='valid')==n)
    return j+n-1 if j is not None else None

def check(t,w,st,window=160):
    hits=flags(t,w,st)
    z=w[:,:,2]-w[0,:,2]
    if t==1:
        # Official handover_block tolerates <30 mm in both xy components at the functional points.
        # Use world centers here for screening only, only after release on the receiving side.
        opened=st[:,13]>.5
        ready=np.maximum.accumulate((~opened)&(z[:,0]>.05))
        far=np.max(np.abs(w[:,0,:2]-w[:,1,:2]),axis=1)>=.03
        j=sustained(ready&opened&far&(w[:,0,0]>=0)&(z[:,0]<.025))
        if j is not None:hits['release_xy_outside']=j
    if t==4:
        # A sustained dual lift should be followed by a check of the scanner's optical axis.
        dual=(z[:,:2]>.033).all(1)
        first=fm.first(dual)
        if first is not None and first+window<len(w)and dual[first+window]:
            hits['scan_after_dual_lift']=first+window
        # The official scanner requires both grasps. Confirm a loss of height over ten steps.
        j=sustained(np.maximum.accumulate(dual)&~dual)
        if j is not None:hits['lost_dual_lift']=j
    if t==2:
        # This conservative height alert only selects unusually long arcs for offline review.
        k=fm.first(z[:,0]>.6)
        if k is not None:hits['excessive_carry_arc']=k
    return hits

def measure(h):
    records=[];series=[]
    for t in (1,2,4):
        for p in sorted((h/'native186/scores'/str(t)/'5').glob('*/result.json')):
            s=int(p.parent.name)
            for model,d in [('x',p.parent),('pi',h/'joint/scores/180000'/str(t)/'5'/str(s))]:
                m,w,st=fm.tape(d,fm.TASKS[t],s)
                get=check(t,w,st)
                for key,v in get.items():
                    assert check(t,w[:v+1],st[:v+1])[key]==v
                    assert key not in check(t,w[:v],st[:v])
                horizons=[20,40,60,80,120,160]
                records.append(dict(t=t,seed=s,policy=model,ok=m['success'],hits=get,
                    scan=[check(t,w,st,k).get('scan_after_dual_lift')for k in horizons]))
    for p in ('x','pi'):
        for i,wait in enumerate(horizons):
            r=[r for r in records if r['t']==4 and r['policy']==p and r['scan'][i]is not None]
            series.append(dict(policy=p,wait=wait,failed=sum(not v['ok']for v in r),
                         passed=sum(v['ok']for v in r),first=[v['seed']for v in r if v['ok']]))
    # The 144 remaining pi-GAR cases for each task were not used to choose the conditions.
    extra=[]; seen={(r['t'],r['seed'])for r in records}
    for t in (1,2,4):
        for d in sorted((h/'joint/scores/180000'/str(t)/'5').glob('*/result.json')):
            s=int(d.parent.name)
            if (t,s)in seen:continue
            m,w,st=fm.tape(d.parent,fm.TASKS[t],s)
            get=check(t,w,st)
            extra.append(dict(t=t,seed=s,ok=m['success'],hits=get))
    return dict(records=records,series=series,extra=extra)
if __name__=='__main__':
    print(json.dumps(measure(Path(sys.argv[1])),separators=(',',':')))
