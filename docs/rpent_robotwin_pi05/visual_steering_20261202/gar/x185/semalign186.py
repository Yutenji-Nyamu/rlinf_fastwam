"""Audit selection against the same event detector as semantic186. Training table only."""
import json
import numpy as np
from collections import Counter
from xdata import Windows, D, POOL, read, STEPS
from semguide186 import table, mask_for
from select182 import events


def audit():
    w=Windows()
    flags=w.semantic186=table(w)
    lookup=np.load(D/'lookup.npy')
    keep=np.flatnonzero(lookup[:,3]>=0)
    rows=np.empty(len(flags),np.int32)
    rows[w.starts[keep]]=keep
    loc=lookup[rows,:2]
    assert np.array_equal(w.state[rows][1:][np.diff(loc[:,0])==0],
                          w.action[:-1][np.diff(loc[:,0])==0])
    edges=np.r_[0,np.flatnonzero(np.diff(loc[:,0]))+1,len(loc)]
    task=np.r_[np.zeros(108,'i1'),[r['t']for r in read(POOL/'dense158/manifest159.json')]]
    groups=[Counter()for _ in range(5)]
    codes=np.zeros_like(flags)
    for ep,(t,lo,hi)in enumerate(zip(task,edges,edges[1:])):
        acc=groups[t]
        acc['episodes']+=1
        acc['actions']+=int(hi-lo)
        # The existing event detector consults only the jaw channels.
        # Reverse X's close axis to RT2 opening in float64 to avoid cancellation.
        q=np.zeros((hi-lo+1,14))
        q[:,[6,13]]=1.-np.vstack([w.state[rows[lo]],w.action[lo:hi]])[:,[9,19]].astype('d')
        ev=events(q,t)
        if not np.any(flags[lo:hi]):
            acc['no_priority']+=1
        for name,k,col in ev:
            h=col//7
            idx=lo+k-1
            if name in ('grasp','release'):
                assert flags[idx,h+2]==1
                acc[name]+=1
                codes[idx,h+2]=3 if name=='grasp' else 4
            elif name in ('grasp_pose','release_pose'):
                assert flags[idx,h]&1
                if name=='grasp_pose' and t in (0,2):assert flags[idx,h]==3
                acc[name]+=1
                codes[idx,h]=1 if name=='grasp_pose' else 2
    assert np.array_equal(flags[:,2:]>0,codes[:,2:]>0)
    codes[:,:2][(codes[:,:2]==0)&(flags[:,:2]>0)]=5
    assert np.array_equal(codes>0,flags>0)
    coverage=np.zeros((2,6),np.int64)
    examples=[]
    for step in np.linspace(0,STEPS-1,128,dtype=int):
        for rank in (0,1):
            ids=w.draws[step,rank::2]
            valid=w.offsets<w.length[ids,None]
            refs=w.starts[ids,None]+np.minimum(w.offsets,w.length[ids,None]-1)
            c=codes[refs]
            p=flags[refs]
            hits=[]
            for j,rate in enumerate((0.,.5)):
                mask=mask_for(w,ids,valid,rank,int(step),rate=rate)
                a=mask[:,:,[0,10,9,19]].copy()
                a[:,:,:2]&=(p[:,:,:2]!=3)|mask[:,:,[3,13]]
                hits.append(a)
                coverage[j]+=np.bincount(c[a],minlength=6)
            # First example per task where the new mask includes both the pose
            # and closure of one grasp, unlike the original mask.
            if len(examples)<5:
                for i,slot,arm in np.argwhere((c==1)&hits[1]&~hits[0]):
                    source=int(loc[refs[i,slot],0])
                    t=int(task[source])
                    if t in {e['task'] for e in examples}:continue
                    closes=np.flatnonzero((c[i,:,arm+2]==3)&hits[1][i,:,arm+2]&(w.offsets[0]>=slot))
                    if not len(closes):continue
                    close=int(closes[0])
                    if close-slot>25:continue
                    x=w.action[refs[i,slot],arm*10:arm*10+3]
                    y=w.action[refs[i,close],arm*10+9]
                    examples.append(dict(task=t,episode=source,step=int(step),rank=rank,batch_row=int(i),
                        hand=int(arm),slot=int(slot+1),close_slot=close+1,
                        xyz_m=[round(float(v),5)for v in x],pose=bool(p[i,slot,arm]==3),
                        opening=round(1-float(y),4)))
    return dict(episodes=groups,labels=['other_or_partial','grasp_pose','release_pose','close','open','bend'],
                base=coverage[0].tolist(),half=coverage[1].tolist(),examples=examples)


if __name__=='__main__':print(json.dumps(audit(),indent=2))
