"""Construct a candidate from the 2,799 training trajectories only. No reads from the benchmark."""
import json,hashlib
from pathlib import Path
import numpy as np
from xdata import D
from guideplan186 import compare
here=Path(__file__).resolve().parent
dest=here.parent.parent/'handoff182/x186/guide-study'
def make():
    lookup=np.load(D/'lookup.npy')
    actions=np.load(D/'actions.npy')
    n=len(actions)
    assert n==617684 and actions.shape[1]==20
    edges=np.full(2799,n)
    keep=(lookup[:,0]>=0)&(lookup[:,3]>=0)
    np.minimum.at(edges,lookup[keep,0],lookup[keep,3])
    assert edges[0]==0 and np.all(np.diff(edges)>0)
    p=np.zeros((n,4),np.uint8)
    for lo,hi in zip(edges,np.r_[edges[1:],n]):
        for a,arm in enumerate((0,10)):
            xyz=actions[lo:hi,arm:arm+3]
            g=actions[lo:hi,arm+9]
            hits=np.flatnonzero(abs(np.diff(g))>.002)+1
            if not len(hits):continue
            times={0,len(g)-1}
            for span in np.split(hits,np.where(np.diff(hits)>1)[0]+1):
                l,r=int(span[0]-1),int(span[-1])
                if abs(g[r]-g[l])<=.18:continue
                # Completion of an open/close operation is a jaw label, not a second arm pose.
                p[lo+r,2+a]=1
                times.update((l,r))
                if l>17:times.add(l-17)
                if g[r]>g[l] and r+15<len(g):times.add(r+15)
                if g[r]>g[l]:p[lo+l,a]=3
            if len(times)<=2:continue
            seq=sorted(times)
            for l,r in zip(seq,seq[1:]):
                if r-l<24:continue
                delta=np.linalg.norm(xyz[l:r+1]-np.linspace(xyz[l],xyz[r],r-l+1),axis=1)
                if delta.max()>.010:
                    p[lo+l+int(delta.argmax()),a]|=1
    return p
if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    p=make()
    path=dest/'candidate.npy'
    np.save(path,p)
    stats=compare(128,path)
    stats['priority_table']=dict(sha256=hashlib.sha256(p.tobytes()).hexdigest(),
         xyz=int((p[:,:2]==1).sum()),full=int((p[:,:2]==3).sum()),jaw=int((p[:,2:]>0).sum()))
    print(json.dumps(stats),flush=True)
