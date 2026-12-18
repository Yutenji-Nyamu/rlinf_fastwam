"""Identify which extra jaw value changed the commands in the paired 34 rollouts."""
from pathlib import Path
import json,sys
import numpy as np
from demo_playback import compress, demos
from nested import ranks

def inspect(a):
    p,q=compress(a,2),compress(a,3)
    rows=[]
    for t in range(1,len(a),50):
        x=p[t:t+50,13]
        y=q[t:t+50,13]
        mask=x!=y
        if not mask.any():continue
        ids=ranks(a[None,t-1:t+50,13:14],min(3,len(x)))[0]
        def first(v):
            hit=np.flatnonzero(v<=.5)
            return int(hit[0]+t) if len(hit) else None
        rows.append(dict(start=t,k=ids.tolist(),opening=a[t-1+ids,13].round(5).tolist(),
            changed=int(mask.sum()),peak=round(float(abs(x-y).max()),6),cross2=first(x),cross3=first(y),demo=first(a[t:t+50,13])))
    return rows

if __name__=='__main__':
    print('JAW='+json.dumps([dict(seed=s,blocks=inspect(a)) for s,a in demos(Path(sys.argv[1]))]))
