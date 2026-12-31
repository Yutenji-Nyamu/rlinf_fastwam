"""Check which direct attempts were executable from the logged state and budget."""
from pathlib import Path
import sys,json,numpy as np
W=Path(__file__).resolve().parent
A=W.parents[1]/'handoff182/astra187'
sys.path[:0]=[str(A),str(W.parent/'work187')]
from trial189 import short
from flex187 import grouped
def check(tag):
    root=A/('v2/serial187/learn188-'+tag)
    rows=[]
    for key in json.loads((root/'keys.json').read_bytes()):
        d=root/key
        with np.load(d/'executed.npz')as z:states=z['states']
        r=json.loads((d/'result.json').read_bytes())
        for j,h in enumerate(r['history']):
            edits=h['asked']['edits']
            if h['asked']['decision']!='direct':continue
            i=h['start']
            lo=max(1,[700,800,700,800,500][r['t']]-i-160*h['budget']['remaining_total'])
            max_slot=max((e['slot']for e in edits),default=0)
            v=dict(scene=key,turn=j+1,minimum=lo,requested=max_slot,executed=h.get('direct',0))
            if v['executed']:cause='direct'
            elif lo>60:cause='no_short_available'
            elif max_slot<lo:cause='too_short'
            elif not edits or max_slot>60:cause='bad_slot'
            else:
                start=states[i]
                result=short(start,edits)
                origin=np.r_[start[14:20],start[6],start[20:26],start[13]]
                _,bad,_=grouped('pi',np.tile(origin,(160,1)),edits,True)
                if result is None and bad:
                    cause='ik' if all('unreachable' in str(w)for w in bad)else'constraints'
                else:cause='inspect'
            rows.append(dict(v,cause=cause))
    return rows
if __name__=='__main__':print(json.dumps({tag:check(tag)for tag in ('matrix','adjust')}))
