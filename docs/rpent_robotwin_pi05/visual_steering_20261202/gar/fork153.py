"""Measure usable shared prefixes in the existing normal / lift_high teacher pairs, without adding data."""
import json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def run():
    manifest=json.loads((H/'frames152/manifest.json').read_bytes())
    rows=[]
    with np.load(H/'retimeinput151.npz')as tapes:
        for r in manifest:
            if r['style']!='lift_high':continue
            n=r['n'];original=tapes[str(r['episode'])][:n]
            with np.load(H/r['path'])as z:
                raised=z['commands'][:n]
                assert json.loads(str(z['events']))==r['events']
            assert raised.shape==original.shape==(n,14)
            a,b=r['events']['lift']
            idx=int(np.flatnonzero(np.any(raised!=original,axis=1))[0])
            shared=[t for t in r['starts'] if t<=idx and 1<=b-t<=50 and t+50<=n]
            t=max(shared)
            assert np.array_equal(raised[:t],original[:t]) and np.array_equal(raised[:,6:],original[:,6:])
            diff=np.abs(np.rad2deg(raised[t:t+50,:6]-original[t:t+50,:6]))
            markers=[r['events'][key][1] for key in ['pick','align','place','grab','close','release','lift','pull','approach','front']]
            markers.extend(r['events'][key][0]-1 for key in ['grab','close','release'])
            eligible=[s for s in markers if t<s<=t+50]
            m=np.ones(50,bool)
            for role in ('lift','across','place'):
                pos=r['events'][role][1]-1-t
                if 0<=pos<50:m[pos]=False
            rows.append(dict(seed=r['seed'],t=t,first_changed=idx+1,lift_slot=b-t,rank=eligible.index(b)+1,
               overlap=len(shared),peak_joint_at_anchor_deg=round(float(diff[b-t-1].max()),3),
               other_steps_deg=round(float(diff[m].max(axis=1).mean()),3),non_anchor_over_2=int(np.sum(diff[m].max(axis=1)>2))))
    assert len(rows)==34
    print(len(rows),sum(r['overlap']for r in rows),max(r['rank']for r in rows),rows[0],flush=True)
    (H/'fork153.json').write_text(json.dumps(rows,indent=1))
if __name__=='__main__':run()
