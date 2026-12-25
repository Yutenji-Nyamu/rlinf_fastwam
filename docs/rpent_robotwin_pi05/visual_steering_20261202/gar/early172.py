"""Compare actual closed-loop actions of the 93k checkpoint. Use selection directory as argv[1]."""
import sys, json
from pathlib import Path
import numpy as np


def evaluate(directory, step=93000):
    rows = json.loads((directory/'selected152.json').read_bytes())
    dirs = {int(r['channel']): Path(r['results']) for r in rows if r['step']==step}
    channels = [5,6,10,13]
    by = {}
    for c in channels:
        by[c] = {}
        for f in dirs[c].glob('seed-*/result.json'):
            row = json.loads(f.read_bytes())
            with np.load(f.with_name('executed142.npz')) as z:
                obj = z['object_xyz'][:50]
                tcp = z['left_tcp_xyz'][:50]
            drift = np.linalg.norm(obj[:,:2]-obj[:1,:2],axis=1)*1000
            velocity = np.linalg.norm(np.diff(tcp[:,:3],axis=0),axis=1)*1000
            by[c][int(row['seed'])] = [bool(row['native_success']),int(row['steps']),
                                       float(drift.max()), float(velocity.max())]
        assert len(by[c]) == 192 and set(by[c]) == set(by[5])
    out={}
    for c in channels:
        d=by[c]
        succ=[k for k in d if d[k][0]]
        paired=[k for k in succ if by[5][k][0]]
        out[c]=dict(success=len(succ),steps=float(np.median([d[k][1] for k in succ])),
           paired=len(paired),faster=sum(d[k][1]<by[5][k][1] for k in paired),
           median_change=float(np.median([d[k][1]-by[5][k][1]for k in paired])),
           drift_over_60mm=sum(v[2]>60 for v in d.values()),
           failed_with_drift=sum(v[2]>60 and not v[0] for v in d.values()),
           tcp_step_mm=round(float(np.median([v[3]for v in d.values()])),2))
    bad=[k for k in by[6] if by[6][k][0] and not by[13][k][0]]
    out['regressions_vs_fast1']=len(bad)
    out['over_60mm_by_channel_on_regressions']={c:sum(by[c][k][2]>60 for k in bad)for c in channels}
    out['examples']={k:{c:[round(x,2)if isinstance(x,float)else x for x in by[c][k]] for c in channels}
                    for k in sorted(set([65,340,104]).union(sorted(bad)[:3]))}
    return out


if __name__=='__main__':
    print('REPORT172',json.dumps(evaluate(Path(sys.argv[1]))))
