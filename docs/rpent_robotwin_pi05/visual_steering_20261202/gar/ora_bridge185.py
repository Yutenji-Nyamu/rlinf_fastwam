"""Offline OraSim five-step chunk -> one GAR gripper goal. No outcomes or future frames."""
import json
from pathlib import Path
import numpy as np

def proposal(row):
    t=row['t']
    assert t==row['observed'] and int(t)==t
    state=np.asarray(row['state'],float)
    q=np.asarray(row['chunk'],float)
    assert state.shape==(14,) and q.shape==(5,14) and np.isfinite(q).all() and np.isfinite(state).all()
    out=[]
    for j in (6,13):
        # A crossing is only a suggestion. Do not change the controller or assume a full opening.
        v=q[:,j]
        hit=(v<.5) if state[j]>.75 else (v>.5) if state[j]<.25 else np.zeros(5,bool)
        if hit.any():
            i=int(np.flatnonzero(hit)[0])
            if not 0<=v[i]<=1:continue
            out.append(dict(role='review_orasim',slot=i+1,offset=j,values=[float(v[i])]))
    return out

def verify(row):
    from agent_replay185 import convert
    items=proposal(row)
    for goal in items:
        # Exercise the same one-target validator as the single-edit adapter.
        check=dict(slot_1based=goal['slot'],column_0based=goal['offset'],values=goal['values'])
        reference,y,m=convert('pear',[check])
        assert dict(reference[0],role=goal['role'])==goal
        assert m.shape==(160,14) and m.sum()==1
        i=goal['slot']-1
        c=goal['offset']
        assert m[i,c] and np.isclose(y[i,c],row['chunk'][i][c])
    return items

def audit(p):
    count=0;records=[];last=set()
    with p.open()as src:
        for line in src:
            r=json.loads(line)
            assert r['t']==count
            count+=1
            events=verify(r)
            for goal in events:
                col=goal['offset']
                if col in last:continue
                records.append(dict(observation=r['t'],start=round(r['state'][col],5),
                                prediction=[round(v[col],5)for v in r['chunk']],goal=goal))
            last={g['offset'] for g in events}
    return dict(checked=count,first_crossings=records)

if __name__=='__main__':
    import sys
    for path in sys.argv[1:]:
        print(json.dumps(audit(Path(path)),allow_nan=False))
