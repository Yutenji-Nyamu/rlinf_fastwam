"""Candidate descent check. Only uses a projected action block and sensors, never the real outcome."""
import numpy as np
def descent(origin,window,q,first=0):
    # window[0] is current, window[i+1] is the preview after the ith command.
    assert len(window)==len(q)+1
    lift=window[:,2]-origin[2]
    opened=origin[4]-window[:,4]>=.125
    held=(lift>.08)&opened&(window[:,12]<.5)
    before=np.maximum.accumulate(held)[:-1]
    starts=np.flatnonzero(before&(q[:,6]>.05))
    if not len(starts):return
    j=int(starts[0])
    if j+1>=len(window):return
    xy=np.max(np.abs(window[:,:2]-window[:,3:5]),axis=-1)
    # A proposal that never opens the gripper far enough is a different diagnosis.
    last=min(j+18,len(q))
    if q[j:last,6].max()<.50:return
    # Give the object's final movement a 2 cm buffer beyond the nominal 5 cm half-width.
    if xy[last]<=.07 or not held[j]:return
    reason='missed_center' if xy[j]>.05 else 'drift_after_open'
    return dict(reason=reason,route='place',first=int(first),cut=int(first+max(j-30,int(np.flatnonzero(held)[0]))),opening=int(first+j+1))
def collect(root,plans,check,horizon):
    lines=[]
    for r in plans:
        ch,st=r['channel'],r['step']
        if r['cfg']!=1:continue
        d=root/r['label']/'formal/A'
        for b in sorted(d.glob('seed-*')):
            seed=int(b.name[5:])
            with np.load(b/'executed142.npz')as x:
                p=x['object_xyz'];drawer=x['drawer_xyz'];tcp=x['left_tcp_xyz']
                w=np.c_[p,drawer,tcp,x['right_tcp_xyz'],x['grip']]
                q=x['issued14']
            # Analyze non-overlapping blocks from the executed trajectory as a proxy.
            initial=w[0].copy()
            full=np.vstack((initial,w))
            alarm=None
            for t in range(0,len(q),horizon):
                alarm=check(initial,full[t:t+horizon+1],q[t:t+horizon],t)
                if alarm:break
            if alarm:lines.append(dict(weight=st,ch=ch,seed=seed,failed=seed in r['failed'],**alarm))
    return lines
def audit(folder):
    from pathlib import Path
    import json
    folder=Path(folder)
    plans=json.loads((folder/'selected152.json').read_bytes())
    data=collect(folder/'rollouts',plans,descent,100)
    def section(include):
        rows=[r for r in plans if r['cfg']==1 and include(int(r['step']),r['channel'])]
        items=[k for k in data if include(int(k['weight']),k['ch'])]
        return dict(n=sum(r['n']for r in rows),failed=sum(len(r['failed']) for r in rows),
                    alerts=len(items),flagged_failures=sum(i['failed'] for i in items),flagged_successes=sum(not i['failed'] for i in items),details=items)
    def primary(s,c):return (int(s),c) in ((93000,6),(100000,8))
    return dict(review=section(primary),other=section(lambda s,c:not primary(s,c)))
if __name__=='__main__':
    import json,sys
    print(json.dumps(audit(sys.argv[1])))
