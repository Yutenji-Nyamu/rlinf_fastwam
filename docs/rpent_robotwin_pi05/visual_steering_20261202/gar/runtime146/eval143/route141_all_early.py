"""Separate candidate: issue a warning before losing physical control at a chunk boundary."""
import numpy as np
import json
from pathlib import Path


def earlier(origin,window,hold_mm=None,*,first=200):
    """window contains the current state and *one* proposed block, total 51 rows.
    Rows are 14 observed values followed by the proposed left gripper command.
    hold_mm, when present, must come from the independent CPU settling test.
    """
    r=window
    if len(r)!=51:return
    travel=origin[4]-r[:,4]
    rel=r[:,:3]-r[:,3:6]
    xy=np.max(abs(rel[:,:2]),axis=1)
    jaw=r[1:,-1]
    ready=np.flatnonzero((r[:,2]-origin[2]>.08)&(travel>=.125)&(r[:,12]<.5))
    if not len(ready):return
    def at(reason,route,cut):
        return dict(reason=reason,route=route,cut=first+int(cut),first=first)
    if travel[0]>.125 and travel[-1]<.10 and xy[-1]>.05:
        return at('earlier_reclose','reopen',ready[0])
    i=np.flatnonzero(jaw>.05)
    if not len(i):return
    start=int(i[0])
    if xy[start]<=.025 and rel[start,2]>.12 and .05<jaw[-1]<.8:
        return at('earlier_high','place',ready[0])
    if hold_mm is not None and hold_mm>50 and xy[start]<=.025 and .007<rel[start,2]<.12:
        return at('settle','release',start)


def low_slip(origin,window,ticket):
    """A slip while the object never lifted is a missed grasp, still at the table."""
    if (ticket['reason']=='slip' and np.max(window[:,2])-origin[2]<.08):
        return dict(reason='low_slip',route='regrasp',cut=ticket['first'],first=ticket['first'])


def jobs(cache,physical):
    # Respect original alerts that take priority at or before step 200.
    filter_data={}
    for k,row in physical.items():
        group,n=k.rsplit('_',1)
        a=row['alarm']
        if a:filter_data.setdefault(group,{})[n]=[a['first'],[a['reason']]]
    prior={s+'_'+n for s,d in filter_data.items() for n,(t,v) in d.items() if t<=200}
    extras=json.loads(Path(__file__).with_name('route140_hold.json').read_bytes())
    candidates={}
    for key in cache.files:
        if key in prior:continue
        a=cache[key]
        drift=extras[key]['hold'][-1][1] if key in extras else None
        t=earlier(a[0,:6],a[52:103],drift)
        if t:candidates[key]=t
    for s,d in filter_data.items():
        for n,(t,possible) in d.items():
            if 'slip' in possible:
                key=s+'_'+n
                a=cache[key]
                assert t>=150
                retake=low_slip(a[0,:6],a[t-148:t-148+51],dict(reason='slip',first=t))
                if retake:candidates[key]=retake
    return candidates


if __name__=='__main__':
    import sys
    directory=Path(sys.argv[1])
    geo=np.load(directory/'route140_geo.npz')
    physical=json.loads((directory/'route141_all.json').read_bytes())
    physical.update(json.loads((directory/'route141_all_ok.json').read_bytes()))
    candidates=jobs(geo,physical)
    (directory/'route141_all_jobs.json').write_text(json.dumps(candidates))
    print(len(candidates))
