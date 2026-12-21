"""One-based semantic targets measured from the handoff, no failed-prefix labels."""
import json
from collections import Counter
from pathlib import Path
import numpy as np


def targets(route,commands,mode='sparse'):
    n=len(commands)
    if route=='release':
        assert n==1 and commands[-1,6]==1
        return [('full_open',1,6)]
    goals=[]
    retry=route in ('prevent','regrasp')
    if retry:
        goals.extend([('clear_open',12,6),('clear',24,0),('approach_pick',40,0),
                      ('pick',56,0),('close_start',58,6),('close',72,6),('lift',92,0),
                      ('approach_handle',144,7),('handle',157,7),('grip_start',159,13),
                      ('grip',173,13),('pull',223,7)])
    start=231 if retry else 0
    assert n-start in (33,46)
    stop=start+(32 if n-start==33 else 35)
    t=int(np.flatnonzero(commands[start:,6]>.9)[0])+start+1
    place=[('clear_lip',start+10,0),('center',start+25,0),('lower',stop,0)]
    if n-start==46:place.append(('unload',start+41,0))
    if mode=='fine':
        place.append(('carry_start',start+1,0))
        if n-start==46:place.append(('unload_start',start+36,0))
    if mode=='sparse':
        place=[e for e in place if e[0] not in ('clear_lip',)]
    if mode in ('no_unload','no_lower','no_center') and len(place)==4:
        place=[e for e in place if e[0]!=mode[3:]]
    if mode=='compact':
        # A two-step pause after pick replaces a redundant second open command.
        goals=[e for e in goals if e[0]!='close_start']
        # When descent finishes before unloading, try skipping the center transition.
        drop='lower' if len(place)==4 else 'center'
        place=[e for e in place if e[0]!=drop]
    goals.extend(place+[('full_open',t,6)])
    return sorted(goals,key=lambda x:x[1:])


def interpolate(q,commands,route,mode='sparse'):
    """Only semantic endpoints are read, plus known duration and initial state."""
    n=len(commands)
    out=np.tile(q.astype(float),(n+1,1))
    events=targets(route,commands,mode)
    if route=='release':
        out[1,6]=commands[0,6]
        return out[1:]
    for j in (0,6,7,13):
        a=0
        idx=slice(j,j+(1 if j in (6,13) else 6))
        for role,b,col in events:
            if col!=j:continue
            s={'clear':12,'lift':72,'approach_handle':92,'pull':180,
               'close':58,'grip':159,'full_open':b-1}.get(role,a)
            if j==0 and n>100 and a==92:s=231
            if j==6 and role=='full_open' and a==0:
                out[1:b,6]=0.
            u=np.arange(1,b-s+1)[:,None]/(b-s)
            if j==7:u=u*u*(3-2*u)
            dst=commands[b-1,idx]
            out[s+1:b+1,idx]=out[s,idx]+(dst-out[s,idx])*u
            out[b:,idx]=dst
            a=b
    return out[1:]


def build(folder,mode):
    from pool140_index import window,select
    rows=[]
    stats=Counter()
    for path in sorted(Path(folder).glob('*.npz')):
        x=np.load(path,allow_pickle=False)
        m=json.loads(str(x['meta']))
        job=m['job']
        if not job['keep']:continue
        cut=job['cut']
        commands=x['commands'][cut:]
        actual=x['sensors'][cut+1:,-14:].astype('f')
        n=len(commands)
        assert len(actual)==n==job['end']-cut
        row=dict(trace=m['trace'],seed=m['seed'],route=job['route'],cut=cut,span=[0,n],
                 targets=targets(job['route'],commands,mode))
        stats['rows']+=1
        stats['events']+=len(row['targets'])
        stats['starts']+=n
        stats['terminal_clamp']+=int(abs(actual[-1,6]-commands[-1,6])>.05)
        for j in range(n):
            prior=None
            stats['has_target']+=bool(select(row['targets'],j,n,4))
            for k in range(5):
                values,mask,valid=window(row,actual,j,k)
                if prior is not None:assert not (prior&~mask).any()
                assert valid.sum()==min(50,n-j) and not mask[~valid].any()
                assert np.array_equal(actual[j:j+50][mask[valid]],values[mask])
                prior=mask
                stats['windows_checked']+=1
        rows.append(row)
    assert len({r['seed'] for r in rows})==len(rows)==19
    return dict(annotations=mode,summary=stats,rows=rows)


if __name__=='__main__':
    import sys
    print(json.dumps(build(sys.argv[1],sys.argv[2]),separators=(',',':')))
