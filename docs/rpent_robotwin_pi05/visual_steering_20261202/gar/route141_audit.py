"""Offline prefix validation. Physics replays already matched the full sensor trace."""
from pathlib import Path
from collections import Counter
import json, sys
import numpy as np
from route140 import observations, Clock
from route141 import decide, screen, ROUTE

def read(path):
    return json.loads(Path(path).read_bytes())

def dataset(p):
    old=np.load(p/'track137.npz')
    original=json.loads(str(old['meta']))
    tcp,q0=original['0_4']['tcp'],original['0_4']['q']
    raw=np.load(p/'raw139.npz')
    for group,contacts in read(p/'contacts139.json').items():
        number,budget=group.split('_')
        q,w=observations(original[group],old[group],contacts)
        q[1:,6]=raw[group][:len(q)-1]
        yield '44-'+budget+'_'+number,q,w,original[group]['win'],contacts['max_error']
    new=np.load(p/'route141_geo.npz')
    meta=json.loads(str(new['meta']))
    for group,contacts in read(p/'route141_contacts.json').items():
        data=new[group]
        q,w=observations(dict(meta[group],tcp=tcp,q=q0),data,contacts)
        q[1:,6]=data[:len(q)-1,29]
        yield group,q,w,meta[group]['win'],contacts['max_error']

def clock(p):
    g=Path(__file__).parent
    old=np.load(p/'track137.npz')
    teachers=np.load(p/'teacher139.npz')
    labels=read(g/'label114.json')['events']
    return Clock([(old['e'+i][:len(teachers[i])].astype(float),teachers[i].astype(float),
                   labels[int(i)]['spans']) for i in sorted(teachers.files,key=int)])

def first(c,q,w):
    for t in range(0,len(w)-1,50):
        proposal=q[t+1:t+51].copy()
        # Storage adapter, no future actions or original outcome in the decision.
        # Only in screen(), use the projected physics as if supplied by a CPU copy.
        def replay(actions):
            assert np.array_equal(actions,proposal)
            return w[t+1:t+1+len(actions)].copy()
        result=decide(c,q[:t+1],w[:t+1],proposal,replay)
        yield result
        if result['route']!='continue':break

def audit(p):
    c=clock(p)
    groups={}
    tickets={}
    detail={}
    total_steps=0
    max_error=0.
    calls=0
    for key,q,w,win,error in dataset(p):
        name,case=key.split('_')
        facts=groups.setdefault(name,Counter())
        facts['trials']+=1
        facts['original_success' if win else 'original_failure']+=1
        max_error=max(max_error,error)
        total_steps+=len(q)-1
        for d in first(c,q,w):
            calls+=1
        if d['route']=='continue':
            if not win:facts['miss']+=1
            continue
        assert d['first']<=d['cut']<=d['first']+50
        facts['false_alert' if win else 'hit']+=1
        tickets[key]={k:d[k] for k in ('route','first','reason','cut')}
        detail[key]=dict(**d,original_success=bool(win))
    assert sum(c['trials'] for c in groups.values())==768
    result=dict(summary=groups,calls=calls,states=total_steps,max_error=max_error,
                events=dict(sorted(detail.items())))
    return tickets,result

if __name__=='__main__':
    p=Path(sys.argv[1])
    tickets,result=audit(p)
    (p/'route141_tickets.json').write_text(json.dumps(tickets))
    print(json.dumps(result,indent=1))
