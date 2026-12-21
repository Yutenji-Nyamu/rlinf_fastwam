"""Run the same online entry on sensor prefixes plus CPU candidate records. No outcome at selection."""
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
from route141 import online
from route141_audit import read,clock,dataset

def collect(p):
    # Retain every tested alternative. Rejected probes are always before the final selected one.
    rows=read(p/'route141_replays.json')
    rows.update(read(p/'route141_audit.json'))
    more=read(p/'route141_settle.json')
    out={}
    for k,base in sorted(rows.items()):
        probes=[]
        if 'rejected' in base:probes.append(dict(base.pop('rejected'),axis='x'))
        probes.append(base)
        for i,candidate in enumerate(more.get(k,{}).get('probes',[])):
            probes.append(dict(candidate,tilt=i==0))
        out[k]=probes
    return out

def verify(p,probes):
    c=clock(p)
    groups={}
    results={}
    calls=0
    for key,q,w,original,error in dataset(p):
        stats=groups.setdefault(key.split('_')[0],Counter())
        stats['cases']+=1
        requests=[]
        for t in range(0,len(q)-1,50):
            calls+=1
            def replay(proposed):
                assert len(proposed)<=50
                assert np.array_equal(proposed,q[t+1:t+1+len(proposed)])
                return w[t+1:t+1+len(proposed)].copy()
            def test(ticket,axis,tilt):
                # Challenge commands are keyed only for retrieval. The controller never sees the key.
                r=probes[key][len(requests)]
                assert ticket['cut']+1==r['first_step'] and r['reason']==ticket['reason']
                assert r.get('axis',axis)==axis and r.get('tilt',False)==tilt
                assert r['error']<1e-5
                requests.append([axis,tilt])
                return {k:r[k] for k in ('stop','jam','opened','contact') if k in r}
            choice=online(c,q[:t+1],w[:t+1],q[t+1:t+51],replay,test)
            if choice['route']!='continue':break
        stats['original_success' if original else 'original_failure']+=1
        if not requests:
            if not original:stats['miss']+=1
            continue
        assert len(requests)==len(probes[key])
        result=probes[key][-1]
        stats['false_alert' if original else 'detected']+=1
        if result.get('success') and choice['route']!='review':
            stats['kept' if original else 'rescued']+=1
        results[key]=dict(**choice,probes=requests,end_step=result['steps'],
                          reached=result['success'],original=bool(original))
    assert results.keys()==probes.keys()
    return dict(summary=groups,calls=calls,events=dict(sorted(results.items())))

if __name__=='__main__':
    p=Path(sys.argv[1])
    g=Path(__file__).parent
    probes=collect(p) if '--collect' in sys.argv else read(g/'route141_probes.json')
    if '--collect' in sys.argv:
        (g/'route141_probes.json').write_text(json.dumps(probes,indent=1)+'\n')
    print(json.dumps(verify(p,probes),indent=1))
