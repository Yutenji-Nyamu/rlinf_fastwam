"""Match task instructions to demonstrated order. Read labels from executed trajectories only."""
from ordertext182 import paired,task_text
from pathlib import Path
import json,collections
import numpy as np
A=Path(__file__).resolve().parent
def load(file):return json.loads(file.read_text())
def verify():
    from select182 import trajectory
    rows=load(A/'study.json')['items']
    tasks=collections.Counter()
    groups=collections.defaultdict(list)
    for r in rows:
        x=paired(r);assert paired(x)==x
        if r.get('tag')!='order':
            assert x is r
            continue
        assert r['style']=='follow'and x['t']in(3,4)
        assert task_text(x)==task_text(r)
        assert all(x[k]==v for k,v in r.items()if k!='text')
        # Compare commanded opening and observed object motion independently.
        with np.load(trajectory(r))as z:
            q=z['q'][:,[6,13]]
            w=z['w']
        if x['t']==3:
            # First frame from which each can stays within four cm of its final position.
            far=np.linalg.norm(w[:,:2]-w[-1:,:2],axis=-1)>.04
            physical=[int(np.flatnonzero(far[:,k])[-1])+1 for k in (0,1)]
            assert w[0,0,0]<w[0,1,0]
            seq=next_crossings(q,True)
            sign=seq[1]-seq[0]
            mode='original_order' if sign>0 else 'reverse'
        else:
            # The tea box and scanner each rise 3 cm relative to their own start.
            physical=[int(np.flatnonzero(w[:,k,2]-w[0,k,2]>.03)[0])for k in (1,0)]
            params=load(A/f"normal/4/{r['i']}/meta.json")['params']
            seq=next_crossings(q,False)
            a=int(params['{a}']=='right')
            assert a==int(w[0,1,0]>0)
            assert int(params['{b}']=='right')==1-a
            if 'right arm' in x['text']:
                assert all(part in x['text']for part in (f"{params['{a}']} arm with",f"{params['{b}']} arm."))
            sign=seq[1-a]-seq[a]
            mode='tea_first' if sign>0 else 'scanner_first'
        assert sign and mode==r['mode'],(r['key'],seq,sign)
        groups[r['group']].append(dict(key=r['key'],task=r['t'],seed=r['seed'],mode=mode,frames=[int(k)for k in seq],
                gap=int(sign),object_steps=physical,match=bool((physical[1]-physical[0])*sign>0),changed=x['text']!=r['text'],prompt=x['text']))
        tasks[r['t'],x['text']!=r['text']]+=1
    assert len(groups)==65
    for name,r in groups.items():
        assert len(r)==2 and len({(x['seed'],x['prompt'])for x in r})==1 and r[0]['gap']*r[1]['gap']<0 and all(x['match']for x in r)
    out=dict(pairs=len(groups),changed=sum(k for (t,c),k in tasks.items()if c),branches=sum(tasks.values()),independent=len(rows)-sum(tasks.values()),table=groups)
    (A/'ordertext182.json').write_text(json.dumps(out,indent=1))
    print(out['pairs'],tasks,out['independent'])
def next_crossings(q,opens):
    low=q<.5
    changes=low[:-1]&~low[1:] if opens else ~low[:-1]&low[1:]
    return [int(np.flatnonzero(changes[:,k])[0])+1 for k in (0,1)]
if __name__=='__main__':verify()
