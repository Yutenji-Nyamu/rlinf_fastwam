"""Index the fifth intervention at the most recent observed frame, never at an invented cut image."""
import hashlib, json, sys
from pathlib import Path
import numpy as np

def read(p):
    return json.loads(p.read_bytes())

def sources(g):
    for name,root in [('1',g/'trial140/before/selection'),('10',g/'raw-selection')]:
        meta=read(root/'selected.json')
        assert meta['step']==50000
        yield name, root/'rollouts'/meta['label']/'formal/A'
    root=g/'guided-selection'
    for s in read(root/'candidates.json'):
        if s['step']==44000:
            yield '44-'+str(s['budget']),root/'rollouts'/s['label']/'formal/A'

def make(folder,event):
    t,cut=event['first'],event['cut']
    assert t<=cut<t+50 and cut+1==event['end_step'] and event['reached']
    chunk=json.loads((folder/'chunks.jsonl').read_bytes().splitlines()[t//50])
    assert chunk['start']==t
    with np.load(folder/f'input-{t:04d}.npz',allow_pickle=False) as f:
        actions=f['actions'].copy()
        obs=[f[k] for k in ['model_head','wrists','state']]
    assert actions.shape==(50,14) and all(np.isfinite(x).all() for x in obs+[actions])
    h=hashlib.sha256(chunk['instruction'].encode())
    for x in obs:
        h.update(repr((x.shape,x.dtype.str)).encode())
        h.update(x.tobytes())
    valid=np.arange(50)<=cut-t
    label=actions.copy()
    label[cut-t,6]=1.
    label[~valid]=label[cut-t]
    known=np.zeros_like(actions,dtype=bool)
    known[cut-t,6]=True
    assert np.array_equal((actions!=label)&valid[:,None],known)
    return obs,label,known,valid,dict(observation=h.hexdigest(),frame=t,slot=cut-t+1,
        old=float(actions[cut-t,6]),full=float(label[cut-t,6]),valid=int(valid.sum()),column=6,
        candidate=not event['original'],target_hash=hashlib.sha256(label[valid].tobytes()).hexdigest())

def inspect(g,events):
    paths=dict(sources(g))
    rows={}
    seen={}
    for key,e in events.items():
        if e['route']!='release':continue
        model,seed=key.split('_')
        *_,row=make(paths[model]/('seed-'+seed),e)
        seen.setdefault(row['observation'],[]).append(key)
        rows[key]=row
    # Independent *earlier cut* from the step-250 physics experiment in 80_results.
    # The online screen only fired at step 251. Keep these alternatives in one family.
    assert rows['1_223']['slot']==1
    *_,early=make(paths['1']/'seed-223',dict(first=200,cut=249,end_step=250,reached=True,original=False))
    assert early['slot']==50 and abs(early['old']-.0648234)<1e-6
    return dict(manual_alternative_for_1_223=early,rows=rows,unique=len(seen),duplicates=[v for v in seen.values() if len(v)>1],
                candidates=sum(r['candidate'] for r in rows.values()),added_to_training=0)

if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1]),read(Path(sys.argv[2]))['events'])))
