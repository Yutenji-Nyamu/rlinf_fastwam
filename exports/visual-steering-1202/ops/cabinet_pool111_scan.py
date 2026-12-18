"""Search for logged right-hand missed pulls without assuming seed IDs."""
from pathlib import Path
import json, hashlib
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def first(h):
    # Both grippers closed. The right hand has already retracted 5 cm, but drawer travel <2.5 cm.
    close=np.flatnonzero(h[:,14]<.1)
    if not len(close):return None
    i=close[0]
    hits=np.flatnonzero((np.arange(len(h))>i)&(h[i,11]-h[:,11]>.05)&(h[0,5]-h[:,5]<.025)&(h[:,13]<.5)&(h[:,14]<.5))
    return int(hits[0])+1 if len(hits) else None


def scan(ev):
    rows=[]
    for d in sorted(ev.glob('cabinet-*-cabinet-train-origin192-v1')):
        n=win=0
        hits=[]
        for file in sorted((d/'formal/A').glob('seed-*/result.json')):
            p=file.parent
            if not (p/'scorer.npz').exists():continue
            with np.load(p/'scorer.npz') as f:
                if 'step_xyz_tcp_grip_qpos' not in f.files:continue
                h=f['step_xyz_tcp_grip_qpos']
            r=read(file)
            n+=1
            win+=int(r['native_success'])
            t=first(h)
            if not t:continue
            contacts=p/'slot-events.json'
            c=read(contacts).get('contacts',[]) if contacts.is_file() else []
            bits=c[t-1] if len(c)>=t else None
            hits.append(dict(seed=r['seed'],won=bool(r['native_success']),cut=t,contacts=bits,history=hashlib.sha256(h[:t].tobytes()).hexdigest(),
                             final_drawer_mm=round(float(1000*(h[0,5]-h[-1,5])),2)))
        if n:rows.append(dict(tag=d.name[8:-27],n=n,won=win,hits=hits))
    return rows


if __name__=='__main__':
    import sys
    print(json.dumps(scan(Path(sys.argv[1]))))
