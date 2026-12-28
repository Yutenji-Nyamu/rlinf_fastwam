"""Regroup the immutable 182 draw list. No re-sampling or training."""
from pathlib import Path
import json, hashlib, sys
import numpy as np

def audit(root):
    draws = np.load(root/'draws32.npy', mmap_mode='r')
    assert hashlib.sha256(draws.tobytes()).hexdigest() == json.loads((root/'draws32.json').read_bytes())['draw_sha256']
    manifest = json.loads((root/'dense158/manifest159.json').read_bytes())
    n = len(np.load(root/'lengths.npy',mmap_mode='r'))
    task = np.zeros(n,dtype=np.int8)
    follow = np.zeros(n,dtype=bool)
    handle = np.zeros(n,dtype=bool)
    start = 20080+13460
    for row in manifest:
        ts = np.asarray(row['starts'])
        width = len(ts)*(1+int(row['style'] not in ('recovery','follow')))
        sl = slice(start,start+width)
        task[sl] = row['t']
        if row['style']=='follow':
            follow[sl] = True
            if row['t']==0 and row.get('stage')=='handle':
                delta = row['goals'][0]-ts
                handle[sl] = (delta>0)&(delta<=160)
        start += width
    assert start==n and not ((draws>=20068)&(draws<20080)).any()
    t,f,h=task[draws],follow[draws],handle[draws]
    out={'windows':len(t),'tasks':np.bincount(t).tolist(),'follow':int(f.sum()),'visible_handle':int(h.sum()),'batches':{}}
    for b in (32,64,128):
        tc=np.stack([((t==i).reshape(-1,b)).sum(1)for i in range(5)],1)
        fc=np.stack([((f&(t==i)).reshape(-1,b)).sum(1)for i in range(5)],1)
        hc=h.reshape(-1,b).sum(1)
        out['batches'][b]=dict(updates=len(tc),all_tasks=int((tc>0).all(1).sum()),
          all_follow=int((fc>0).all(1).sum()),handle_updates=int((hc>0).sum()),handle_2plus=int((hc>=2).sum()),
          task_p10_50_90=np.percentile(tc,[10,50,90]).tolist())
    return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
