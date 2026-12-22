"""Summarize a synchronous two-rank GAR152 update. No model reads, no control actions."""
from pathlib import Path
from statistics import median,mean
import json,sys,math

def export(job):
    a,b=[json.loads((job/f'train143-{rank}.json').read_bytes())for rank in (0,1)]
    assert a['step']==b['step']
    step=int(a['step'])
    assert step>0
    def combine(name):return [int(x)+int(y)for x,y in zip(a[name],b[name])]
    modes=combine('channels152');points=combine('hist')
    assert len(modes)==10 and len(points)==5 and sum(modes)==sum(points)==step*32
    cache=[v['cache'] for v in (a,b)]
    assert not any(c['error']for c in cache)
    elapsed=[max(t,u)for t,u in zip(a['step_seconds'],b['step_seconds'])]
    loss=[.5*(x+y)for x,y in zip(a['loss'],b['loss'])]
    assert all(math.isfinite(x)for x in elapsed+loss)
    keep=job/'retention118.json'
    return dict(step=step,checkpoint=json.loads(keep.read_bytes())['latest']if keep.is_file()else None,
        samples=sum(modes),channels=modes,points=points,
        style_hidden=round(sum(modes[1:8:2])/max(1,sum(modes[:8])),6),
        recent_steps=len(elapsed),median_step_ms=round(median(elapsed)*1000,3),
        recent_loss=round(mean(loss),9),active_gib=[round(v['allocated'],3)for v in (a,b)],
        reserved_gib=[round(v['reserved'],3)for v in (a,b)],
        cache=[{k:c[k]for k in ('entries','conflicts','warm_batches','recent_hits','recent_batches')}for c in cache])
if __name__=='__main__':print(json.dumps(export(Path(sys.argv[1]))))
