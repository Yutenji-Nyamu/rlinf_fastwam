"""177,500 paired style audit. Provide root of scores/177500 from 182."""
from pathlib import Path
import json, sys, statistics
import numpy as np

def audit(root):
    report={}
    for task in [0,1]:
        path=root/str(task)
        def channel(c):
            raw=[(f.parent,json.loads(f.read_bytes()))for f in (path/str(c)).glob('*/result.json')]
            assert len(raw)==192 and all(v['channel']==c and v['errors']==0 for _,v in raw)
            return {r['seed']:(p,r) for p,r in raw}
        rows=[channel(c)for c in (5,6,7,8)]
        base=rows[0]
        assert len(base)==192 and all(set(d)==set(base)for d in rows)
        ids=sorted(base)
        def hit(d,k):return bool(d[k][1]['success'])
        res=dict(all_failed=[k for k in ids if not any(hit(d,k) for d in rows)])
        for name,d in zip(['fast','careful','lift_high'],rows[1:]):
            keep=[k for k in ids if hit(base,k)and hit(d,k)]
            lost=[k for k in ids if hit(base,k)and not hit(d,k)]
            win=[k for k in ids if not hit(base,k)and hit(d,k)]
            changes=[d[k][1]['steps']-base[k][1]['steps'] for k in keep]
            res[name]=dict(gained=win,lost=lost,shared_success=len(keep),
                           median_step_change=statistics.median(changes),quicker=sum(z<0 for z in changes))
        if task==1:
            def observe(k,d):
                folder=d[k][0]
                with np.load(folder/'tape.npz') as arr:
                    xyz=arr['world'][:,0]
                assert len(xyz)==d[k][1]['steps']+1 and np.isfinite(xyz).all()
                lines=[json.loads(x) for x in (folder/'reaction.jsonl').read_text().splitlines() if x.strip()]
                return dict(max_up_mm=round(1000*float((xyz[:,2]-xyz[0,2]).max()),2),
                            max_x_mm=round(1000*float(xyz[:,0].max()),2),
                            edited=sum(int(v['accepted']) for v in lines))
            for key,idx in [('fast_loss',res['fast']['lost']),('all_styles_failed',res['all_failed'])]:
                res[key]={k:[observe(k,d) for d in rows[:2]] for k in idx}
        report[task]=res
    return report

if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
