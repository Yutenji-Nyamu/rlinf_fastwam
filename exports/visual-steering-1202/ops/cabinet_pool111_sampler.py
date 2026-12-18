"""Rehearse counts only, no image loading or manifest changes. Inputs are dry-run spans."""
from pathlib import Path
from collections import Counter
import json
import sys
from size_pools import PoolWindows


def propose(demos,records):
    heads={}
    for r in sorted(records,key=lambda x:(x['seed'],x['cut'],x['source'])):
        if r.get('error') or (r['arm']=='left' and r['seed']==819) or (r['arm']=='right' and r['seed']==892):continue
        if not (r['native'] and r['stable'] and r['count'] and r['max_act_state_error']==0):
            continue
        if r['arm']=='right' and (r['events']['bits'][0]!=3 or not r['events'].get('right_pinch')):
            continue
        key=(r['arm'],r['seed'])
        if key not in heads or 'mix108b' in r['source']:
            heads[key]=r
    return list(heads.values())


def check(demos,records):
    plan=propose(demos,records)
    report={}
    for arm in ('left','right'):
        raw=[dict(scene=f'official-{i}',spans=[[0,v]]) for i,v in enumerate(demos['lengths'])]
        critical=[dict(scene=f'official-{i}',spans=[(r['start'],r['stop'])])for i,r in enumerate(demos['critical'])] if arm=='right' else demos['left_critical']
        prior=[]
        for old in demos['old']:
            if arm=='left' and old['stage']=='prevent75':
                prior.append(dict(scene=f"prior-{old['seed']}",spans=[[old['start'],old['end']]]))
        selected=[r for r in plan if r['arm']==arm]
        fresh=[dict(scene=f"fresh-{r['seed']}",spans=[r['supervision']])for r in selected]
        pool=dict(raw=raw,critical=critical,recovery=prior+fresh)
        draws=[]
        for pos in [0,500,24997]:
            x=PoolWindows(pool,{},123,pos,pos+3)
            counts=Counter()
            for j in range(len(x)):
                k,row,start,n=x.locate(j)
                assert 0<n<=50 and any(a<=start and start+n<=b for a,b in row['spans'])
                counts[k]+=1
            assert counts==dict(raw=16,critical=32,recovery=48)
            draws.append(counts)
        report[arm]=dict(rehearsal_only=True,starts={k:sum(b-a for row in v for a,b in row['spans'])for k,v in pool.items()},
                         previous=prior,teachers=[{k:r[k] for k in ['seed','source','supervision','count','teacher_sha256']}for r in selected],
                         batches=draws)
    return report


if __name__=='__main__':
    demos,records=(json.loads(Path(x).read_bytes()) for x in sys.argv[1:3])
    print(json.dumps(check(demos,records),indent=2))
