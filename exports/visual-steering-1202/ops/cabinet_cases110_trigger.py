"""Test intervention points against five finished 192-episode comparison groups."""
from pathlib import Path
from cabinet_cases109 import episode, read
import json
import numpy as np


def triggers(d):
    r=episode(d)
    m=read(d/'slot-events.json')
    choices=[]
    if r['wide_push'] is not None:
        # Requires a physics preview before the initial block executes.
        choices.append((r['wide_push']-4,'retreat_before_push'))
    if r['simple'] is not None:
        choices.append((r['simple'],'retry_pull'))
    pre=[]
    for e in m['events']:
        if e['kind']!='prevent':
            continue
        i=e['step']
        b=m['contacts'][i-1][0]
        with np.load(d/'scorer.npz')as f:
            g=f['step_xyz_tcp_grip_qpos']
        dx=np.linalg.norm(g[i:i+4,1:3]-g[i-1,1:3],axis=1)
        pre.append(dict(seed=r['seed'],cut=i,contact=b,gripper=round(float(g[i-1,13]),3),
                        max_next4_mm=round(float(dx.max()*1000),2)))
        if b==3:
            choices.append((i,'retreat_in_contact'))
    return r,sorted(choices),pre


def report(root):
    groups={}
    for v in sorted(root.glob('cabinet-joint93-*-cabinet-train-origin192-v1')):
        hits=[]
        n=won=0
        misses=[]
        pre=[]
        for item in sorted((v/'formal/A').glob('seed-*/result.json')):
            r,choices,observed=triggers(item.parent)
            pre.extend(observed)
            n+=1
            won+=r['won']
            if choices:
                i,branch=choices[0]
                hits.append(dict(seed=r['seed'],won=r['won'],step=i,branch=branch))
            elif not r['won']:
                misses.append(r['seed'])
        groups[v.name]=dict(n=n,won=won,hits=hits,misses=misses,prevention=pre)
    return groups


if __name__=='__main__':
    import sys
    print(json.dumps(report(Path(sys.argv[1])),indent=2))
