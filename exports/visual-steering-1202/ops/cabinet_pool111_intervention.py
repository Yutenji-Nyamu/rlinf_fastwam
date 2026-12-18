"""Isolate left arm and jaw interventions within the first 16 executed steps after the 819 switch."""
import json, sys, os
from pathlib import Path
import numpy as np


def labels(cp):
    import pyarrow.parquet as pq
    root=cp/'iteration75/prevent75/recovery'
    v=json.loads((root/'annotations/episode_000001.json').read_bytes())
    assert v['seed']==819 and v['prefix']==51
    a=pq.read_table(root/'data/chunk-000/episode_000001.parquet',columns=['action'])
    return np.stack(a['action'].to_pylist())[51:67]


def run(sim, teacher, name):
    from cabinet_release75 import action_plan
    d=sim['EVALUATION']/'cabinet-joint93-mix108b-36000-40000-34500-cabinet-train-origin192-v1/formal/A/seed-819'
    plan=action_plan(d)
    ep=sim['restore'](819)
    task=ep.task
    for a in plan[:51]:
        task.take_action(a.astype(np.float64),action_type='qpos')
    pos=sim['points'](task)[0].copy()
    chosen=plan[51:67].astype(np.float64)
    arm,jaw,steps=name.split('-')
    n=int(steps)
    if arm=='teacher':chosen[:,:6]=teacher[:,:6]
    if arm=='reverse':chosen[:,:6]=plan[34:50][::-1,:6]
    if jaw=='teacher':chosen[:,6]=teacher[:,6]
    if jaw=='hold':chosen[:,6]=plan[50,6]
    chosen[n:]=plan[51+n:67]
    trace=[]
    for a in chosen:
        task.take_action(a.copy(),action_type='qpos')
        delta=sim['points'](task)[0]-pos
        trace.append([round(1000*float(np.linalg.norm(delta[:2])),3),round(1000*float(delta[2]),3)])
    return dict(n=n,arm=arm,jaw=jaw,aperture=np.round(chosen[:,6],4).tolist(),max_shift_mm=max(v[0]for v in trace),end_mm=trace[-1],first_four=trace[:4])


CASES=[a+'-'+b+'-16' for a in ['model','teacher','reverse'] for b in ['model','teacher','hold']]
CASES.extend(a+'-model-'+str(n)for a in ['teacher','reverse']for n in (1,2,3,4,6,8))


if __name__=='__main__':
    if sys.argv[1]=='labels':
        print(json.dumps(labels(Path(sys.argv[2])).tolist()))
    else:
        from cabinet_preview75 import api
        sim=api()
        data=np.array(json.load(sys.stdin))
        result=[run(sim,data,n)for n in CASES[int(sys.argv[1])::int(sys.argv[2])]]
        print('RESULT106='+json.dumps(result),flush=True)
        os._exit(0)
