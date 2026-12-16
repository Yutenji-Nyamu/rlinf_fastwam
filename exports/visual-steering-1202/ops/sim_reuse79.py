"""Measure overlap in already-completed controlled drawer evaluations; never substitutes official results."""
import hashlib,json,sys,time,zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from size_runtime import EVALUATION
from cabinet_experiment import B,read
from sim_cpu79 import save

BANK='cabinet-train-origin192-v1'
SEEDS=read(B/'public'/f'{BANK}.json')['seeds']


def trace(folder,seed,route):
    d=folder/f'seed-{seed}'
    steps=list(map(json.loads,(d/'chunks.jsonl').read_bytes().splitlines()))
    event=next((i for i,x in enumerate(steps)if route in x['route']),len(steps))
    stop=steps[event]['start']if event<len(steps)else steps[-1]['end']
    h=hashlib.sha256()
    for i,entry in enumerate(steps[:event+1]):
        keys=['route','noise_seed','instruction','guidance','start','end']
        if i==event: keys.remove('end')  # termination follows the new action
        h.update(json.dumps([entry[k]for k in keys],sort_keys=True).encode())
        x=d/f"input-{entry['start']:04d}.npz"
        if i<event:
            h.update(x.read_bytes())
        else:
            with zipfile.ZipFile(x)as f:
                for fn in sorted(f.namelist()):
                    if fn!='actions.npy':h.update(f.read(fn))
    with np.load(d/'scorer.npz')as f:
        h.update(f['step_xyz_tcp_grip_qpos'][:stop].tobytes())
    result=read(d/'result.json')
    if event==len(steps):
        h.update(str(result['native_success']).encode())
    return dict(wins=int(result['native_success']),unaffected=int(event==len(steps)),start=stop,
                actions=steps[-1]['end'],prefix_calls=event,calls=len(steps),hash=h.hexdigest())


def compare(route):
    root=EVALUATION
    folders=sorted(p/'formal/A'for p in root.glob(f'cabinet-fixed73-{route}-*-{BANK}'))
    control={'recenter':44500,'regrasp':46500}[route]
    folders.sort(key=lambda p: f'-{control}-'not in p.parents[1].name)
    assert f'-{control}-'in folders[0].parents[1].name
    totals=Counter()
    diverged={}
    reached={}
    for seed in SEEDS:
        traces=[trace(p,seed,route)for p in folders]
        if len({t['hash']for t in traces})!=1:
            diverged[seed]=[t['hash'][:8]for t in traces]
        if not traces[0]['unaffected']:
            reached[seed]=traces[0]['start']
        for i,row in enumerate(traces):
            if i:
                totals.update({k:v for k,v in row.items() if k!='hash'})
                if row['unaffected']:
                    totals['unchanged_calls']+=row['calls']
                    totals['unchanged_actions']+=row['actions']
    print(route,len(folders),len(reached),len(diverged),dict(totals),flush=True)
    return dict(control=control,runs=len(folders),seeds=len(SEEDS),changed_input=diverged,affected=reached,repeat=dict(totals))


if __name__=='__main__':
    d=Path(sys.argv[1])
    d.mkdir()
    start=time.perf_counter()
    for route in ('recenter','regrasp'):
        save(d/f'{route}.json',compare(route))
    print('elapsed',time.perf_counter()-start)
