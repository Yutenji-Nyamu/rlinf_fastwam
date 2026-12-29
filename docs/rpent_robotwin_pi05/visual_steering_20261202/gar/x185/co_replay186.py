"""Replay every actual second-window proposal in CPU RT2; withheld from the supervising model."""
import sys,os
from pathlib import Path
import numpy as np
import agent_physics as ap
import rebuild as sim
import agent_replay185 as ar
from sim_cpu79 import prepare_physics
ap.np=np
os.nice(9)
prepare_physics()
sim.init()
base=Path(sys.argv[1])
seed=int(sys.argv[2])
out=base/'cpu'
out.mkdir(exist_ok=True)
tr=ap.load_scene(sim,ar,seed,160)
if base.name=='180000':
    src=base/f'auto{seed}'
    meta=ap.read(src/'result.json')
    assert meta['seed']==seed and meta['auto'] and not meta['success'] and meta['steps']==700
    tr['meta']=dict(tr['meta'],steps=meta['steps'],success=meta['success'])
    with np.load(src/'executed.npz') as z:
        for key in ['world','states','commands']:
            tr[key]=z[key]
    tr['original']=np.load(src/'action-2.npy')
    assert np.array_equal(tr['commands'][160:320],tr['original'])
else:assert base.name=='100000'
rows=[]
for i,h in enumerate(ap.read(base/f'check{seed}/trace.json')):
    if h['start']!=160:continue
    with np.load(base/f'check{seed}/view-{i:03d}/visible.npz') as q:
        a=q['proposal']
    if i==1:assert np.array_equal(a,tr['original'])
    r=ap.replay(sim,tr,a,not h['request']['gar']['goals'],out/f'{seed}-{i}.npz')
    with np.load(out/r['trace']) as z:
        end=z['world'][-1]
    r['xy_mm']=(1000*(end[0,:2]-end[1,:2])).round(3).tolist()
    r['target']=h['request']['gar']['goals']
    rows.append(r)
    ap.save(out/f's{seed}.json',rows)
    print(r['trace'],r['end'],r['stable'],r['xy_mm'],flush=True)
print('completed',seed,flush=True)
