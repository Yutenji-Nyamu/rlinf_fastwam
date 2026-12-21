"""Replay paired old and new wrist guides from pose140_net.py, CPU only.
Args: GAR root, shard index, shard count, JSONL with P140 output lines.
"""
from pathlib import Path
import contextlib,io,sys,os,json,gc
import numpy as np
assert not os.environ.get("CUDA_VISIBLE_DEVICES") and len(os.sched_getaffinity(0))==1
from cabinet_preview75 import api
sim=api()
root=Path(sys.argv[1])/'guided-selection'
directory=next(root/'rollouts'/c['label']/'formal/A' for c in json.loads((root/'candidates.json').read_bytes()) if c['step']==44000 and c['budget']==4)
def test(row):
    seed=row['seed']
    path=directory/f'seed-{seed}'
    initial=np.asarray(json.loads((path/'initial.json').read_bytes())['xyz'])
    with np.load(path/'input-0050.npz') as f: tail=f['actions']
    out=dict(seed=seed,delta=row['delta'])
    for key,seq in zip(('old','new'),row['cmd']):
        ep=sim['restore'](seed)
        t=ep.task
        assert abs(sim['points'](t)-initial).max()<1e-5
        finger=sim['touched'](t,[t.object,t.cabinet])
        a=np.vstack([seq,tail])
        xy=[];held=[]
        for step in a:
            t.take_action(step.copy(),action_type='qpos')
            obj=sim['points'](t)[0]
            xy.append(float(np.linalg.norm(initial[0,:2]-obj[:2])*1e3))
            held.append(bool(finger()[0,0]==3))
        out[key]=dict(jump=round(float(np.rad2deg(abs(np.diff(a[:50,5])).max())),3),
                      peak=round(max(xy[:50]),3),end=round(xy[-1],3),both=sum(held[-20:]))
    return out

data=[json.loads(s[5:])for s in Path(sys.argv[4]).read_bytes().splitlines()if s.startswith(b'P140 ')]
for item in data[int(sys.argv[2])::int(sys.argv[3])]:
    with contextlib.redirect_stdout(io.StringIO()):value=test(item)
    print('P140 '+json.dumps(value),flush=True)
    gc.collect()
os._exit(0)
