"""Replay the 44k official first 100 commands with two different wrist anchor selectors.
Run with one CPU core per process and CUDA / Vulkan disabled.
Args: GAR root, shard index from zero, number of shards.
"""
import numpy as np
from pose140 import align
from pathlib import Path
import contextlib,io,sys,os,json,gc
assert not os.environ.get("CUDA_VISIBLE_DEVICES") and len(os.sched_getaffinity(0))==1
from cabinet_preview75 import api
from planner119 import Arm, anchors
sim=api()
root=Path(sys.argv[1])/'guided-selection'
dirs={c['budget']:root/'rollouts'/c['label']/'formal/A' for c in json.loads((root/'candidates.json').read_bytes()) if c['step']==44000}
def sample(path):
    seed=int(path.name.split('-')[1])
    obs=json.loads((path/'initial.json').read_bytes())
    cam=obs['camera']
    with np.load(path/'input-0000.npz')as data:
        h=data['head']
        cmd=data['actions'].astype(float)
    with np.load(path/'input-0050.npz')as data: cmd=np.vstack([cmd,data['actions']])
    with np.load(dirs[0]/path.name/'input-0000.npz')as data: free=data['actions']
    with np.load(path/'scorer.npz')as data: xyz=data['step_xyz_tcp_grip_qpos'][:100,1:4]
    initial=np.asarray(obs['xyz'])
    ep=sim['restore'](seed); t=ep.task; left=Arm(t.robot,'left')
    assert abs(sim['points'](t)-initial).max()<1e-5
    base=anchors(left,Arm(t.robot,'right'),cam,h)
    assert np.allclose(base['pick'],cmd[48,:6],atol=1e-5)
    def variant(free):
        return align(left,h,cam,base,free,instruction=obs['goal'])
    variants=(base,variant(None),variant(free))
    wrist=[float(np.rad2deg(q['pick'][5])) for q in variants]
    out=dict(seed=seed,wrist=np.round(wrist,4).tolist(),free=float(np.rad2deg(free[48,5])),
             name=str(t.selected_modelname),drift_mm=0.,runs={})
    for q in variants[1:]:
        for key in ('approach','pick','lift'):
            if q[key] is not None:
                err=np.linalg.norm(left.fk(q[key])[:3]-left.fk(base[key])[:3])
                out['drift_mm']=max(out['drift_mm'],float(err*1e3))
    if max(wrist)-min(wrist)<1.:return out
    for d in sorted(set(int(round(x-wrist[0]))for x in wrist),key=abs):
        if d:
            ep=sim['restore'](seed); t=ep.task
        a=cmd.copy()
        a[[30,48],5]+=np.deg2rad(d)
        finger=sim['touched'](t,[t.object,t.cabinet])
        xy=[]; held=[]
        for step,m in enumerate(a):
            t.take_action(m.copy(),action_type='qpos')
            obj=sim['points'](t)[0]
            if not d:assert abs(obj-xyz[step]).max()<1e-5
            xy.append(float(np.linalg.norm(initial[0,:2]-obj[:2])*1e3))
            held.append(bool(finger()[0,0]==3))
        out['runs'][d]=dict(jump=round(float(np.rad2deg(abs(np.diff(a[:50,5])).max())),3),
                            peak=round(max(xy[:50]),3),end=round(xy[-1],3),both=sum(held[-20:]))
    return out

for f in sorted(dirs[4].glob('seed-*'))[int(sys.argv[2])::int(sys.argv[3])]:
    with contextlib.redirect_stdout(io.StringIO()): out=sample(f)
    print('P140 '+json.dumps(out),flush=True)
    gc.collect()
os._exit(0)
