"""Offline matched changes on the native simulator. Pass the GAR experiment root."""
import contextlib, gc, io, json, os, sys
from pathlib import Path
import numpy as np
from cabinet_preview75 import api

sim = api()
root = Path(sys.argv[1])/'guided-selection'
dirs = {a['budget']:root/'rollouts'/a['label']/'formal/A' for a in
        json.loads((root/'candidates.json').read_bytes()) if a['step']==44000}


def get(seed, k):
    d = dirs[k]/f"seed-{seed}"
    with np.load(d/'scorer.npz') as f:
        truth = f['step_xyz_tcp_grip_qpos']
    acts = []
    for row in map(json.loads,(d/'chunks.jsonl').read_bytes().splitlines()):
        with np.load(d/f"input-{row['start']:04}.npz") as f:
            acts.extend(f['actions'][:row['end']-row['start']])
    assert len(acts)==len(truth)
    return np.asarray(acts,float),truth


def run(seed, actions, truth, exact):
    ep = sim['restore'](seed)
    t = ep.task
    grip = sim['touched'](t,[t.object,t.cabinet])
    origin=sim['points'](t).copy()
    out,win,err = {},None,0
    for i,a in enumerate(actions):
        t.take_action(a.copy(),action_type="qpos")
        xy = sim['points'](t)
        if i<exact:
            st=ep.env._robot_state(ep.sub)
            actual=np.r_[xy.ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],
                         st['left_gripper'],st['right_gripper'],st['qpos_target14']]
            err=max(err,float(np.abs(actual-truth[i,1:]).max()))
            if err>1e-5: raise RuntimeError((seed,i,err))
        if i+1 in ([48,49,50,100] if seed==1519 else [200,235,236,250,260]):
            delta=xy[0]-origin[0]
            out[i+1]=[round(float(v)*1000,2) for v in
                      (np.linalg.norm(delta[:2]),delta[2],xy[0,0]-xy[1,0],origin[1,1]-xy[1,1])]
            out[i+1].append(bool(grip()[0,0]==3))
        if t.eval_success:
            win=i+1
            break
    return dict(prefix=exact,error=err,success_at=win,horizon=len(actions),timeline=out)


results = {'columns':['xy_move_mm','lift_mm','offset_x_mm','drawer_mm','both_contacts']}
for seed,src,ref,N in [(1519,3,2,100),(1873,4,0,261),(563,4,2,250)]:
    a,d = get(seed,src)
    b,_ = get(seed,ref)
    a=a[:N]
    tests = {'original':(a,N)}
    if seed==1519:
        for label,ix in [('jaw_only',6),('wrist_only',5)]:
            c=a.copy()
            c[48,ix]=b[48,ix]
            tests[label]=(c,48)
        c=a.copy()
        c[:48,:6]=b[:48,:6]
        tests['first48_left_arm']=(c,0)
        c=a.copy()
        c[48,5]=.5*(c[47,5]+c[49,5])
        tests['smooth_wrist']=(c,48)
    elif seed==1873:
        for label,alt in [('hold_right',a[199,7:]),('free_right',b[200:N,7:])]:
            c=a.copy()
            c[200:,7:]=alt
            tests[label]=(c,200)
        for label,alt in [('hold_left',a[199,:7]),('free_left',b[200:N,:7])]:
            c=a.copy()
            c[200:,:7]=alt
            tests[label]=(c,200)
    else:
        for label,ix in [('place_only',235),('segment_left',slice(200,250))]:
            c=a.copy()
            c[ix,:6]=b[ix,:6]
            tests[label]=(c,235 if label=='place_only' else 200)
    result = {'base':src,'donor':ref}
    for name,(cmd,exact) in tests.items():
        with contextlib.redirect_stdout(io.StringIO()):
            result[name]=run(seed,cmd,d,exact)
        gc.collect()
    results[seed]=result
print('RESULT137'+json.dumps(results),flush=True)
os._exit(0)
