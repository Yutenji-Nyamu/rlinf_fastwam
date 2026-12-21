"""Replay in the cabinet CPU environment, with JSON mapping budgets to formal A folders as argv[1]."""
import json,numpy as np,sys,os,contextlib,io,time,gc
from pathlib import Path
from cabinet_preview75 import api
sim=api()
assert len(os.sched_getaffinity(0))==1
dirs={int(k):Path(v) for k,v in json.loads(sys.argv[1]).items()}
def get(seed,budget):
    src=dirs[budget]/f"seed-{seed}"
    xyz=np.array(json.loads((src/'initial.json').read_bytes())['xyz'])
    with np.load(src/'scorer.npz') as f: data=f['step_xyz_tcp_grip_qpos']
    acts=[]
    chunks=list(map(json.loads,(src/'chunks.jsonl').read_bytes().splitlines()))
    for ch in chunks:
        with np.load(src/f"input-{ch['start']:04}.npz") as f:acts.extend(f['actions'][:ch['end']-ch['start']])
    a=np.asarray(acts,dtype=float)
    assert len(a)==len(data)
    if budget:
        point=next(g for g in chunks[4]['gar']['goals'] if g['role']=='place')
        assert point['slot']==36 and point['offset']==0 and np.max(abs(a[235,:6]-point['values']))<1e-5
    return a,xyz,data
def simulate(seed,actions,initial,truth,exact):
    ep=sim['restore'](seed)
    t=ep.task
    grip=sim['touched'](t,[t.object,t.cabinet])
    err=float(np.max(np.abs(sim['points'](t)-initial)))
    out={};win=None
    for i,a in enumerate(actions):
        t.take_action(a.copy(),action_type="qpos")
        xyz=sim['points'](t)
        if i<exact:
            st=ep.env._robot_state(ep.sub)
            actual=np.r_[xyz.ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper'],st['qpos_target14']]
            err=max(err,float(np.abs(actual-truth[i,1:]).max()))
            if err>1e-5:raise RuntimeError((seed,i,err))
        if i+1 in [201,235,236,240,250,len(actions)]:
            out[i+1]=dict(delta_mm=((xyz[0]-xyz[1])*1000.).round(2).tolist(),both=bool(grip()[0,0]==3))
        if t.eval_success:
            win=i+1
            break
    return dict(prefix=exact,error=err,success_at=win,horizon=len(actions),timeline=out)
for seed in [1258,61]:
    a,x,d=get(seed,4)
    b,y,e=get(seed,0)
    assert np.array_equal(x,y)
    v=dict(seed=seed)
    interp=(a[234,:6]+a[236,:6])/2
    v['max_joint_diff_deg']=round(float(np.rad2deg(abs(a[235,:6]-interp)).max()),3)
    for name in ['original','interpolate','swap_block']:
        z=a.copy()
        if name=='interpolate': z[235,:6]=interp
        if name=='swap_block':z[200:250,:6]=b[200:250,:6]
        with contextlib.redirect_stdout(io.StringIO()):
            v[name]=simulate(seed,z,x,d,dict(original=len(a),interpolate=235,swap_block=200)[name])
        gc.collect()
    print("DATA"+json.dumps(v),flush=True)
os._exit(0)
