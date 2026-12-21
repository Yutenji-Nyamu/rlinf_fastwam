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
    for start in [0,50]:
        with np.load(src/f'input-{start:04}.npz') as f:acts.extend(f['actions'][:50])
    a=np.asarray(acts,dtype=float)
    chunks=list(map(json.loads,(src/'chunks.jsonl').read_bytes().splitlines()))
    if budget:
        point=next(g for g in chunks[0]['gar']['goals'] if g['role']=='pick')
        assert point['slot']==49 and point['offset']==0 and np.max(abs(a[48,:6]-point['values']))<1e-5
    return a,xyz,data
def simulate(seed,actions,initial,truth,exact):
    ep=sim['restore'](seed)
    t=ep.task
    grip=sim['touched'](t,[t.object,t.cabinet])
    err=float(np.max(np.abs(sim['points'](t)-initial)))
    out=[];both=[]
    for i,a in enumerate(actions):
        t.take_action(a.copy(),action_type="qpos")
        xyz=sim['points'](t)
        out.append(xyz[0].copy())
        both.append(grip()[0,0]==3)
        if i<exact:
            st=ep.env._robot_state(ep.sub)
            actual=np.r_[xyz.ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper'],st['qpos_target14']]
            err=max(err,float(np.abs(actual-truth[i,1:]).max()))
            if err>1e-5:raise RuntimeError((seed,i,err))
    d=1000*(np.array(out)-initial[0])
    xy=np.linalg.norm(d[:,:2],axis=-1)
    active=np.flatnonzero(np.asarray(both))
    return dict(prefix=exact,error=err,first_2mm=int(np.argmax(xy>2)+1) if max(xy)>2 else None,at48=round(float(xy[47]),2),at49=round(float(xy[48]),2),at50=round(float(xy[49]),2),max_xy100=round(float(max(xy[:100])),2),contact100=bool(both[99]),contact_81_100=sum(map(int,both[80:100])),lift_mm=round(float(d[-1,2]),2),max_lift_mm=round(float(max(d[:,2])),2),ever_held=bool(len(active)),first_held=int(active[0]+1) if len(active) else None)
for seed in [514,553,679,859,889]:
    start=time.monotonic()
    a,x,d=get(seed,4)
    b,y,e=get(seed,0)
    assert np.array_equal(x,y)
    v=dict(seed=seed)
    interp=(a[47,:6]+a[49,:6])/2
    v['max_joint_diff_deg']=round(float(np.rad2deg(abs(a[48,:6]-interp)).max()),3)
    j=int(np.argmax(abs(a[48,:6]-interp)))
    v['joint_index1']=j+1
    v['degrees_48_49_50']=np.rad2deg(a[47:50,j]).round(3).tolist()
    for name in ['original','single']:
        z=a.copy()
        if name=='single': z[48,j]=interp[j]
        with contextlib.redirect_stdout(io.StringIO()):
            v[name]=simulate(seed,z,x,d,dict(original=100,single=48)[name])
        gc.collect()
    print("DATA"+json.dumps(v),flush=True)
os._exit(0)
