"""One CPU core, CUDA and Vulkan disabled. Arguments root shard nshards [priv|cube|other|proposal]."""
import numpy as np
from pose141 import privileged, cube_align, proposal
from pose140 import align
from planner119 import Arm, anchors
from pathlib import Path
import contextlib,io,sys,os,json,gc,time
assert not os.environ.get("CUDA_VISIBLE_DEVICES") and len(os.sched_getaffinity(0))==1
from cabinet_preview75 import api
sim=api()
root=Path(sys.argv[1])/'guided-selection'
dirs={c['budget']:root/'rollouts'/c['label']/'formal/A' for c in json.loads((root/'candidates.json').read_bytes()) if c['step']==44000}

def rollout(task, q, result):
    xyz=sim['points'](task)[0].copy()
    contacts=sim['touched'](task,[task.object,task.cabinet])
    prior=q[:6].copy()
    held=[]; xy=[]
    for t,n,grip in [('approach',31,1.),('pick',18,1.),('pick',15,None),('lift',24,0.)]:
        for step in range(1,n+1):
            u=step/n
            q[:6]=prior+(result[t]-prior)*u*u*(3-2*u)
            q[6]=grip if grip is not None else 1-u
            task.take_action(q.copy(),action_type='qpos')
            delta=sim['points'](task)[0]-xyz
            held.append(contacts()[0,0]==3);xy.append(float(1e3*np.linalg.norm(delta[:2])))
        prior=result[t]
    return dict(held=bool(held[-1]),lift=round(float(delta[2]*1e3),3),peak=round(max(xy[:49]),3),
                ok=bool(held[-1] and delta[2]>.08))

def sample(path):
    seed=int(path.name.split('-')[1])
    ep=sim['restore'](seed);task=ep.task
    obs=json.loads((path/'initial.json').read_bytes())
    assert np.max(abs(sim['points'](task)-np.asarray(obs['xyz'])))<1e-5
    q=np.asarray(ep.env._robot_state(ep.sub)['qpos_target14'],float)
    left=Arm(task.robot,'left')
    if mode=='priv':
        tic=time.monotonic()
        entry=privileged(task,left)
        out=dict(seed=seed,name=str(task.selected_modelname),ms=round((time.monotonic()-tic)*1000,2))
        if entry is None:
            return out
        result,idx,pose=entry
        out.update(idx=idx,tip=pose.round(6).tolist(),
                   commands={k:np.degrees(v).round(5).tolist() for k,v in result.items()},
                   replay=rollout(task,q,result))
        return out

    with np.load(path/'input-0000.npz') as data:
        head=data['head']
    original=anchors(left,Arm(task.robot,'right'),obs['camera'],head)
    if mode=='proposal':
        with np.load(dirs[0]/path.name/'input-0000.npz')as data:
            free=data['actions']
        cand=proposal(left,head,obs['camera'],original,obs['goal'],free)
        return dict(seed=seed,q6=round(float(np.degrees(cand['pick'][5])),4),**rollout(task,q,cand))

    out=dict(seed=seed)
    for branch in ('old','edges') if mode=='cube' else ('old',):
        if branch=='old':
            cand=align(left,head,obs['camera'],original,None,instruction=obs['goal'])
        else:
            cand=cube_align(left,head,obs['camera'],original,obs['goal'])
        val=np.degrees(cand['pick'][5])
        out[branch]=dict(q6=round(float(val),4))
        if branch=='edges':
            if abs(out['old']['q6']-out['edges']['q6'])<1.e-6:
                out['edges']=out['old']
                continue
            ep=sim['restore'](seed)
            task=ep.task
        out[branch].update(rollout(task,q.copy(),cand))
    return out


mode=sys.argv[4]
assert mode in ('priv','cube','other','proposal')
for f in sorted(dirs[4].glob('seed-*'))[int(sys.argv[2])::int(sys.argv[3])]:
    goal=json.loads((f/'initial.json').read_bytes())['goal'].lower()
    if mode=='cube' and 'cube' not in goal:continue
    if mode=='other' and 'cube' in goal:continue
    if mode=='proposal' and not any(k in goal for k in ('bread','coffee')):continue
    with contextlib.redirect_stdout(io.StringIO()):
        out=sample(f)
    print('P141 '+json.dumps(out),flush=True)
    gc.collect()
os._exit(0)
