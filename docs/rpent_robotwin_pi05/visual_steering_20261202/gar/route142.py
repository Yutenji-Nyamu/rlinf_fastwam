"""Native physics command capture. Isolated CPU workers; write one exact tape per historical takeover."""
import numpy as np
import json,sys,os,io,contextlib,gc
from pathlib import Path
from planner119 import Arm
from route141_replay import recover
from cabinet_preview75 import api

def vector(ep,sim):
    s=ep.env._robot_state(ep.sub)
    return np.r_[sim['points'](ep.task).ravel(),s['left_tcp_pose'][:3],s['right_tcp_pose'][:3],
                 s['left_gripper'],s['right_gripper'],s['qpos_target14']]

def collect(root,sim,folder,key,job,cal):
    cut=job['cut']
    seed=int(key.split('_')[-1])
    ep=sim['restore'](seed)
    task=ep.task
    a=Arm(task.robot,'left')
    origin=sim['points'](task).copy()
    contact=sim['touched'](task,[task.object,task.cabinet])
    commands=[]
    sensors=[vector(ep,sim)]
    bits=[contact()[0,0]]
    original=task.take_action
    def observe(command,*args,**kwargs):
        commands.append(command.copy())
        result=original(command,*args,**kwargs)
        sensors.append(vector(ep,sim))
        bits.append(contact()[0,0])
        return result
    task.take_action=observe
    for t in range(0,job['first']+1,50):
        with np.load(folder/f'input-{t:04d}.npz',allow_pickle=False) as f:
            proposal=f['actions'][:50].astype(float)
        for x in proposal[:min(cut-t,50)]:task.take_action(x.copy(),action_type='qpos')
    assert len(commands)==cut
    with np.load(folder/'scorer.npz',allow_pickle=False) as f:
        err=float(np.max(abs(np.asarray(sensors[1:])-f['step_xyz_tcp_grip_qpos'][:cut,1:])))
    assert err<1e-5
    r=recover(ep,sim,a,origin,job,cal,proposal,job.get('axis','x'),job.get('tilt',False))
    assert r['success'] and len(commands)==r['steps']==job['end']
    for _ in range(200):
        task.robot.set_gripper(1.,'left')
        task.scene.step()
    item=dict(seed=seed,job=job,trace=key,steps=len(commands),error=err,stages=r['stages'],
              inside=bool(task.check_success()),contact=int(contact()[0,0]))
    out=root/'tapes'/f'{key}.npz'
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.with_suffix('.tmp').open('wb') as h:
        np.savez_compressed(h,commands=commands,sensors=sensors,contacts=bits,meta=json.dumps(item))
    out.with_suffix('.tmp').replace(out)
    return item


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    root=Path(sys.argv[1])
    src=root/'guided-selection'
    d={(str(r['step']),str(r['budget'])):src/'rollouts'/r['label']/'formal/A'
       for r in json.loads((src/'candidates.json').read_bytes())}
    jobs=json.loads(sys.argv[4])
    cal=json.loads(sys.argv[5])
    sim=api()
    for k in list(jobs)[int(sys.argv[2])::int(sys.argv[3])]:
        step,budget,seed=k.split('_')
        with contextlib.redirect_stdout(io.StringIO()):
            item=collect(root/'recovery142',sim,d[step,budget]/('seed-'+seed),k,jobs[k],cal)
        print('C141 '+json.dumps([k,item]),flush=True)
        gc.collect()
    os._exit(0)
