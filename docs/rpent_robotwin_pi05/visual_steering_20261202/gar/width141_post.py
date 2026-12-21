"""Only after identifying wide proposals, replay the original actions to inspect hand release."""
import numpy as np
from planner119 import Arm
from route141_post import postcheck

def original_post(sim,seed,folder):
    with np.load(folder/'scorer.npz',allow_pickle=False) as data:
        ref=data['step_xyz_tcp_grip_qpos']
    ep=sim['restore'](seed)
    t=ep.task
    contact=sim['touched'](t,[t.object,t.cabinet])
    arm=Arm(t.robot,'left')
    err=0.
    stages=[]
    for start in range(0,len(ref),50):
        with np.load(folder/f'input-{start:04}.npz',allow_pickle=False) as data:
            batch=data['actions'][:min(len(ref)-start,50)]
        for j,action in enumerate(batch):
            t.take_action(action.astype(float,copy=True),action_type='qpos')
            err=max(err,float(np.max(abs(sim['points'](t).ravel()-ref[start+j,1:7]))))
        stages.append([start+len(batch),int(contact()[0,0]),round(float(batch[-1,6]),3)])
    assert err<1e-5
    end=dict(steps=len(ref),inside=bool(t.check_success()),touch=int(contact()[0,0]))
    for _ in range(200):
        t.robot.set_gripper(1.,'left')
        t.scene.step()
    return dict(error=err,terminal=end,blocks=stages,after_full_open=postcheck(ep,sim,arm))

def check_alert(sim,seed,folder,cal,try_alternative=False):
    from width141_guard import first_grasp
    from route141_width import measure
    def reset():
        return sim['restore'](seed)
    with np.load(folder/'input-0000.npz',allow_pickle=False) as d:
        early=first_grasp(sim,reset,d['actions'][:50])
    out=dict(early=early,original=original_post(sim,seed,folder))
    if try_alternative:
        out['counter']=measure(sim,reset,{},cal)['narrow']
    return out
