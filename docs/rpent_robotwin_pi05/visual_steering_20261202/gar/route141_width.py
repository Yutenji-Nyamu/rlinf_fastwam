"""Independent CPU control. Measure available jaw travel, try the asset contact axis before grasp."""
import numpy as np
from vision110 import finger_joints,release_risk
from pose141 import privileged
from planner119 import Arm
from route141_post import postcheck
from follow140 import finish

def too_wide(empty,measured,bits):
    """Early warning on a CPU preview. Require contact and a 2 mm excess on both sliders.
    Inputs are in metres. Apply only to the terminal frame of the first proposal.
    """
    return bool(bits==3 and np.all(np.asarray(measured)>np.asarray(empty)+.002))

def opening(ep):
    return np.array(ep.env._robot_state(ep.sub)['qpos_target14'],float)

def measure(sim,factory,folders,cal):
    out={}
    for key,f in folders.items():
        ep=factory()
        task=ep.task
        sample={}
        probe=sim['touched'](task,[task.object,task.cabinet])
        def record(j):
            sample[j]=dict(joint_mm=(1000*finger_joints(task.robot)).round(3).tolist(),bits=int(probe()[0,0]),
                           wrist=round(float(np.rad2deg(opening(ep)[5])),2))
        record(0)
        for i in range(0,100,50):
            with np.load(f/f'input-{i:04}.npz') as data:
                commands=data['actions'][:50].astype(float)
            for j,c in enumerate(commands,1):
                task.take_action(c.copy(),action_type='qpos')
                if (i+j) in (31,40,44,47,49,50,52,55,60,65,70,80,90,100):
                    record(i+j)
        out[key]=dict(measured=sample,risk=release_risk(sample[0]['joint_mm'],sample[100]['joint_mm']),
                      warning_at50=too_wide(np.array(sample[0]['joint_mm'])/1000,
                                             np.array(sample[50]['joint_mm'])/1000,sample[50]['bits']))
    # A paired trial from the same reset. No rerolling or reversing an executed prefix.
    ep=factory()
    task=ep.task
    arm=Arm(task.robot,'left')
    origin=sim['points'](task).copy()
    probe=sim['touched'](task,[task.object,task.cabinet])
    command=opening(ep)
    goals,index,_=privileged(task,arm)
    before=finger_joints(task.robot)
    for role,n,grip in [('approach',31,1.),('pick',18,1.),('pick',15,None),('lift',24,0.)]:
        start=command[:6].copy()
        for step in range(1,n+1):
            u=step/n
            command[:6]=start+(goals[role]-start)*u*u*(3-2*u)
            command[6]=grip if grip is not None else 1-u
            task.take_action(command.copy(),action_type='qpos')
        if task.take_action_cnt==64:close=finger_joints(task.robot)
    record=dict(index=int(index),contact=int(probe()[0,0]),wrist_deg=round(float(np.rad2deg(goals['pick'][5])),2),
                empty_mm=(1000*before).round(3).tolist(),closed_mm=(1000*close).round(3).tolist(),
                over=release_risk(before,close),lift_mm=round(1000*float(sim['points'](task)[0,2]-origin[0,2]),2))
    record['carry']=finish(sim,ep,command,probe,origin,cal)
    for _ in range(200):
        task.robot.set_gripper(1.,'left')
        task.scene.step()
    record['check']=postcheck(ep,sim,arm)
    return dict(original=out,narrow=record)
