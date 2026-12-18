"""Restart the pull using the existing GAR handle estimate and demonstration.
Call from CPU replay with demo zero and the calibration from vision107.
"""
import json
from pathlib import Path
import numpy as np
from cabinet_release75 import action_plan
from vision107 import DrawerRGB
from right_open import right_open


def redo(sim, seed, folder, reference, ref_x, calibration, cut, duration, repick=False, alignment=True, ramp=1):
    cmds=action_plan(folder)
    with np.load(folder/'scorer.npz') as f:
        truth=f['step_xyz_tcp_grip_qpos']
    cam=json.loads((folder/'initial.json').read_bytes())['camera']
    with np.load(folder/'input-0000.npz') as x:
        center_x=DrawerRGB(x['head'],cam,calibration).initial[0]
    ep=sim['restore'](seed)
    task=ep.task
    points=sim['points']
    initial=points(task)
    grip=sim['touched'](task,[task.object,task.cabinet])
    ik=sim['restore'](seed)
    opening=right_open(ik.task.robot,center_x,ref_x,reference)
    err=0.
    logged=np.asarray(json.loads((folder/'slot-events.json').read_bytes())['contacts'])
    state_err=0.
    contacts_diff=0
    for i,cmd in enumerate(cmds[:cut]):
        task.take_action(cmd.astype(np.float64),action_type='qpos')
        err=max(err,float(abs(points(task).ravel()-truth[i,1:7]).max()))
        st=ep.env._robot_state(ep.sub)
        row=np.r_[st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper'],st['qpos_target14']]
        state_err=max(state_err,float(abs(row-truth[i,7:]).max()))
        contacts_diff+=int(np.any(grip().diagonal()!=logged[i]))
    assert err<1e-5 and state_err<1e-5 and contacts_diff==0,(err,state_err,contacts_diff)
    if repick:
        from grasp108 import pick_target,reach
        q=cmds[cut-1].astype(np.float64)
        for old in cmds[cut-duration-1:cut-1][::-1]:
            q[:6]=old[:6]
            task.take_action(q.copy(),action_type='qpos')
        pos=points(task)[0].copy()
        retreat_mm=round(1000*float(np.linalg.norm(pos-initial[0])),1)
        tip=pick_target(task.object,pos[:2])
        motion=list(reach(ik.task.robot,q,tip,reference[60][:6]))
        for step in motion[:64]:
            q=step.copy()
            task.take_action(q.copy(),action_type='qpos')
        picked=grip()[0,0]==3
        route=opening
    else:
        q=cmds[cut-1].astype(np.float64)
        route=[]
        for j in range(1,duration+1):
            y=j/duration
            a=q[7:] + (opening[0]-q[7:])*(3*y*y-2*y*y*y)
            a[6]=min(1.,q[13]+.08*j)
            route.append(a)
        route.extend(opening)
    contact=0
    for v in route:
        q[7:]=v
        task.take_action(q.copy(),action_type='qpos')
        contact+=int(grip()[1,1]==3)
    xyz=points(task)
    travel=float(initial[1,1]-xyz[1,1])
    result=dict(seed=seed, state_error=state_err, contacts_diff=contacts_diff,alignment=alignment,ramp=ramp,cut=cut,return_steps=duration, prefix_error=err, contact_steps=contact,
                opened=travel>=.125, drawer_mm=round(travel*1000,1),left_contact=int(grip()[0,0]),
                left_movement_mm=round(float(np.linalg.norm(xyz[0]-truth[cut-1,1:4]))*1000,2),
                won=bool(task.eval_success))

    from drawer_tools import functions
    from fixed_policy import observe
    from fixed_policy import Placement, may_open
    class Aligned(Placement):
        def check(self,obs):
            d=obs['xyz'][0]-obs['xyz'][1]
            if self.open is None and (may_open(obs) or (self.i>=35 and obs['contacts'][0,0]==3 and obs['blocked'] and abs(d[0])<.025 and -.03<d[1]<.025 and .11<d[2]<.20)):
                self.open=self.i+1
            super().check(obs)
    fk,solve=functions(ik.task.robot)
    def state():
        return observe(task,ep.env._robot_state(ep.sub),points(task),grip())
    obs=state()
    count=cut+duration+len(opening)
    if repick:
        count+=64
        result.update(retreat_mm=retreat_mm,picked=bool(picked))
    try:
        target=obs['left'].copy()
        dz=max(0., .16-(xyz[0,2]-initial[0,2]))
        if dz>0:
            target[2]+=dz
            dest=solve('left',target,obs['L'])
            cmd=obs['q']
            for j in np.linspace(obs['L'],dest,27)[1:]:
                cmd[:6]=j
                task.take_action(cmd.copy(),action_type='qpos')
                count+=1
            obs=state()
        result['rise_mm']=round(float(1000*(obs['xyz'][0,2]-initial[0,2])),1)
        ctrl=(Aligned if alignment else Placement)(obs,initial,fk,solve)
        ctrl.ramp=ramp
        for k in range(100):
            cmd=ctrl.step(obs)
            task.take_action(cmd.copy(),action_type='qpos')
            count+=1
            obs=state()
            if task.eval_success:
                break
        result.update(end_mm=(1000*(obs['xyz'][0]-obs['xyz'][1])).round(2).tolist(),release=ctrl.open)
    except Exception as exc:
        result['issue']=str(exc)[:100]
    result.update(won=bool(task.eval_success),steps=count)
    if result['won']:
        result['after']=[]
        for step in range(1,201):
            task.robot.set_gripper(1.,'left')
            task.scene.step()
            if step in (50,100,200):
                a,b=points(task)
                result['after'].append(dict(frame=step, inside=bool(task.check_success()),
                                       d=np.round(1000*(a-b),2).tolist(),finger=int(grip()[0,0])))
    return result



if __name__=='__main__':
    import os,sys
    from cabinet_preview75 import api
    import vision107
    sim=api()
    ref=dict(json.loads(Path(sys.argv[1]).read_bytes()))[0]
    calibration=json.loads(Path(vision107.__file__).with_suffix('.json').read_bytes())['calibration']
    x=sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['by_seed']['0']['initial_xyz'][1][0]
    root=sim['EVALUATION']/'cabinet-joint93-mix108b-36000-40000-34500-cabinet-train-origin192-v1/formal/A'
    tasks=[[819,51,16],[892,135,35],[892,137,35],[892,248,35],[964,37,16],[70,37,16],
           [819,50,16],[892,135,65],[892,137,65],[892,248,65],[964,37,24],[70,37,24]]
    specs=[(s,c,d,True,1) for s,c,d in tasks]
    for gate,ramp in ((False,1),(True,14),(False,14)):
        specs.extend((s,c,d,gate,ramp)for s,c,d in [tasks[i]for i in (0,1,4,5)])
    for seed,cut,duration,gate,ramp in specs[int(sys.argv[2])::int(sys.argv[3])]:
        row=redo(sim,seed,root/f'seed-{seed}',ref,x,calibration,cut,duration,repick=seed!=892,alignment=gate,ramp=ramp)
        print(json.dumps(row),flush=True)
    os._exit(0)
