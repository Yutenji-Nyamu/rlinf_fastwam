"""One retry branch. The guide and the interpolation control use the same fresh goals."""
import os, sys, json, io, gc, contextlib
from pathlib import Path
import numpy as np


def reset_grasp(q, tcp):
    # Open first to clear the rejected grasp, then retreat vertically.
    release=q[:7].copy()
    release[6]=1.
    pose=tcp.copy()
    pose[2]+=.10
    return release,pose


def relocate(arm, current, tcp, obj, height):
    # The object can move while the fingers open. Read its center after the retreat.
    # Preserve the current wrist orientation and use only the pick height calibration.
    high=tcp.copy()
    high[:3]=obj+[0.,0.,height+.10]
    low=high.copy()
    low[2]-=.10
    above=arm.solve(high,current[:6])
    if above is None:
        return None
    touch=arm.solve(low,above)
    if touch is None:
        return None
    return [(16,'approach',above),(32,'pick',touch),(34,'close_start',1.),
            (48,'close_end',0.)]


def track_yaw(tcp,pick_rotation,old_quat,new_quat):
    """Transfer the initial grasp axis by the measured object yaw. Pick the closer equivalent wrist."""
    from scipy.spatial.transform import Rotation
    def rot(q):
        return Rotation.from_quat(np.roll(q,-1))
    relative=rot(new_quat)*rot(old_quat).inv()
    x=relative.apply([1.,0.,0.])
    yaw=np.arctan2(x[1],x[0])
    current=rot(tcp[3:])
    options=[Rotation.from_rotvec([0.,0.,yaw+a])*rot(pick_rotation) for a in (0.,np.pi)]
    best=min(options,key=lambda r:(r*current.inv()).magnitude())
    adjusted=tcp.copy()
    adjusted[3:]=np.roll(best.as_quat(),1)
    return adjusted,np.rad2deg(yaw),np.rad2deg((best*current.inv()).magnitude())


def one(sim, folder, seed, Arm, mode='direct',finish=None,cal=None):
    src=folder/f'seed-{seed}'
    cmds=np.concatenate([np.load(src/f'input-{i:04}.npz')['actions'][:50] for i in (0,50)]).astype(float)
    prior=np.load(src/'scorer.npz')['step_xyz_tcp_grip_qpos']
    if mode.startswith('prevent_'):
        from cabinet_preview75 import push_cut
        # Preview only the first issued block on an independent, CPU-only copy.
        test=sim['restore'](seed)
        points=[sim['points'](test.task)[0].copy()]
        for v in cmds[:50]:
            test.task.take_action(v.copy(),action_type='qpos')
            points.append(sim['points'](test.task)[0].copy())
        cut=push_cut(np.array(points),0)
        if not cut:
            return dict(mode='no_prediction',success=False)
        mode=mode[len('prevent_'):]
        cmds=cmds[:cut]
        del test
    else:
        cut=None
    ep=sim['restore'](seed)
    task=ep.task
    probe=sim['touched'](task,[task.object,task.cabinet])
    arm=Arm(task.robot,'left')
    origin=sim['points'](task).copy()
    start=origin[0]
    initial_quat=task.object.get_pose().q.copy()
    first=json.loads((src/'chunks.jsonl').read_bytes().splitlines()[0])
    if cut is not None:
        q0=cmds[-1,:6]
    elif 'gar' in first:
        q0=next(g['values'] for g in first['gar']['goals'] if g['role']=='pick')
    else:
        # No original goal for the free-running policy. Use its last pose before closing.
        closed=np.flatnonzero(cmds[20:,6]<.90)
        if not len(closed):
            return dict(mode='never_closed',success=False)
        q0=cmds[19+int(closed[0]),:6]
    height=float(arm.fk(np.asarray(q0))[2]-start[2])
    error=0.
    for i,a in enumerate(cmds):
        task.take_action(a.copy(),action_type='qpos')
        error=max(error,float(abs(sim['points'](task).ravel()-prior[i,1:7]).max()))
    assert error<1e-5
    q=cmds[-1].copy()
    def tip():
        return np.array(ep.env._robot_state(ep.sub)['left_tcp_pose'])
    def move(goal,n):
        left=q[:7].copy()
        for u in range(1,n+1):
            q[:7]=left+(goal-left)*(u/n)
            task.take_action(q.copy(),action_type='qpos')
    obj=sim['points'](task)[0].copy()
    gap=float(np.linalg.norm(tip()[:2]-obj[:2]))
    result=dict(error=error,initial_contact=int(probe()[0,0]),gap_mm=round(1000*gap,2),
                height_mm=round(1000*height,2))
    if cut is None:
        assert gap>.05
    else:
        result.update(cut=cut)
    release,pose=reset_grasp(q,tip())
    move(release,12)
    up=arm.solve(pose,q[:6])
    if up is None:return dict(result,mode='unreachable_retreat')
    move(np.r_[up,1.],12)
    fresh=sim['points'](task)[0].copy()
    result.update(relocation_mm=round(float(1000*np.linalg.norm(fresh-start)),2),
                  shift_while_opening_mm=round(float(1000*np.linalg.norm(fresh-obj)),2))
    target=tip()
    if mode=='yaw':
        target,delta,turn=track_yaw(target,arm.fk(np.asarray(q0))[3:],initial_quat,task.object.get_pose().q)
        result.update(object_turn_deg=round(float(delta),2),wrist_turn_deg=round(float(turn),2))
    if mode in ('table_x','table_y'):
        # A tilted object can expose a different pair of faces. Take both horizontal principal axes.
        from scipy.spatial.transform import Rotation
        world=Rotation.from_quat(np.roll(task.object.get_pose().q,-1)).as_matrix()
        u=world[:,int(np.argmin(abs(world[2])))]
        angle=np.arctan2(u[1],u[0])+(np.pi/2 if mode=='table_y' else 0.)
        current=Rotation.from_quat(np.roll(target[3:],-1))
        poses=[Rotation.from_rotvec([0.,0.,angle+d])*Rotation.from_rotvec([0.,np.pi/2,0.]) for d in (0.,np.pi)]
        best=min(poses,key=lambda r:(r*current.inv()).magnitude())
        target[3:]=np.roll(best.as_quat(),1)
        height=.759-fresh[2]
        result.update(approach_angle=round(float(np.rad2deg(angle)),2),
                      calibrated_height_mm=round(float(height*1000),2),
                      moved_up_mm=round(float(1000*(fresh[2]-start[2])),2))
    events=relocate(arm,q,target,fresh,height)
    if events is None:return dict(result,mode='unreachable')
    (_,_,a),(_,_,b),(_,_,jaw),(_,_,close)=events
    move(np.r_[a,jaw],16)
    move(np.r_[b,jaw],16)
    move(np.r_[b,jaw],2)
    move(np.r_[b,close],14)
    at_close=int(probe()[0,0])
    if mode=='smooth':
        origin=q[:7].copy()
        for u in range(1,35):
            f=(u/34)**2*(3-2*u/34)
            move(origin+(np.r_[a,0.]-origin)*f,1)
    else:
        move(np.r_[a,0.],20)
    dz=float(sim['points'](task)[0][2]-fresh[2])
    held=int(probe()[0,0])
    if finish is not None and dz>.08 and held==3:
        result['finish']=finish(sim,ep,q.copy(),probe,origin,cal)
    return dict(result,mode='regenerated',at_close=at_close,after_lift=held,
                lifted_mm=round(dz*1000,2),success=bool(dz>.08 and held==3),
                events=[[slot,role,np.atleast_1d(v).round(7).tolist()] for slot,role,v in events])


if __name__=='__main__':
    from cabinet_preview75 import api
    from planner119 import Arm
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    root=Path(sys.argv[1])/'guided-selection'
    sim=api()
    folder=next(root/'rollouts'/s['label']/'formal/A' for s in json.loads((root/'candidates.json').read_bytes())
                if s['step']==44000 and s['budget']==4)
    for seed in json.loads(sys.argv[4])[int(sys.argv[2])::int(sys.argv[3])]:
        with contextlib.redirect_stdout(io.StringIO()):
            record=one(sim,folder,seed,Arm,sys.argv[5] if len(sys.argv)>5 else 'direct')
        print('C140 '+json.dumps([seed,record]),flush=True)
        gc.collect()
    os._exit(0)
