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


def one(sim, folder, seed, Arm, mode='direct'):
    src=folder/f'seed-{seed}'
    cmds=np.concatenate([np.load(src/f'input-{i:04}.npz')['actions'][:50] for i in (0,50)]).astype(float)
    prior=np.load(src/'scorer.npz')['step_xyz_tcp_grip_qpos']
    ep=sim['restore'](seed)
    task=ep.task
    probe=sim['touched'](task,[task.object,task.cabinet])
    arm=Arm(task.robot,'left')
    start=sim['points'](task)[0].copy()
    initial_quat=task.object.get_pose().q.copy()
    first=json.loads((src/'chunks.jsonl').read_bytes().splitlines()[0])
    q0=next(g['values'] for g in first['gar']['goals'] if g['role']=='pick')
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
    assert gap>.05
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
