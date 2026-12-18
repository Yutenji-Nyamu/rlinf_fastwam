"""Right-arm opening primitive. Track one reference relative to the drawer using IK."""
import numpy as np
from drawer_tools import functions

def right_open(robot,center_x,ref_center_x,reference):
    """reference: 14-D demonstration 0. Hold the left side separately."""
    fk,solve=functions(robot)
    right=np.asarray(reference,float)[54:193,7:].copy()
    if right.shape!=(139,7):raise ValueError("expected complete reference")
    ts=np.unique(np.r_[np.arange(0,139,6),138])
    dx=center_x-ref_center_x
    corrections=[]
    for t in ts:
        q=right[t,:6]
        target=fk('right',q)
        target[0]+=dx*min(t/46.,1.)
        q2=solve('right',target,q)
        if np.linalg.norm(fk('right',q2)[:3]-target[:3])>.001:raise ValueError("IK failed")
        corrections.append(q2-q)
    for j,d in enumerate(zip(*corrections)):
        right[:,j]+=np.interp(np.arange(len(right)),ts,d)
    return right

def trial(api,seed,reference,ref_x,folder,calibration):
    from vision107 import DrawerRGB
    import io,json,contextlib
    ep=api['restore'](seed)
    task=ep.task
    initial=api['points'](task)
    target=initial[1,0]
    if calibration is not None:
        cam=json.loads((folder/'initial.json').read_bytes())['camera']
        with np.load(folder/'input-0000.npz') as x:
            target=DrawerRGB(x['head'],cam,calibration).initial[0]
    bits=api['touched'](task,[task.object,task.cabinet])
    q=np.array(ep.env._robot_state(ep.sub)['qpos_target14'],float)
    cmds=right_open(task.robot,target,ref_x,reference)
    contact=0
    for v in cmds:
        q[7:]=v
        with contextlib.redirect_stdout(io.StringIO()):
            task.take_action(q.copy(),action_type='qpos')
        contact+=int(bits()[1,1]==3)
    travel=initial[1,1]-api['points'](task)[1,1]
    return dict(seed=int(seed),x_error_mm=round(float(1000*(target-initial[1,0])),3),
        grip_steps=contact,travel_mm=round(float(travel*1000),3),opened=bool(travel>=.125))

def paired(api,seed,actions,reference,ref_x,folder,calibration):
    """Keep demo left actions, replace the entire right side. One change across all seeds."""
    from vision107 import DrawerRGB
    import io,json,contextlib
    ep=api['restore'](seed)
    task=ep.task
    origin=api['points'](task)
    camera=json.loads((folder/'initial.json').read_bytes())['camera']
    with np.load(folder/'input-0000.npz') as x:
        center_x=DrawerRGB(x['head'],camera,calibration).initial[0]
    cmds=right_open(task.robot,center_x,ref_x,reference)
    q=np.array(ep.env._robot_state(ep.sub)['qpos_target14'],float)
    start=None
    travel=0.
    for i,a in enumerate(actions):
        q[:7]=a[:7]
        if start is None and q[6]<=.5:start=i
        if start is not None:q[7:]=cmds[min(i-start,len(cmds)-1)]
        with contextlib.redirect_stdout(io.StringIO()):
            task.take_action(q.copy(),action_type='qpos')
        xyz=api['points'](task)
        travel=max(travel,origin[1,1]-xyz[1,1])
        if task.eval_success:break
    return dict(seed=seed,right_start=start+1,steps=i+1,opened=bool(travel>=.125),mm=round(float(1000*travel),3),
                ok=bool(task.eval_success),end_mm=np.round(1000*(xyz[0,:2]-xyz[1,:2]),2).tolist())
