"""Right-arm opening primitive. Track one reference relative to the drawer using IK."""
import numpy as np
from drawer_tools import functions

def right_open(robot,center_x,ref_center_x,reference):
    """reference: 14-D demonstration 0. Hold the left side separately."""
    fk,solve=functions(robot)
    right=np.asarray(reference[54:193,7:],float).copy()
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
