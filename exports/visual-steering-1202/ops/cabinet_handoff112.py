"""Intervene on the routed prefix; stop before the first model prediction on a new state."""
import json
import numpy as np
from cabinet_route112 import Drawer112,forecast
from cabinet_release75 import action_plan


def trial112(sim,item,dst,reference,ref_x,cal):
    f=dst/f'seed-{item}'
    ep=sim['restore'](item)
    task=ep.task
    p=lambda:sim['points'](task).copy()
    state=lambda:ep.env._robot_state(ep.sub)
    rt=Drawer112(task,item,predict=lambda s,a:forecast(sim,s,a))
    old=action_plan(f)
    meta=sim['read'](f/'slot-events.json')
    with np.load(f/'scorer.npz')as d:truth=d['step_xyz_tcp_grip_qpos']
    current=0
    for row in map(json.loads,(f/'chunks.jsonl').read_bytes().splitlines()):
        assert row['start']==current and row['route']==rt.keys()
        with np.load(f/f'input-{current:04}.npz')as d:chunk=d['actions'].copy()
        if current in (0,50):
            rt.plan(current,p(),state(),chunk)
        else:
            # A later original carry alert is only read on an identical state and original action sequence.
            rt.alarm=next((x['alert'] for x in meta['checks']if x['start']==current),None)
        for i,a in enumerate(chunk[:row['end']-current]):
            task.take_action(a.astype(np.float64),action_type='qpos')
            current+=1
            assert np.max(abs(p().ravel()-truth[current-1,1:7]))<1e-5
            change=rt.after(current,p(),state(),a,chunk[i+1:])
            if rt.brake is not None:
                prior=p()[0]
                prior_z=state()['left_tcp_pose'][2]
                cmd=np.zeros((50,14))
                rt.plan(current,p(),state(),cmd)
                shifts=[]
                for j,move in enumerate(cmd,1):
                    task.take_action(move.astype(np.float64),action_type='qpos')
                    shifts.append(float(np.linalg.norm(p()[0,:2]-prior[:2]))*1000)
                    if rt.after(current+j,p(),state(),move,cmd[j:]):break
                assert j==16 and rt.keys()==['prevent','task'] and rt.brake is None
                return dict(seed=item,cut=current,request=current+j,route=rt.keys(),
                     actual_mm=round(max(shifts),4),prior_mm=round(float(np.max(np.linalg.norm(truth[current:current+j,1:3]-prior[:2],axis=1))*1000),4),
                     lift_wrist_mm=round(float(1000*(state()['left_tcp_pose'][2]-prior_z)),3),
                     delta_object_z_mm=round(float(1000*(p()[0,2]-prior[2])),3),events=rt.events)
            if change:break
        assert current==row['end']
    return dict(seed=item,unaltered=True,steps=current,win=bool(task.eval_success),events=rt.events)


if __name__=='__main__':
    import json,sys,os
    from cabinet_preview75 import api
    sim=api()
    dest=sim['EVALUATION']/'cabinet-joint93-mix108b-36000-40000-34500-cabinet-train-origin192-v1/formal/A'
    items=[281,877,70,964,819]
    for item in items[int(sys.argv[1])::int(sys.argv[2])]:
        print(json.dumps(trial112(sim,item,dest,None,None,None)),flush=True)
    os._exit(0)
