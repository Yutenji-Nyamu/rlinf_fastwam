import sys,os
from pathlib import Path
from collections import Counter
import json,numpy as np
replay=Path(__file__).with_name('cabinet_cpu_replay.py')
api=dict(__name__='__main__',__file__=str(replay))
exec(compile(replay.read_text().split('if __name__=="__main__":')[0],str(replay),'exec'),api)
api['enable']()

def path(base,start,bend,clear):
    waypoints=[start,
        [-clear,bend,bend-.05,-1.51,-.02,start[-1]],
        [-.64,bend,bend-.05,-1.46,-.02,start[-1]],
        base[31,:6]]
    action=base.copy()
    for j,values in enumerate(zip(*waypoints)):
        action[:32,j]=np.interp(np.arange(1,33),[0,12,20,32],values)
    assert np.array_equal(action[:,6:],base[:,6:]) and np.array_equal(action[31:],base[31:])
    return action


H=Path(sys.argv[1])
seed=int(sys.argv[2])
arm=sys.argv[3]
assert arm in ('recenter-30000','recenter-35500','recenter-39000','recenter-44500','replan')
src=api['EVALUATION']/f'cabinet-fixed73-{arm}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
cur=json.loads((src/'slot-events.json').read_bytes())['events']
cut=next(r['step']for r in cur if r['kind']=='recenter')
with np.load(src/'scorer.npz') as f:data=f['step_xyz_tcp_grip_qpos']
tape=[]
for c in map(json.loads,(src/'chunks.jsonl').read_text().splitlines()):
    if c['start']>=cut+50:break
    with np.load(src/f"input-{c['start']:04}.npz") as f:tape.extend(f['actions'][:c['end']-c['start']] if c['start']<cut else f['actions'])
assert len(tape)==cut+50
def replay(modified):
    ep=api['restore'](seed)
    task=ep.task
    touch=api['touched'](task,[task.object,task.cabinet])
    err=0; history=[]
    cmds=np.stack(tape)
    extended=False
    for j in range(1,cut+61):
        if j==cut+51:
            x,y=xyz[0,:2]-xyz[1,:2]
            if abs(x)>=.05 or abs(y)>=.05 or state['left_gripper']<=.2:break
            extended=True
        if j>cut+50:
            extra=cmds[cut+49].copy()
            extra[6]=min(1.,extra[6]+.06*(j-cut-50))
            cmds=np.vstack([cmds,extra])
        if j==cut+1 and modified:
            start=task.robot.get_left_arm_real_jointState()[:6]
            cmds[cut:]=path(cmds[cut:],start,1.55,.27)
        task.take_action(cmds[j-1].astype(np.float64),action_type='qpos')
        state=ep.env._robot_state(ep.sub)
        xyz=api['points'](task)
        row=np.r_[xyz.ravel(),state['left_tcp_pose'][:3],state['right_tcp_pose'][:3],state['left_gripper'],state['right_gripper'],state['qpos_target14']]
        if j<=cut:err=max(err,float(abs(row-data[j-1,1:]).max()))
        if j>=cut:
            history.append(dict(t=j-cut,x=round(float(xyz[0,0]-xyz[1,0])*100,2),y=round(float(xyz[0,1]-xyz[1,1])*100,2),
                 z=round(float(xyz[0,2])*100,2),jaw=round(float(row[12]),3),grip=int(touch()[0,0]),win=bool(task.eval_success)))
        if task.eval_success:break
    assert err<1.e-5
    return dict(extended=extended,prefix=err,cut=cut,end=history[-1]['t'],win=history[-1]['win'],history=history)
out={}
for v in ['out0']:
    out[v]=replay(v=='out0')
    (H/f'handoff74-{arm}-{seed}.json').write_text(json.dumps(out))
print(seed,[(k,v['win'])for k,v in out.items()],flush=True)
os._exit(0)
