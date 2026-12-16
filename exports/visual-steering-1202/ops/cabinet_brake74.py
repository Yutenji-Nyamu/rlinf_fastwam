import sys,os
from pathlib import Path
from collections import Counter
import json,numpy as np
replay=Path(__file__).with_name('cabinet_cpu_replay.py')
api=dict(__name__='__main__',__file__=str(replay))
exec(compile(replay.read_text().split('if __name__=="__main__":')[0],str(replay),'exec'),api)
api['enable']()

H=Path(sys.argv[1])
seed=int(sys.argv[2])
tag=sys.argv[3]
a=api["EVALUATION"]/("cabinet-"+tag+"-cabinet-train-origin192-v1/formal/A")/f"seed-{seed}"
data=np.load(a/'scorer.npz')['step_xyz_tcp_grip_qpos']
alert=json.loads((a/'slot-events.json').read_text())['events'][0]
assert alert['kind']=='off_table'
step=alert['at']
cmds=np.concatenate([np.load(a/f"input-{j:04d}.npz")['actions'] for j in range(0,step+15,50)])
out=[]
for lead in (0,1,2,4):
    stop=step-lead
    ep=api["restore"](seed)
    task=ep.task
    start=api["points"](task)[0].copy()
    err=0
    history=[]
    for i,cmd in enumerate(cmds[:stop+14],1):
        action=cmd.astype(np.float64)
        # Hold the left side at its last issued command, no other edits.
        if i>stop:action[:7]=cmds[stop-1,:7]
        task.take_action(action,action_type='qpos')
        state=ep.env._robot_state(ep.sub)
        xyz=api["points"](task)
        if i<=stop:
            row=np.r_[xyz.ravel(),state['left_tcp_pose'][:3],state['right_tcp_pose'][:3],state['left_gripper'],state['right_gripper'],state['qpos_target14']]
            err=max(err,float(np.max(np.abs(row-data[i-1,1:]))))
        history.append([float(np.linalg.norm(xyz[0,:2]-start[:2])),float(xyz[0,2]-start[2])])
    assert err<1.e-5
    out.append(dict(lead=lead,stop=stop,error=err,dx_at=history[stop-1][0],dx_end=history[-1][0],min_dz=min(v[1]for v in history),fallen=min(v[1]for v in history)<-.10))
(H/f'brake74-{tag}-{seed}.json').write_text(json.dumps(out))
print(seed,out,flush=True)
os._exit(0)
