from cabinet_preview75 import api
from cabinet_release75 import action_plan
from pathlib import Path
import json,sys,os,numpy as np
sim=api()
from cabinet_slot1_review import FirstFault
from cabinet_regrasp_teacher import top_contacts
task,seed,arm,cut=sys.argv[1:]
cut=int(cut);seed=int(seed)
p=sim['EVALUATION']/f'cabinet-{arm}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
ep=sim['restore'](seed)
t=ep.task
xyz=sim['points']
origin=xyz(t).copy()
watch=FirstFault(origin[0]);contacts=sim['touched'](t,[t.object,t.cabinet])
ref=np.load(p/'scorer.npz')['step_xyz_tcp_grip_qpos']
err=0.
for step,cmd in enumerate(action_plan(p)[:cut],1):
    t.take_action(cmd.astype(np.float64),action_type='qpos')
    state=ep.env._robot_state(ep.sub)
    x=xyz(t)
    err=max(err,float(abs(x.ravel()-ref[step-1,1:7]).max()))
    watch.update(step,x[0],x[1],state['left_tcp_pose'][:3],state['left_gripper'],contacts()[0,0]==3)
try:
    top_contacts(t.object);top=True
except ValueError:top=False
out=dict(alert=watch.alert,step=step,err=err,height=float(x[0,2]-origin[0,2]),grip=float(state["left_gripper"]),top=top)
(sim['B']/f'size-ranking-1207/cabinet-priority/controlled-73/pf75/{task}-{seed}.json').write_text(json.dumps(out))
os._exit(0)
