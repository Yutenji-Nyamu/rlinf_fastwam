"""Extra coverage outside the eval bank. Execute recorded actions without screening or a policy."""
from cabinet_experiment import read,save,B,TASK,LANG,native_configuration
from size_solver_cache import enable
from cabinet_slots import CabinetSlots
from size_eval_episode import points
from robots.robotwin.rlinf_env import RoboTwinAgentEnv
from robotwin.envs.put_object_cabinet import put_object_cabinet
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import os,sys

def run(j,mode):
    enable()
    e=read(LANG)[j]
    dst=B/"size-ranking-1207/physical-replay"
    seed=e["seed"]
    task=put_object_cabinet()
    cfg=native_configuration(TASK)
    task.setup_demo(now_ep_num=seed,seed=seed,is_test=True,**cfg)
    task.step_lim=700
    task.run_steps=task.reward_step=0
    sub=SimpleNamespace(task=task)
    meta=task.get_info()
    router=CabinetSlots(task,meta["{a}"],True)
    cmd=np.load(B/f"size-ranking-1207/cabinet-priority/pilot-{j}/actions.npy").copy()
    arm=int(router.arm=="right")
    if mode=="empty":cmd[:,6+7*arm]=1.
    if mode=="miss":cmd[:,13-7*arm]=1.
    if mode=="drop":cmd[86:,6+7*arm]=1.
    if mode=="offset":
        cmd[15:,7*arm]+=.055
    out=[]
    for t,a in enumerate(cmd,1):
        task.take_action(a.astype(np.float64),action_type="qpos")
        v=RoboTwinAgentEnv._robot_state(None,sub);xyz=points(task)
        router.update(t,xyz,None,v)
        out.append([t,*xyz.ravel(),*v["left_tcp_pose"][:3],*v["right_tcp_pose"][:3],v["left_gripper"],v["right_gripper"]])
        if task.eval_success:break
    item=dict(episode=j,seed=seed,variant=mode,steps=len(out),expected=e["params"],observed=meta,
              win=bool(task.eval_success),events=router.events,active=router.active,
              pinch=bool(np.any(np.array(router.contacts)[:,0]==3)),
              travel_mm=round(float(1000*(router.origin[1]-np.min(np.asarray(out)[:,5]))),2))
    np.savez_compressed(dst/f"{mode}-{j}.npz",state=out,contacts=router.contacts,origin=router.origin,offset=router.relative)
    save(dst/f"{mode}-{j}.json",item)
    print(item,flush=True)

if __name__=="__main__":
    run(int(sys.argv[1]),sys.argv[2])
    os._exit(0)
