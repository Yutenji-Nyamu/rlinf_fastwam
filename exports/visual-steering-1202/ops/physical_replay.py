"""Replay saved policy actions and read physical finger contacts after each action."""
import json,sys,os
import numpy as np
from types import SimpleNamespace
from pathlib import Path
from cabinet_experiment import B, read, save
from size_eval_episode import Episode,Pi05VLAClient,points
from size_solver_cache import enable

WORK=B/"size-ranking-1207/physical-replay"
SORT=Path("/data2/chenyiteng/results/size-ranking-1207/evaluation96/slot2-privileged-final-train-origin192-v1/formal/A")
from cabinet_slots import touched

def replay(seed):
    dst=WORK/f"sort-{seed}.npz"
    if dst.exists():return
    args=SimpleNamespace(condition="A",output=WORK/"reset",checkpoint="contact-replay",
         policy_endpoint="http://127.0.0.1:1",instruction_manifest=B/"public/size-train-origin192-v1.json",
         screened_reset=True,collect_action_images=False,production_sorting=True)
    ep=Episode(args,seed)
    task=ep.task
    contacts=touched(task,[task.block1,task.block2,task.block3])
    src=SORT/f"seed-{seed}"
    with np.load(src/"scorer.npz")as f:data=f["step_xyz_tcp_grip_qpos"]
    rows=[];diff=[];rot=[]
    for line in (src/"chunks.jsonl").read_text().splitlines():
        ch=json.loads(line)
        with np.load(src/f"input-{ch['start']:04}.npz")as f:
            actions=f["actions"][:ch['end']-ch['start']]
        for action in actions:
            task.take_action(action.astype(np.float64),action_type="qpos")
            state=ep.env._robot_state(ep.sub)
            actual=np.r_[points(task).ravel(),state["left_tcp_pose"][:3],state["right_tcp_pose"][:3],
                         state["left_gripper"],state["right_gripper"],state["qpos_target14"]]
            diff.append(np.abs(actual-data[len(rows),1:]).max())
            rows.append(contacts())
            rot.append([b.get_pose().q for b in (task.block1,task.block2,task.block3)])
        if len(rows)%250==0:print('step',seed,len(rows),max(diff),flush=True)
        if max(diff)>1e-5:break
    print('result',seed,len(rows),max(diff),np.sum(np.asarray(rows)==3),flush=True)
    np.savez_compressed(dst,mask=rows,error=diff,quat=rot)
    ep.env.offload(clear_cache=True)

def drawer(i):
    from cabinet_experiment import LANG,SCREEN
    from cabinet_slots import CabinetSlots
    root=B/'size-ranking-1207/cabinet-priority'/f'pilot-{i}'
    entry=read(LANG)[i]
    seed=entry["seed"]
    e=read(SCREEN/f"{seed}.json")
    assert e["status"]=="passed"
    # Keep the documented scene/arm match and the original arm observations.
    from cabinet_experiment import digest
    entries={str(seed):dict(text=e["text"],initial_xyz=e["initial_xyz"],episode_info=e["episode_info"],
                              expert={k:True for k in ["play_once","plan_success","check_success"]})}
    bank=dict(task="put_object_cabinet",seeds=[seed],protocol="cabinet-train-origin192-v1",by_seed=entries,
              sha256=digest(entries),runtime_sources=dict(vector_env=e["vector_sha256"]))
    manifest=WORK/f'drawer-{i}.json'
    save(manifest,bank)
    args=SimpleNamespace(condition="A",output=WORK/"drawer-reset",checkpoint="contact-replay",
             policy_endpoint="http://127.0.0.1:1",instruction_manifest=manifest,screened_reset=True)
    ep=Episode(args,seed)
    router=CabinetSlots(ep.task,e["episode_info"]["{a}"],True)
    contacts=touched(ep.task,[ep.task.object,ep.task.cabinet])
    seq=np.load(root/'actions.npy')
    rows=[]; masks=[]
    for j,action in enumerate(seq,1):
        ep.task.take_action(action.astype(np.float64),action_type="qpos")
        state=ep.env._robot_state(ep.sub)
        xyz=points(ep.task)
        rows.append([j,*xyz.ravel(),*state["left_tcp_pose"][:3],*state["right_tcp_pose"][:3],
                     state["left_gripper"],state["right_gripper"]])
        masks.append(contacts())
        if ep.task.eval_success:break
    print("drawer",i,ep.task.eval_success,len(rows),np.sum(np.array(masks)==3,axis=0).tolist(),flush=True)
    np.savez_compressed(WORK/f"drawer-{i}.npz",mask=masks,state=rows,offset=router.relative,
                        origin=router.origin,arm=router.arm,success=bool(ep.task.eval_success))

if __name__=='__main__':
    enable()
    Pi05VLAClient.validate_contract=lambda self:None
    if sys.argv[1]=="drawer":drawer(int(sys.argv[2]))
    else:
        for seed in sys.argv[1:]:replay(int(seed))
    os._exit(0)
