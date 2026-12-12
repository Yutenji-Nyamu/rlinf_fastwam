"""Pass recorded QPOS commands through the real evaluator and both prompt switches."""
import sys,os
import numpy as np
from types import SimpleNamespace
from pathlib import Path
from cabinet_experiment import B,DIR,SCREEN,TASK,read,save,digest,training_language
from size_eval_episode import Episode,Pi05VLAClient,points,attach_guidance,policy_input
from cabinet_slots import CabinetSlots

def run(episode):
    work=B/"size-ranking-1207/cabinet-priority"
    item=read(DIR/"training-language.json")[episode]
    seed=item["seed"]
    row=read(SCREEN/f"{seed}.json")
    assert row['status']=='passed'
    entry=dict(text=row["text"],initial_xyz=row["initial_xyz"],episode_info=row["episode_info"],
               expert={k:True for k in ["play_once","plan_success","check_success"]})
    entries={str(seed):entry}
    bank=dict(task=TASK,seeds=[seed],protocol="cabinet-train-origin192-v1",by_seed=entries,
              sha256=digest(entries),runtime_sources=dict(vector_env=row["vector_sha256"]))
    root=work/f"pilot-{episode}"
    manifest=root/"pilot.json"
    save(manifest,bank)
    Pi05VLAClient.validate_contract=lambda self: None
    args=SimpleNamespace(condition="A",output=root/"eval",checkpoint="reset-test",policy_endpoint="http://127.0.0.1:1",
                         instruction_manifest=manifest,screened_reset=True)
    ep=Episode(args,seed)
    router=CabinetSlots(ep.task,entry["episode_info"]["{a}"],True)
    rows=[];marks=[]
    prev=ep.env._robot_state(ep.sub)
    need=True
    actions=np.load(root/"actions.npy")
    print("start",episode,router.arm,router.origin,router.bar,flush=True)
    for j,a in enumerate(actions):
        if need or j%50==0:
            obs,_=ep.observe()
            lang,guide=router.guidance(ep.goal,ep.meta,obs["views"]["head"]["rgb"].shape)
            pack=policy_input(attach_guidance(obs,instruction=lang,guidance=guide))
            marks.append(dict(step=j,route=router.keys(),uv=guide["event_points"]))
        ep.task.take_action(a.astype(np.float64),action_type="qpos")
        state=ep.env._robot_state(ep.sub)
        xyz=points(ep.task)
        need=router.update(j+1,xyz,prev,state)
        prev=state
        rows.append([j+1,*xyz.ravel(),*state["left_tcp_pose"][:3],*state["right_tcp_pose"][:3],state["left_gripper"],state["right_gripper"]])
        if ep.task.eval_success:break
    result=dict(episode=episode,seed=seed,success=bool(ep.task.eval_success),steps=len(rows),
        events=router.events,marks=marks,offset=router.relative.tolist(),arm=router.arm)
    save(root/"result.json",result)
    np.save(root/"state.npy",np.array(rows))
    print("complete",episode,result["success"],len(rows),router.events,flush=True)
    ep.env.offload(clear_cache=True)

if __name__=="__main__":
    for i in sys.argv[1:]:run(int(i))
    os._exit(0)
