"""Exercise the actual action-loop decisions on fixed traces. No new model scores."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from tempfile import TemporaryDirectory
import json,time
import numpy as np
import size_eval_episode as driver
from size_privileged_slots import ReversiblePlacementSlots
from sort_cut_history import read, noise
from size_runtime import B,EVALUATION


def run(folder, seed, deferred):
    src=folder/f"seed-{seed}"
    init,score=read(src/"initial.json"),read(src/"result.json")
    events=read(src/"slot-events.json")["events"]
    chunks=[json.loads(c) for c in (src/"chunks.jsonl").read_bytes().splitlines()]
    with np.load(src/"scorer.npz") as f: xyz=f["step_xyz_tcp_grip_qpos"]
    count=len(xyz)
    t=NS(take_action_cnt=0,eval_success=False)
    def step(action,action_type):
        t.take_action_cnt+=1
        t.eval_success=t.take_action_cnt==count and score["native_success"]
    t.take_action=step
    def state(_):
        if not t.take_action_cnt:
            return dict(left_gripper=init["initial_qpos"][6],right_gripper=init["initial_qpos"][13])
        v=xyz[t.take_action_cnt-1]
        return dict(left_tcp_pose=v[10:13],right_tcp_pose=v[13:16],left_gripper=v[16],right_gripper=v[17],qpos_target14=v[18:])
    def predict(input):
        req=input["_collection_request"]
        return dict(action=np.zeros((50,14)),request=req,batch_id=0)
    rgb=np.zeros((1,1,3),np.uint8)
    def observe(depth=False):
        return {"robot_state":state(None),"views":{"head":{"rgb":rgb}}},None
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        ep=NS(out=d,seed=seed,args=NS(condition="A",output=d,seeds=[seed]),
              slot_scheduler="privileged-placement-v2",task_name=driver.TASK,
              instruction=None,guidance=None,monitor=None,calls=0,step=0,slots=None,
              observe=observe,sub=None,task=t,env=NS(_robot_state=state),policy=NS(predict=predict),
              oracle_slots=ReversiblePlacementSlots(np.asarray(init["xyz"])),geometry=[],limit=1200,
              goal=init["goal"],language_protocol=init["language_protocol"],decisions=[],
              started=time.monotonic(),switch_at_chunk_end=deferred)
        with patch.object(driver,"points",new=lambda task: xyz[task.take_action_cnt-1,1:10].reshape(3,3)):
            driver.Episode._execute(ep,None)
        log=[json.loads(c) for c in (d/"chunks.jsonl").read_bytes().splitlines()]
        assert read(d/"slot-events.json")["events"]==events and t.take_action_cnt==count==score["steps"]
        if not deferred:
            assert [[r[key]for key in ("route","start","end","noise_seed")]for r in chunks]==[[r[key]for key in ("route","start","end","noise_seed")]for r in log]
        else:
            assert [r["start"]for r in log]==list(range(0,count,50))
            assert log[-1]["end"]==count
            for i,c in enumerate(log):
                phase="small"
                for e in events:
                    if e["kind"]=="route" and e["step"]<=c["start"]:phase=e["active"]
                assert c["route"]==(["subtask_"+phase,"task"]if phase else ["task"])
                assert c["noise_seed"]==noise(seed,i+1)
        return len(log)


def test():
    bank=read(B/"public/size-train-origin192-v1.json")
    def pack(obs):return dict(main_images=[0],wrist_images=[0],states=[0])
    out={}
    with patch.object(driver,"attach_guidance",new=lambda obs,**kw:obs),patch.object(driver,"policy_input",new=pack),patch.object(driver.np,"savez_compressed",new=lambda *a,**kw:None):
        for role in ["final","best","early"]:
            folder=EVALUATION/f"slot2-privileged-{role}-train-origin192-v1/formal/A"
            runs=[[run(folder,s,kind)for kind in (False,True)]for s in bank["seeds"]]
            out[role]=dict(n=len(runs),calls_replayed=sum(x[0]for x in runs),calls_same_trace_at_boundary=sum(x[1]for x in runs))
            print(role,out[role],flush=True)
    (B/"public/sort-boundary-loop-1212.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":test()
