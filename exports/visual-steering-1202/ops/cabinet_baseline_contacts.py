"""Read-only baseline action replay for gripper and drawer contact attribution."""
import sys,os,json,time
from pathlib import Path
import numpy as np
from types import SimpleNamespace
from cabinet_experiment import B,read
from size_eval_episode import Episode,Pi05VLAClient,points
from size_solver_cache import enable
from cabinet_slots import touched
from size_runtime import EVALUATION
ROOT=EVALUATION/'cabinet-base-cabinet-train-origin192-v1/formal/A'
WORK=B/'size-ranking-1207/cabinet-evidence45'
def main(seed):
    src=ROOT/f"seed-{seed}"
    args=SimpleNamespace(condition="A",output=WORK/'reset',checkpoint="contact-replay",
            policy_endpoint="http://127.0.0.1:1",instruction_manifest=B/"public/cabinet-train-origin192-v1.json",screened_reset=True)
    ep=Episode(args,seed)
    task=ep.task
    contacts=touched(task,[task.object,task.cabinet])
    cabinet=[l.entity for l in task.cabinet.actor.get_links()]
    finger=[[j[0].child_link.entity for j in getattr(task.robot,side+"_gripper")] for side in ("left","right")]
    names={id(e):arm+str(i) for arm,h in zip(('L','R'),finger) for i,e in enumerate(h)}
    obj=getattr(task.object,"actor",task.object)
    print("loaded",seed,[e.name for e in cabinet],flush=True)
    with np.load(src/"scorer.npz")as f:data=f["step_xyz_tcp_grip_qpos"]
    rows=[];diff=[];rot=[];external=[];sep=[]
    for line in (src/"chunks.jsonl").read_text().splitlines():
        ch=json.loads(line)
        with np.load(src/f"input-{ch['start']:04}.npz")as f:actions=f["actions"][:ch['end']-ch['start']]
        for a in actions:
            task.take_action(a.astype(np.float64),action_type="qpos")
            state=ep.env._robot_state(ep.sub)
            actual=np.r_[points(task).ravel(),state["left_tcp_pose"][:3],state["right_tcp_pose"][:3],
                         state["left_gripper"],state["right_gripper"],state["qpos_target14"]]
            diff.append(float(np.abs(actual-data[len(rows),1:]).max()))
            rows.append(contacts())
            rot.append(task.object.get_pose().q)
            sep.append([np.linalg.norm(h[0].pose.p-h[1].pose.p) for h in finger])
            for c in task.scene.get_contacts():
                if not c.points:continue
                x,y=(v.entity for v in c.bodies)
                if y in cabinet:x,y=y,x
                if x not in cabinet or y in cabinet:continue
                other=names.get(id(y),'item' if y==obj else y.name)
                if 'table' in other.lower() or 'ground' in other.lower():continue
                external.append([len(rows),x.name,other])
        if len(rows)%250==0:print(seed,len(rows),max(diff),time.time(),flush=True)
        if max(diff)>1e-5:break
    print('result',seed,len(rows),max(diff),len(external),time.time(),flush=True)
    assert len(rows)==len(data) and max(diff)<=1e-5
    np.savez_compressed(WORK/f"{seed}.npz",mask=rows,error=diff,quat=rot,sep=sep,external=np.array(external,dtype=str))
    ep.env.offload(clear_cache=True)
if __name__=="__main__":
    enable()
    Pi05VLAClient.validate_contract=lambda self:None
    for k in sys.argv[1:]:main(int(k))
    os._exit(0)
