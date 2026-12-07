"""Official size-ranking stages and their per-action semantic labels, for offline teacher use."""
import json
from pathlib import Path

import numpy as np

NAMES = ("large", "middle", "small")
SLOTS = ("leftmost", "middle", "rightmost")
ARMS = ("left","right")

class StageFailure(Exception):
    """The native teacher attempted a stage and failed its motion/contact/goal predicate."""


def choose_layout(xyz, original, goals):
    """Retain clean placements in the centre when an anchored row can be completed."""
    candidates = [(goals.copy(), 0)]
    for i in range(3):
        anchor = xyz[i]
        # Exclude blocks at their reset locations, in a stack, or away from the central workspace.
        if (abs(anchor[0]) > .19 or not -.24 < anchor[1] < -.07 or
                abs(anchor[2]-original[i,2]) > .016 or np.linalg.norm(anchor[:2]-original[i,:2]) < .035):
            continue
        pose = goals.copy()
        pose[:,:2] += anchor[:2]-goals[i,:2]
        if np.max(np.abs(pose[:,0])) <= .24:
            candidates.append((pose,i+1))
    def score(candidate):
        pose, order = candidate
        distances = np.linalg.norm(xyz[:,:2]-pose[:,:2],axis=1)
        at_slot = (distances < .022) & (np.abs(xyz[:,2]-original[:,2]) < .016)
        return (int(sum(at_slot)), -float(np.minimum(distances,.3).sum()), -order)
    return max(candidates,key=score)[0]


def next_placement(xyz, original, targets, order, held=()):
    """An occupied final slot creates a dependency. Break a complete cycle with a free table slot."""
    radii=np.clip(original[:,2]-targets[:,2],.016,.035)
    def free(i,xy,points):
        return all(j==i or np.linalg.norm(point[:2]-xy)>radii[i]+radii[j]+.008
                   for j,point in enumerate(points))
    pending=[i for i in order if i in held or np.linalg.norm(xyz[i,:2]-targets[i,:2])>=.022 or
             abs(xyz[i,2]-original[i,2])>=.016]
    if not pending:return None
    options=[i for i in pending if i in held] or pending
    for i in options:
        if free(i,targets[i,:2],xyz):
            return i,targets[i].copy(),False
    i=options[0]
    for side in (1,-1):
        for dy in (.115,.15):
            slot=targets[i].copy()
            slot[:2]=[xyz[i,0],np.mean(targets[:,1])+dy*side]
            if -.26<slot[1]<.065 and free(i,slot[:2],xyz) and free(i,slot[:2],targets):
                return i,slot,True
    raise StageFailure("Every remaining goal is occupied and no clear temporary slot was found")


class SizeTeacher:
    def __init__(self,env,sub,camera,initial,attempt,override=None):
        self.env,self.sub,self.task,self.camera=env,sub,sub.task,camera
        self.initial,self.attempt=initial,attempt
        self.start=None
        self.spans=[]
        self.targets=None
        self.active=None
        self.override=override or {}

    def xyz(self):
        return np.stack([getattr(self.task,f"block{i}").get_pose().p.copy() for i in range(1,4)])

    def step(self,action):
        from robots.robotwin.recovery_capture import capture_before, record_step
        count=int(self.task.take_action_cnt)
        if self.task.step_lim is not None and count>=self.task.step_lim:
            raise StageFailure(f"Native task reached its {count}-action limit before completing the row")
        before=capture_before(self.env,self.sub,self.camera)
        self.task.take_action(action.astype(np.float64), action_type="qpos")
        if self.task.take_action_cnt != count+1:
            raise RuntimeError("Official command produced no native action")
        record_step(self.attempt/"native_steps",self.active,count,before,action,
                    self.env._robot_state(self.sub),self.env._episode_status(self.sub))

    def run_stage(self,arm,name,action,**kwargs):
        from robots.robotwin.expert_stages import native_stage
        i=NAMES.index(name)
        goal=getattr(self,"current_goal",None)
        target=(self.targets[i] if goal is None else goal)[:3].tolist()
        source=self.xyz()[i].tolist() if action=="grasp_actor" else None
        slot="temporary clear table" if getattr(self,"temporary",False) else SLOTS[i]
        text={"open_gripper":f"Open the empty {arm} gripper before the next correction.",
              "grasp_actor":f"Grasp the {name} block with the {arm} gripper for the {slot} position.",
              "move_by_displacement":f"Lift the {name} block with the {arm} gripper toward the {slot} position.",
              "place_actor":f"Move the {name} block to the {slot} position of the row and release it.",
              "back_to_origin":f"Retract the empty {arm} gripper to clear the next grasp."}[action]
        if kwargs.get("options",{}).get("move_axis")=="arm":
            text=f"Withdraw the {arm} gripper after releasing the {name} block."
            target=None
        if action in ("back_to_origin","open_gripper"):
            target=None
        self.active=dict(phase="teacher",task_name="blocks_ranking_size",task_config="demo_clean",seed=self.initial["seed"],
                         original_instruction=self.initial["goal"],instruction=text,instruction_source="native_expert_stage",
                         arm=arm,block=name,stage=action,source_xyz=source,target_xyz=target)
        start=int(self.task.take_action_cnt)-self.start
        try:
            moves=native_stage(self.task,arm,action,**kwargs)
        except (AssertionError,ValueError,RuntimeError) as error:
            if ("target_pose cannot be None" in str(error) or
                    "native expert produced no actions" in str(error)):
                raise StageFailure(f"{name}/{arm}/{action}: {error}") from error
            raise
        offset=0 if arm=="left" else 7
        for move in moves:
            if move["kind"]=="grip":
                initial=self.env._robot_state(self.sub)[f"{arm}_gripper"]
                path=np.linspace(initial,move["value"],11)[1:]
            else:
                planner=getattr(self.task.robot,f"{arm}_plan_path")
                options={"constraint_pose":move["constraint"]} if move.get("constraint") is not None else {}
                result=planner(move["pose"],**options)
                if result.get("status")!="Success" or not len(result.get("position",[])):
                    raise StageFailure(f"Planning failed at {name}/{arm}/{action}: {result.get('status')}")
                path=result["position"]
            for point in path:
                q=np.array(self.env._robot_state(self.sub)["qpos_target14"],dtype=np.float64,copy=True)
                if move["kind"]=="grip":
                    q[offset+6]=point
                else:
                    q[offset:offset+6]=point
                self.step(q)
                if move["kind"]=="grip":
                    amount=self.env._robot_state(self.sub)[f"{arm}_gripper"]
                    if action=="grasp_actor" and amount<=.5:self.active["source_xyz"]=None
                    if action=="place_actor" and amount>.5:self.active["target_xyz"]=None
                if self.task.eval_success:
                    break
            if self.task.eval_success:
                break
        end=int(self.task.take_action_cnt)-self.start
        if end>start:
            self.spans.append([start,end])

    def grasp(self, name, actor, arm, contact, occupied):
        """Choose another official contact or free hand only while no action has been issued."""
        ids=[i for i,_ in getattr(self.task,actor).iter_contact_points()]
        arms=[arm]+[a for a in ARMS if a!=arm and a not in occupied]
        start=self.task.take_action_cnt
        tried=[]
        for side in arms:
            choices=dict.fromkeys(([contact] if side==arm and contact>=0 else [])+[-1,*ids])
            for index in choices:
                options={"pre_grasp_dis":.09}
                if index>=0:
                    options["contact_point_id"]=[index]
                try:
                    self.run_stage(side,name,"grasp_actor",actor=actor,options=options)
                    return side
                except StageFailure as error:
                    if self.task.take_action_cnt!=start:
                        raise
                    tried.append(f"{side}/{index}: {error}")
        raise StageFailure("No reachable official grasp before movement: "+" | ".join(tried))

    def complete(self):
        from robots.robotwin.expert_stages import native_finger_contacts
        self.start=int(self.task.take_action_cnt)
        xyz=self.xyz()
        original=np.asarray(self.initial["xyz"])
        goals=np.stack([getattr(self.task,f"block{i}_target_pose") for i in range(1,4)])
        self.targets=goals if self.override.get("use_seeded_slots") else choose_layout(xyz,original,goals)
        held = {}
        for arm in ARMS:
            touched=[i for i in range(3) if native_finger_contacts(self.task,f"block{i+1}",arm)["holding_contact"]]
            if len(touched)>1:
                raise StageFailure(f"Ambiguous double contact in {arm} gripper")
            if touched:
                if touched[0] in held:
                    raise StageFailure("Both arms contact the same cube")
                held[touched[0]]=arm
        preferred=self.override.get("block")
        ordered=([NAMES.index(preferred)] if preferred in NAMES else [])+[2,1,0]
        order=list(dict.fromkeys([*held,*ordered]))
        prev=None
        for arm in ARMS:
            if arm not in held.values() and self.env._robot_state(self.sub)[f"{arm}_gripper"]<.8:
                self.run_stage(arm,NAMES[order[0]],"open_gripper")
                if self.task.eval_success:return
        for _ in range(6):
            xyz=self.xyz()
            next_move=next_placement(xyz,original,self.targets,order,held)
            if next_move is None:break
            i,self.current_goal,self.temporary=next_move
            name=NAMES[i]
            actor=f"block{i+1}"
            arm=held.get(i,"left" if xyz[i,0]<0 else "right")
            if name==preferred and i not in held and self.override.get("arm") in ARMS:
                arm=self.override["arm"]
            if prev and prev!=arm and prev not in held.values():
                self.run_stage(prev,name,"back_to_origin")
                if self.task.eval_success:return
            if i not in held:
                contact=self.override.get("contact_id",-1) if name==preferred else -1
                arm=self.grasp(name,actor,arm,contact,held.values())
                if self.task.eval_success:return
                if not native_finger_contacts(self.task,actor,arm)["holding_contact"]:
                    raise StageFailure(f"Official grasp did not establish bilateral contact on {name}")
            if self.xyz()[i,2]-original[i,2]<.055:
                self.run_stage(arm,name,"move_by_displacement",options={"z":.07})
                if self.task.eval_success:return
            self.run_stage(arm,name,"place_actor",actor=actor,target_pose=self.current_goal.tolist(),
                           options={"functional_point_id":0,"pre_dis":.09,"dis":.02,"constrain":"align"})
            if self.task.eval_success:return
            held.pop(i,None)
            self.run_stage(arm,name,"move_by_displacement",options={"z":.07,"move_axis":"arm"})
            if self.task.eval_success:return
            prev=arm


def export_labels(attempt, dest, meta):
    from PIL import Image
    from export_recovery_example import read_records
    from visual_guidance import render_guidance
    records=read_records(attempt/"native_steps",teacher_only=True)
    dest.mkdir()
    with (dest/"samples.jsonl").open("w",encoding="utf8") as stream:
        for idx,(row,path) in enumerate(records):
            if row["before_action_count"]!=meta["prefix"]+idx:
                raise ValueError("Correction action continuity mismatch")
            with np.load(path,allow_pickle=False) as z:
                head=z["head"]
                events=[]
                for kind in ("source","target"):
                    xyz=row[kind+"_xyz"]
                    if xyz is None:continue
                    cv=(z["head_extrinsic_cv"]@np.r_[xyz,1])[:3]
                    if cv[2]<=0:raise ValueError("Teacher goal behind head camera")
                    uv=z["head_intrinsic_cv"]@cv
                    events.append(dict(kind=kind,arm=row["arm"],uv=(uv[:2]/uv[2]).tolist()))
                guide=dict(schema="gr00t2-points-v1",event_points=events,frame_id=idx)
                sample=dict(phase="teacher",frame_index=idx,training_text=row["original_instruction"]+"\nCurrent instruction: "+row["instruction"],
                            action=z["action14"].tolist(),guidance=guide,stage=row["stage"],block=row["block"],
                            episode_status_after_action=row["episode_status"])
                sample["observation.state"]=z["qpos_target14"].tolist()
                marked=render_guidance(head,guide)
                for cam,img in (("high",marked),("left_wrist",z["left_wrist"]),("right_wrist",z["right_wrist"])):
                    name=f"{idx:05}-{cam}.png"
                    Image.fromarray(img).save(dest/name)
                    sample["observation.images.cam_"+cam]=name
                stream.write(json.dumps(sample,allow_nan=False)+"\n")
    (dest/"episode.json").write_text(json.dumps(dict(task_name="blocks_ranking_size",seed=meta["seed"],
       frames=len(records),native_success=True,supervision="teacher_only",samples="samples.jsonl",
       original_eval=meta["source"],prefix_frames=meta["prefix"])))
