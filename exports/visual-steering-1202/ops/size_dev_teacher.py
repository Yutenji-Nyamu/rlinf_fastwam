"""Official size-ranking stages and their per-action semantic labels, for offline teacher use."""
import json
from copy import copy
from pathlib import Path

import numpy as np

NAMES = ("large", "middle", "small")
SLOTS = ("leftmost", "middle", "rightmost")
ARMS = ("left","right")


class _Succeeded(Exception):
    """The official success check was reached mid-move."""


class _CountTicks:
    def __init__(self, scene):
        self.scene=scene
        self.ticks=0

    def step(self):
        self.scene.step()
        self.ticks+=1

    def __getattr__(self,name):
        return getattr(self.scene,name)

class StageFailure(Exception):
    """The native teacher attempted a stage and failed its motion/contact/goal predicate."""


def cube_grasp_frame(actor):
    """Re-index a resting cube's equivalent faces for the official grasp and place routines."""
    local_up = actor.get_pose().to_transformation_matrix()[2, :3]
    axis = int(np.argmax(np.abs(local_up)))
    if abs(local_up[axis]) < .94 or (axis == 2 and local_up[axis] > 0):
        return actor
    z = np.eye(3)[axis] * np.sign(local_up[axis])
    x = np.eye(3)[1 if axis == 0 else 0]
    symmetry = np.column_stack((x, np.cross(z, x), z))
    # A shallow wrapper shares the real rigid body. Only its lookup tables change.
    view = copy(actor)
    view.config = dict(actor.config)
    scale = np.asarray(view.config['scale'], dtype=float)
    for field in ('contact_points_pose', 'functional_matrix'):
        points = np.asarray(actor.config[field], dtype=float).copy()
        points[:, :3, :3] = symmetry @ points[:, :3, :3]
        points[:, :3, 3] = ((points[:, :3, 3] * scale) @ symmetry.T) / scale
        view.config[field] = points.tolist()
    return view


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


def temporary_slots(i, xyz, original, targets, arm):
    """Clear table positions for breaking an occupied-slot cycle, including the holding arm's side."""
    radii=np.clip(original[:,2]-targets[:,2],.016,.035)
    x=float(xyz[i,0])
    row_y=float(np.mean(targets[:,1]))
    preferred_x=.105 if arm=="right" else -.105
    # Preserve the established slot first, then consider the other side of the row
    # and the workspace on the same side as the arm that is actually holding the cube.
    for stage_x in dict.fromkeys((x,preferred_x,(x+preferred_x)/2)):
        for offset in (.115,-.115,.15,-.15):
            xy=np.array([stage_x,row_y+offset])
            if not (-.26 < xy[1] < .065 and -.25 < xy[0] < .25):
                continue
            others_clear=all(j==i or np.linalg.norm(point[:2]-xy)>radii[i]+radii[j]+.008
                             for j,point in enumerate(xyz))
            goals_clear=all(np.linalg.norm(point[:2]-xy)>radii[i]+radii[j]+.008
                            for j,point in enumerate(targets))
            if others_clear and goals_clear:
                slot=targets[i].copy()
                slot[:2]=xy
                yield slot


def next_placement(xyz, original, targets, order, held=()):
    """Finish the held cube first. If its final slot is occupied, use a free table position."""
    radii=np.clip(original[:,2]-targets[:,2],.016,.035)
    pending=[i for i in order if i in held or np.linalg.norm(xyz[i,:2]-targets[i,:2])>=.022 or
             abs(xyz[i,2]-original[i,2])>=.016]
    if not pending:return None
    options=[i for i in pending if i in held] or pending
    for i in options:
        if all(j==i or np.linalg.norm(point[:2]-targets[i,:2])>radii[i]+radii[j]+.008
               for j,point in enumerate(xyz)):
            return i,targets[i].copy(),False
    i=options[0]
    arm=held.get(i) if i in held else ("left" if xyz[i,0]<0 else "right")
    for slot in temporary_slots(i,xyz,original,targets,arm):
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
        self.cube_frames={}

    def xyz(self):
        return np.stack([getattr(self.task,f"block{i}").get_pose().p.copy() for i in range(1,4)])

    def execute_official(self, command, other=None):
        """Execute RoboTwin's original velocities and physics ticks, storing its demo-rate QPOS pairs."""
        from robots.robotwin.recovery_capture import capture_before, record_step
        clock=_CountTicks(self.task.scene)
        previous_tick=0
        before=capture_before(self.env,self.sub,self.camera)
        def sample():
            nonlocal previous_tick,before
            if clock.ticks==previous_tick:
                return
            previous_tick=clock.ticks
            count=int(self.task.take_action_cnt)
            if self.task.step_lim is not None and count>=self.task.step_lim:
                raise StageFailure(f"Native task reached its {count}-action limit")
            after=self.env._robot_state(self.sub)
            self.task.take_action_cnt=count+1
            self.task.eval_success=bool(self.task.check_success())
            record_step(self.attempt/"native_steps",self.active,count,before,after["qpos_target14"],
                        after,self.env._episode_status(self.sub))
            if self.task.eval_success:
                raise _Succeeded
            opening=after[self.active["arm"]+"_gripper"]
            if self.active["stage"]=="grasp_actor" and opening<=.5:
                self.active["source_xyz"]=None
            if self.active["stage"]=="place_actor" and opening>.5:
                self.active["target_xyz"]=None
            before=capture_before(self.env,self.sub,self.camera)

        # demo_clean records every 15 simulation ticks. The official move also
        # samples its endpoints. Ignore duplicate callbacks at the same tick.
        task=self.task
        take_picture,frequency,planning=task._take_picture,task.save_freq,task.need_plan
        task.scene,task._take_picture,task.save_freq,task.need_plan=clock,sample,15,True
        try:
            try:
                ok=task.move(command,other) if other is not None else task.move(command)
                sample()
            except _Succeeded:
                return
        finally:
            task.scene,task._take_picture,task.save_freq,task.need_plan=clock.scene,take_picture,frequency,planning
        if not ok or not self.task.plan_success:
            raise StageFailure(f"Planning failed at {self.active['block']}/{self.active['arm']}/{self.active['stage']}")

    def run_stage(self,arm,name,action,**kwargs):
        from robotwin.envs.utils import ArmTag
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
            self.task.plan_success=True
            options=dict(kwargs.get("options",{}))
            if "target_pose" in kwargs:
                options["target_pose"]=kwargs["target_pose"]
            actor=[self.cube_frames[kwargs['actor']]] if 'actor' in kwargs else []
            command=getattr(self.task,action)(*actor,arm_tag=ArmTag(arm),**options)
            if not command[1]:
                raise StageFailure(f"No official actions for {name}/{arm}/{action}")
            other=None
            clear=kwargs.get("clear_arm")
            if clear is not None and clear!=arm:
                other=self.task.back_to_origin(arm_tag=ArmTag(clear))
            self.execute_official(command,other)
        except (AssertionError,ValueError,RuntimeError) as error:
            if ("target_pose cannot be None" in str(error) or
                    "native expert produced no actions" in str(error)):
                raise StageFailure(f"{name}/{arm}/{action}: {error}") from error
            raise
        end=int(self.task.take_action_cnt)-self.start
        if end>start:
            self.spans.append([start,end])

    def grasp(self, name, actor, arm, contact, occupied, clear=None):
        """Try another official contact after a failed approach while the cube stays undisturbed."""
        ids=[i for i,_ in getattr(self.task,actor).iter_contact_points()]
        arms=[arm]+[a for a in ARMS if a!=arm and a not in occupied]
        initial=self.xyz()
        tried=[]
        for side in arms:
            choices=dict.fromkeys(([contact] if side==arm and contact>=0 else [])+[-1,*ids])
            for index in choices:
                options={"pre_grasp_dis":.09}
                if index>=0:
                    options["contact_point_id"]=[index]
                start=self.task.take_action_cnt
                try:
                    self.run_stage(side,name,"grasp_actor",actor=actor,options=options,clear_arm=clear)
                    return side
                except StageFailure as error:
                    if self.task.take_action_cnt!=start:
                        if (self.env._robot_state(self.sub)[side+"_gripper"]<=.8 or
                                max(np.linalg.norm(self.xyz()-initial,axis=1))>.015):
                            raise
                    tried.append(f"{side}/{index}: {error}")
        raise StageFailure("No reachable official grasp: "+" | ".join(tried))

    def place(self, i, actor, arm, original):
        from robots.robotwin.expert_stages import native_finger_contacts
        options={"functional_point_id":0,"pre_dis":.09,"dis":.02,"constrain":"align"}
        candidates=[self.current_goal]
        if self.temporary:
            candidates.extend(slot for slot in temporary_slots(i,self.xyz(),original,self.targets,arm)
                              if not np.allclose(slot,self.current_goal))
        for goal in candidates:
            self.current_goal=goal
            start=int(self.task.take_action_cnt)
            try:
                self.run_stage(arm,NAMES[i],"place_actor",actor=actor,target_pose=goal.tolist(),options=options)
                return
            except StageFailure:
                if not self.temporary or self.task.take_action_cnt!=start:
                    raise
                if not native_finger_contacts(self.task,actor,arm)["holding_contact"]:
                    raise
                with (self.attempt/"unreachable-slots.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(step=start,arm=arm,block=NAMES[i],xyz=goal[:3].tolist()))+"\n")
        raise StageFailure(f"No reachable clear temporary slot for {NAMES[i]}/{arm}")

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
        failed_lifts={}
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
            self.cube_frames[actor] = cube_grasp_frame(getattr(self.task, actor))
            arm=held.get(i,"left" if xyz[i,0]<0 else "right")
            if name==preferred and i not in held and self.override.get("arm") in ARMS:
                arm=self.override["arm"]
            failed_side=failed_lifts.get(i)
            if i not in held and failed_side:
                arm=next(side for side in ARMS if side!=failed_side)
            check_lift=False
            first_span=len(self.spans)
            if i not in held:
                contact=self.override.get("contact_id",-1) if name==preferred else -1
                unavailable=set(held.values()) | ({failed_side} if failed_side else set())
                arm=self.grasp(name,actor,arm,contact,unavailable,clear=prev if prev not in held.values() else None)
                if self.task.eval_success:return
                check_lift=not native_finger_contacts(self.task,actor,arm)["holding_contact"]
            height=self.xyz()[i,2]
            if check_lift or height-original[i,2]<.055:
                already_lifted=max(0.,float(height-original[i,2])) if i in held else 0.
                try:
                    steps=self.task.take_action_cnt
                    self.run_stage(arm,name,"move_by_displacement",options={"z":max(.02,.07-already_lifted)})
                except StageFailure:
                    # A confirmed, elevated grasp can go straight to the official pre-place approach.
                    if self.task.take_action_cnt!=steps or already_lifted<.04:
                        raise
                if self.task.eval_success:return
                rise=self.xyz()[i,2]-height
                if i not in held and rise<.02 and (check_lift or abs(self.xyz()[i,2]-original[i,2])<.016):
                    other=next(side for side in ARMS if side!=arm)
                    if failed_side or other in held.values() or abs(self.xyz()[i,2]-original[i,2])>=.016:
                        raise StageFailure(f"{name}/{arm}: cube rose only {rise:.3f} m during the official lift")
                    self.run_stage(arm,name,"open_gripper")
                    if self.task.eval_success:return
                    del self.spans[first_span:]
                    with (self.attempt/"failed-lifts.jsonl").open("a") as stream:
                        stream.write(json.dumps(dict(block=name,arm=arm,rise_m=float(rise),retry_arm=other))+"\n")
                    failed_lifts[i]=arm
                    prev=arm
                    continue
            self.place(i,actor,arm,original)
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
