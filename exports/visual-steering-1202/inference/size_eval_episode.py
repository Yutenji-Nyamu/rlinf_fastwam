"""Paired native/RPent size-ranking rollouts. Simulator truth is written only to the scorer."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image

from robots.robotwin.env_server import make_env
from robots.robotwin.rlinf_env import _camera_depth, _camera_meta
from robots.robotwin.pi05 import Pi05VLAClient, policy_input
from robots.robotwin.visual_guidance import attach_guidance
from robots.robotwin.agent_tools import retire_executed_points
from rpent.utils.rpc.http_rpc import HttpRpcClient

TASK = "blocks_ranking_size"
LEGACY_GOAL = "Place large block, medium block, and small block at the center and sort them from largest to smallest."
ARMS = ("left", "right")
BLOCKS = ("large", "middle", "small")


def plain(value):
    if isinstance(value,(np.ndarray,np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,default=plain,allow_nan=False))
    tmp.replace(path)


def points(task):
    if hasattr(task,"cabinet") and hasattr(task,"object"):
        return np.asarray([task.object.get_pose().p,task.cabinet.get_functional_point(0)[:3]])
    return np.asarray([getattr(task,f"block{i}").get_pose().p for i in range(1,4)])


def correction(head, goal, decision, previous):
    from model_budget import probe_config
    from rpent.planner.codex import run_probe_turn
    cfg, model = probe_config("online")
    image=io.BytesIO()
    Image.fromarray(head).save(image,format="PNG")
    h,w=head.shape[:2]
    uv={"type":"array","items":{"type":"integer"}}
    fields={"choice":{"type":"string","enum":["continue","correct"]},
            "instruction":{"type":"string"},"arm":{"type":"string","enum":list(ARMS)},
            "object":{"type":"string","enum":list(BLOCKS)},"box_xyxy":uv,"grasp_uv":uv,"target_uv":uv,
            "point_method":{"type":"string","enum":["direct","sam_box"]}}
    prompt=(f"The robot was trying to {goal} The resident visual monitor reports {decision}. "
            f"Previous correction: {previous}. Inspect this current {w}x{h} head camera RGB. "
            "If the robot is proceeding normally, choose continue, set the arrays empty and give no command. "
            "Otherwise choose correct and give one executable corrective step, its arm and block. Report original image pixel x,y "
            "for the intended contact (empty if already held), a tight box around it if visible, "
            "and/or its intended destination (empty if unnecessary). A table placement is a destination. "
            "Choose direct for a specific contact or visible subpart; choose sam_box for the interior of "
            "a whole block that your box isolates. Always give your own pixel when proposing a grasp. "
            "Choose a reachable placement consistent with the final row. Any pick order is allowed.")
    reply=run_probe_turn(cfg,prompt=prompt,model=model["model"],timeout_s=150,image_bytes=[image.getvalue()],
        output_schema={"type":"object","properties":fields,"required":list(fields),"additionalProperties":False})
    out=json.loads(reply)
    if out["choice"]=="continue":
        return out,model
    for name,length in (("grasp_uv",2),("target_uv",2),("box_xyxy",4)):
        values=out[name]
        if len(values) not in (0,length) or any(type(v) is not int for v in values):
            raise ValueError(f"Malformed agent coordinates: {name}")
        if any(not 0<=v<(w if i%2==0 else h) for i,v in enumerate(values)):
            raise ValueError(f"Agent coordinate outside head RGB: {name}")
    if not out["instruction"].strip() or not (out["grasp_uv"] or out["target_uv"]):
        raise ValueError("Empty correction")
    return out,model


class Episode:
    def __init__(self,args,seed):
        self.args,self.seed=args,seed
        self.use_named_source=bool(getattr(args,"named_source",False))
        self.command_progress=None
        if getattr(args,"command_progress",False) and args.condition=="B":
            from size_stage_monitor import CommandApproachMonitor
            self.command_progress=CommandApproachMonitor()
        self.out=args.output/f"seed-{seed}"
        self.out.mkdir(parents=True,exist_ok=True)
        bank_file=getattr(args,"instruction_manifest",None)
        bank=json.loads(Path(bank_file).read_bytes()) if bank_file else None
        self.task_name=bank.get("task",TASK) if bank else TASK
        if self.task_name not in (TASK,"put_object_cabinet"):raise ValueError(self.task_name)
        if self.task_name=="put_object_cabinet":
            from robotwin.envs.vector_env import load_task_config
            self.limit=int(load_task_config("_eval_step_limit")[self.task_name])
        else:
            self.limit=1200
        from size_screened_reset import setup_context
        with setup_context(bank,seed,getattr(args,"screened_reset",False)):
            self.env=make_env(self.task_name,"demo_clean",seed,os.environ["ROBOTWIN_ASSETS_PATH"],self.limit)
            self.env.reset(env_idx=[0],env_seeds=[seed])
        self.sub=self.env._sub_env(0)
        self.task=self.sub.task
        self.scalar_score=False
        if self.task_name==TASK and getattr(args,"production_sorting",False):
            from size_sorted_score import apply_verified
            self.scalar_score=apply_verified(self.task)
        status=self.env._episode_status(self.sub)
        if status["actual_seed"]!=seed:
            self.env.offload(clear_cache=True)
            raise ValueError(f"Exact reset failed: {status}")
        if bank_file:
            if bank["sha256"]!=hashlib.sha256(json.dumps(bank["by_seed"],sort_keys=True).encode()).hexdigest():
                raise ValueError("Invalid evaluation instruction manifest")
            entry=bank["by_seed"][str(seed)]
            if self.task_name=="put_object_cabinet":
                if args.condition!="A" or not all(entry["expert"].values()):
                    raise ValueError("Invalid cabinet evaluation protocol")
                identity=f"{self.task.selected_modelname}/base{self.task.selected_model_id}"
                if identity!=entry["episode_info"]["{A}"] or not np.allclose(points(self.task),entry["initial_xyz"],rtol=0,atol=.002):
                    raise ValueError("Cabinet reset does not reproduce screened object and target")
                if self.task.get_info()!=entry["episode_info"]:
                    raise ValueError("Cabinet object or manipulating arm differs from screened scene")
            from size_fixed_official96 import PROTOCOL, validate
            if bank.get("protocol")==PROTOCOL:
                validate(bank)
            if bank.get("protocol") in ("official96-training-seen-v1", PROTOCOL, "official192-training-seen-v1","train-origin192-v1"):
                if seed not in bank["seeds"] or not all(entry["expert"].get(k) is True
                        for k in ("play_once","plan_success","check_success")):
                    raise ValueError("Scene is absent from the frozen official expert cohort")
                if entry["text"] not in bank["training"]["sentences"]:
                    raise ValueError("Evaluation instruction is not an exact training sentence")
                if not np.allclose(points(self.task),entry["initial_xyz"],rtol=0,atol=.002):
                    raise ValueError("Evaluation reset differs from the expert-screened initial scene")
            self.goal=entry["text"]
            self.language_protocol=bank["sha256"]
        else:
            self.goal=LEGACY_GOAL
            self.language_protocol="legacy-fixed"
        self.env.set_task_language(self.goal)
        self.step=0
        self.calls=0
        self.decisions=[]
        self.closures=[]
        self.guidance=self.instruction=self.command=None
        self.oracle_slots = None
        slot_bank = Path(args.checkpoint)/"size_slots.json"
        self.slot_scheduler = json.loads(slot_bank.read_bytes()).get("scheduler") if slot_bank.is_file() else None
        self.switch_at_chunk_end = bool(getattr(args,"switch_at_chunk_end",False))
        if self.switch_at_chunk_end and self.slot_scheduler != "privileged-placement-v2":
            raise ValueError("Chunk-boundary comparison requires the reversible sorting router")
        if self.slot_scheduler in ("privileged-placement-v1", "privileged-placement-v2"):
            from size_privileged_slots import PrivilegedSlots, ReversiblePlacementSlots
            if args.condition != "A" or self.task_name != TASK:
                raise ValueError("Privileged subtask bank requires bare size sorting")
            router = ReversiblePlacementSlots if self.slot_scheduler == "privileged-placement-v2" else PrivilegedSlots
            self.oracle_slots = router(points(self.task))
        drawer_meta = {}
        if self.task_name == "put_object_cabinet":
            from cabinet_slots import CabinetSlots, handle_position
            drawer_meta["handle_relative"] = (handle_position(self.task)-points(self.task)[1]).tolist()
            if self.slot_scheduler in ("cabinet-v1-slot2","cabinet-v1-slot3"):
                self.oracle_slots = CabinetSlots(self.task, entry["episode_info"]["{a}"],
                                                 self.slot_scheduler.endswith("slot3"))
            if self.slot_scheduler == "cabinet-regrasp-v1":
                from cabinet_regrasp_slots import RegraspSlots
                assert entry["episode_info"]["{a}"]=="left"
                self.oracle_slots=RegraspSlots(self.task)
            if self.slot_scheduler in ("cabinet-placement75","cabinet-prevent75","cabinet-joint93"):
                from cabinet_route75 import Drawer75
                assert entry["episode_info"]["{a}"]=="left"
                self.oracle_slots=Drawer75(self.task,seed,self.slot_scheduler.split("-")[1][:-2])
            if self.slot_scheduler == "cabinet-recenter-v1":
                from cabinet_recenter_slots import RecenterSlots
                assert entry["episode_info"]["{a}"]=="left"
                self.oracle_slots=RecenterSlots(self.task)
        self.slots = None
        order = getattr(args,"slot_order",None)
        if order:
            if args.condition != "B":
                raise ValueError("Visual prompt routing requires the observation monitor")
            from size_slot_routes import VisualSlotSchedule
            self.slots = VisualSlotSchedule(order)
        self.monitor=self.sam=None
        self.id=f"{args.output.name}/{seed}/{os.getpid()}"
        if args.condition=="B":
            from size_stage_monitor import SizeStageMonitor
            from size_sam_client import SizeSAMClient
            self.monitor=SizeStageMonitor()
            self.sam=SizeSAMClient(args.sam_endpoint)
        self.policy=Pi05VLAClient(HttpRpcClient(args.policy_endpoint))
        self.policy.validate_contract()
        self.camera=self.env._get_camera(self.sub,"head")
        self.meta=_camera_meta(self.camera)
        self.started=time.monotonic()
        self.geometry=[]
        state=self.env._robot_state(self.sub)
        if self.task.step_lim!=self.limit:
            raise ValueError("Native environment and evaluator disagree on the action limit")
        save(self.out/"initial.json",dict(seed=seed,goal=self.goal,language_protocol=self.language_protocol,task=self.task_name,camera=self.meta,
             tcp={a:state[f"{a}_tcp_pose"][:3] for a in ARMS},
             initial_qpos=state["qpos_target14"],xyz=points(self.task),condition=args.condition,
             checkpoint=args.checkpoint,horizon=50,denoising_steps=10,limit=self.limit,
             **({"slot_scheduler": self.slot_scheduler} if self.oracle_slots is not None else {}), **drawer_meta,
             **({"switch_at_chunk_end":True} if self.switch_at_chunk_end else {}),
             scalar_score=self.scalar_score,named_source_check=self.use_named_source,command_progress_check=self.command_progress is not None))

    def observe(self,depth=False):
        obs=self.task.get_obs()["observation"]
        views={k:{"rgb":obs[key]["rgb"]} for k,key in
               (("head","head_camera"),("left_wrist","left_camera"),("right_wrist","right_camera"))}
        observation=dict(views=views,robot_state=self.env._robot_state(self.sub),task_language=self.goal)
        return observation, (_camera_depth(self.camera) if depth else None)

    def check(self,observation,depth,terminal):
        state=observation["robot_state"]
        head=observation["views"]["head"]["rgb"]
        blocks=self.sam.observe(self.id,head,depth,self.meta["intrinsic_K"],self.meta["extrinsic_cv"])
        grip={a:state[f"{a}_gripper"] for a in ARMS}
        tcp={a:state[f"{a}_tcp_pose"][:3] for a in ARMS}
        result=self.monitor.observe(self.step,blocks,grip,tcp,self.command,terminal=terminal,closures=self.closures)
        if self.command_progress and self.command and not terminal and not result["complete"]:
            active=any(p["kind"]=="source" and p["arm"]==self.command["arm"]
                       for p in (self.guidance or {}).get("event_points",[]))
            evidence=self.command_progress.observe(self.step,self.command if active else None,blocks,tcp)
            if evidence and not result["trigger"]:
                result.update(trigger=True,reason=evidence["reason"],arm=evidence["arm"])
                result["evidence"]["command_approach"]=evidence
        switched = False
        if self.slots is not None:
            switched = self.slots.visual_step(self.step,blocks,result["evidence"]["held"],grip)
            if switched:
                self.command = self.guidance = self.instruction = None
            result["prompt_route"] = self.slots.keys()
            result["finished_objects"] = list(self.slots.done)
        event={"step":self.step,"blocks":blocks,"monitor":result,"command":self.command,"closures":self.closures}
        self.closures=[]
        np.savez_compressed(self.out/f"observer-{self.step:04}.npz",rgb=head,depth=depth)
        with (self.out/"monitor.jsonl").open("a") as f:
            f.write(json.dumps(event,default=plain)+"\n")
        if switched or not result["trigger"]:
            return switched
        Image.fromarray(head).save(self.out/f"alarm-{self.step}.png")
        try:
            response,model=correction(head,self.goal,result,self.command)
        except Exception as exc:
            # run_probe_turn propagates SDK-specific transport exceptions unchanged.
            # The callback is optional; keep the current command and score the native rollout.
            self.decisions.append(dict(step=self.step, monitor=result, delivered=None,
                                       status="agent_unavailable", error_type=type(exc).__name__))
            save(self.out/"interventions.json",self.decisions)
            return False
        if response["choice"]=="continue":
            self.decisions.append(dict(step=self.step,monitor=result,direct=response,model=model,delivered=None))
            save(self.out/"interventions.json",self.decisions)
            return False
        # Preserve agent intent, its raw click, and the point actually sent to pi0.5.
        uv=response["grasp_uv"]
        refined=None
        method="direct"
        if uv and response["box_xyxy"]:
            try:
                refined=self.sam.refine(head,response["box_xyxy"],direct_uv=uv)
            except (OSError, RuntimeError, ValueError) as exc:
                refined={"error_type":type(exc).__name__}
            candidate=refined.get("point",{})
            if (self.args.refine or response["point_method"]=="sam_box") and candidate.get("visible") and candidate.get("uv") is not None:
                uv=candidate["uv"]
                method="sam_box"
        if self.slots is not None and response["object"] not in self.slots.done:
            self.slots.select_object(response["object"])
        arm=response["arm"]
        proposal_method=method
        source_check=None
        if self.use_named_source and uv:
            from size_named_source import named_source
            uv,source_check=named_source(uv,blocks.get(response["object"]))
            if source_check=="replaced_with_named_mask":
                method="named_sam_mask"
        events=[dict(arm=arm,kind=kind,uv=coords) for kind,coords in
                (("source",uv),("target",response["target_uv"])) if coords]
        self.guidance=dict(schema="gr00t2-points-v1",event_points=events,frame_id=self.step)
        self.instruction=self.goal+"\nCurrent instruction: "+response["instruction"]
        self.command=dict(id=self.step,object=response["object"],arm=arm,source_uv=uv or None,
                          target_uv=response["target_uv"] or None,image_width=head.shape[1])
        self.decisions.append(dict(step=self.step,monitor=result,direct=response,refined=refined,point_method_used=method,model=model,
                                   delivered=self.guidance,instruction=self.instruction,source_check=source_check,
                                   proposed_source_method=proposal_method))
        save(self.out/"interventions.json",self.decisions)
        return True

    def run(self):
        if not self.args.collect_action_images:
            return self._execute(None)
        pending = self.out/"observations.partial.zip"
        with zipfile.ZipFile(pending,"w",allowZip64=True) as stream:
            self._execute(stream)
        if self.task.eval_success:
            pending.replace(self.out/"observations.zip")
        else:
            pending.unlink()
        # result.json is the scheduler's completion marker and comes last.
        (self.out/"rollout-result.json").replace(self.out/"result.json")

    def _execute(self, stream):
        profiler=None
        if (self.seed==self.args.seeds[0] and self.args.condition=="A" and stream is None
                and self.args.output.parents[1].name.startswith("base-")):
            import cProfile
            profiler=cProfile.Profile()
            profiler.enable()
        while True:
            observation,depth=self.observe(depth=self.monitor is not None)
            head=observation["views"]["head"]["rgb"]
            if self.step==0:
                Image.fromarray(head).save(self.out/"initial.png")
                if self.monitor:
                    self.check(observation,depth,False)
            self.calls+=1
            if self.slot_scheduler == "cabinet-v1-slot3":
                self.instruction,self.guidance=self.oracle_slots.guidance(self.goal,self.meta,head.shape)
            input_obs=attach_guidance(observation,instruction=self.instruction,guidance=self.guidance)
            packed=policy_input(input_obs)
            noise=int.from_bytes(hashlib.sha256(f"{self.task_name}:{self.seed}:{self.calls}".encode()).digest()[:8],"big")%(2**63-1)
            req=dict(task=self.task_name,seed=self.seed,call=self.calls,noise_seed=noise)
            if self.slots is not None:
                self.slots.guidance((self.command or {}).get("object"),
                                    bool((self.guidance or {}).get("event_points")))
                req["prompt_route"] = list(self.slots.keys())
            if self.oracle_slots is not None:
                req["prompt_route"] = list(self.oracle_slots.keys())
            packed["_collection_request"]=req
            result=self.policy.predict(packed)
            actions=np.asarray(result["action"])
            if result["request"]!=req or actions.shape!=(50,14) or not np.isfinite(actions).all():
                raise RuntimeError("Mismatched or invalid policy response")
            before=observation["robot_state"]
            if self.slot_scheduler in ("cabinet-placement75","cabinet-prevent75","cabinet-joint93"):
                if self.oracle_slots.plan(self.step,points(self.task),before,actions):
                    # Same observation and noise. Preserve the discarded proposal separately.
                    np.save(self.out/f"veto-{self.step:04d}.npy",actions)
                    req=dict(req,prompt_route=list(self.oracle_slots.keys()))
                    packed["_collection_request"]=req
                    result=self.policy.predict(packed)
                    actions=np.asarray(result["action"])
                    if result["request"]!=req or actions.shape!=(50,14) or not np.isfinite(actions).all():
                        raise RuntimeError("Invalid corrective response")
            previous=before
            states=[]
            start=self.step
            np.savez_compressed(self.out/f"input-{start:04}.npz",head=head,model_head=packed["main_images"][0],
                wrists=packed["wrist_images"][0],state=packed["states"][0],actions=actions)
            instruction=self.instruction or self.goal
            issued=self.guidance
            terminal=False
            for action in actions:
                if stream is not None:
                    views=observation["views"] if self.step==start else self.observe()[0]["views"]
                    for name,view in views.items():
                        with stream.open(f"{self.step}/{name}.png","w") as image:
                            Image.fromarray(view["rgb"]).save(image,format="PNG",compress_level=1)
                self.task.take_action(action.astype(np.float64),action_type="qpos")
                if self.task.take_action_cnt!=self.step+1:
                    raise RuntimeError("Native action counter did not advance")
                self.step+=1
                state=self.env._robot_state(self.sub)
                if self.monitor and self.command:
                    for arm in ARMS:
                        if previous[f"{arm}_gripper"]>.5>=state[f"{arm}_gripper"]:
                            camera=np.asarray(self.meta["extrinsic_cv"])[:3] @ np.r_[state[f"{arm}_tcp_pose"][:3],1.]
                            proj=np.asarray(self.meta["intrinsic_K"]) @ camera
                            self.closures.append(dict(arm=arm,uv=(proj[:2]/proj[2]).tolist() if proj[2]>0 else None,
                                                       head_width=head.shape[1],step=self.step))
                if self.slots is not None:
                    self.slots.gripper_step(self.step, {a:previous[f"{a}_gripper"] for a in ARMS},
                                            {a:state[f"{a}_gripper"] for a in ARMS},
                                            {a:state[f"{a}_tcp_pose"][:3] for a in ARMS})
                block_xyz = points(self.task)
                if self.slot_scheduler in ("cabinet-placement75","cabinet-prevent75","cabinet-joint93"):
                    route_changed=self.oracle_slots.after(self.step,block_xyz,state,action,actions[self.step-start:])
                elif self.slot_scheduler == "cabinet-recenter-v1":
                    route_changed = self.oracle_slots.update_with_plan(
                        self.step,block_xyz,previous,state,actions[self.step-start:])
                else:
                    route_changed = self.oracle_slots is not None and self.oracle_slots.update(self.step, block_xyz, previous, state)
                previous=state
                states.append(dict(qpos_target14=state["qpos_target14"]))
                # The privileged router and the post-hoc scorer use the same pose sample.
                self.geometry.append([self.step,*block_xyz.ravel(),*state["left_tcp_pose"][:3],
                    *state["right_tcp_pose"][:3],state["left_gripper"],state["right_gripper"],*state["qpos_target14"]])
                terminal=bool(self.task.eval_success or self.step>=self.limit)
                # Always observe every action, including rollback. Only the extra
                # policy call may be deferred. Success and the time limit still win.
                interrupted=route_changed and not self.switch_at_chunk_end
                slot_check = (self.slots is not None and self.slots.pending is not None and
                              (self.step-self.slots.pending[1])%3 == 0)
                if self.monitor and (self.step%25==0 or terminal or slot_check):
                    consumed=False
                    if self.guidance:
                        self.guidance,_=retire_executed_points(self.guidance,before,states)
                        if not self.guidance["event_points"]:
                            self.instruction=self.guidance=None
                            consumed=True
                    before=state
                    states=[]
                    current,depth=self.observe(depth=True)
                    interrupted=self.check(current,depth,terminal)
                    if consumed and not interrupted:
                        self.command=None
                if terminal or interrupted:
                    break
            with (self.out/"chunks.jsonl").open("a") as f:
                f.write(json.dumps(dict(start=start,end=self.step,instruction=instruction,guidance=issued,
                          **({"route":req["prompt_route"],"finished":list(self.oracle_slots.done)} if self.oracle_slots is not None else {}),
                          noise_seed=noise,batch=result["batch_id"]),default=plain)+"\n")
            if profiler is not None and (self.calls>=2 or terminal):
                profiler.disable()
                profiler.dump_stats(str(self.out/"first-two-chunks.prof"))
                profiler=None
            if terminal:
                break
        final,_=self.observe()
        Image.fromarray(final["views"]["head"]["rgb"]).save(self.out/"final.png")
        if self.slot_scheduler in ("privileged-placement-v2","cabinet-v1-slot2","cabinet-v1-slot3","cabinet-regrasp-v1","cabinet-recenter-v1","cabinet-placement75","cabinet-prevent75","cabinet-joint93"):
            log=dict(scheduler=self.slot_scheduler,events=self.oracle_slots.events)
            if hasattr(self.oracle_slots,"contacts"):log["contacts"]=self.oracle_slots.contacts
            if hasattr(self.oracle_slots,"checks"):log["checks"]=self.oracle_slots.checks
            save(self.out/"slot-events.json",log)
        np.savez_compressed(self.out/"scorer.npz",step_xyz_tcp_grip_qpos=np.asarray(self.geometry))
        name="rollout-result.json" if stream is not None else "result.json"
        save(self.out/name,dict(seed=self.seed,condition=self.args.condition,goal=self.goal,language_protocol=self.language_protocol,native_success=bool(self.task.eval_success),
             steps=self.step,calls=self.calls,callbacks=len(self.decisions),
             recording="every-action" if stream is not None else "policy-inputs",
             interventions=sum(d["delivered"] is not None for d in self.decisions),
             agent_unavailable=sum(d.get("status")=="agent_unavailable" for d in self.decisions),
             seconds=time.monotonic()-self.started))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--switch-at-chunk-end",action="store_true",
                   help="Sorting ablation: finish the current prediction, then use the latest route.")
    p.add_argument("--slot-order",nargs=3,choices=("small","middle","large"),
                   help="Enable a trained switchable bank for this episode, in the supplied object order")
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--condition",choices=("A","B"),required=True)
    p.add_argument("--policy-endpoint",required=True)
    p.add_argument("--sam-endpoint")
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--collect-action-images",action="store_true",
                   help="Also render and archive each pre-action camera view for dataset collection.")
    p.add_argument("--instruction-manifest",type=Path)
    p.add_argument("--refine",action="store_true")
    p.add_argument("--named-source",action="store_true",help="Reconcile a correction's source with the named block's current visible mask.")
    p.add_argument("--command-progress",action="store_true",help="Recall when an active grasp fails to approach its named block.")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.production_sorting=args.condition=="A" and args.instruction_manifest is not None and args.instruction_manifest.name=="size-train-origin192-v1.json"
    if args.condition=="A":
        from size_solver_cache import enable_if_verified
        enable_if_verified(Path(__file__).resolve().parents[1]/"size-ranking-1207/solver-cache-verified.json")
        name="screened-reset-verified.json"
        if args.instruction_manifest and json.loads(args.instruction_manifest.read_bytes()).get("task")=="put_object_cabinet":
            name="cabinet-screened-reset-verified.json"
        args.screened_reset=(Path(__file__).resolve().parents[1]/"size-ranking-1207"/name).is_file()
    # Native scenes share one CUDA context. Initialize sequentially because RoboTwin
    # seeds global RNGs on reset. The frozen manifest owns cohort selection;
    # neither this policy rollout nor its monitor can replace a requested seed.
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import subprocess
    import traceback
    active=[]
    for seed in args.seeds:
        if active:
            card=os.environ["CUDA_VISIBLE_DEVICES"]
            free=int(subprocess.check_output(["nvidia-smi","-i",card,"--query-gpu=memory.free",
                     "--format=csv,noheader,nounits"],text=True).strip())
            if free<8000:
                break
        try:
            active.append(Episode(args,seed))
        except ValueError as exc:
            if not str(exc).startswith("Exact reset failed"):
                raise
            save(args.output/f"seed-{seed}"/"reset-rejected.json",dict(seed=seed,error=str(exc)))
    cpu_pool=None
    if active and args.production_sorting and all(ep.task_name==TASK for ep in active):
        from size_sorted_score import production_choice
        count=production_choice().get("cpu_planners",0)
        if count:
            from size_cpu_planner import attach
            cpu_pool=attach(active,count)
    if active and args.condition=="A" and all(ep.task_name=="put_object_cabinet" for ep in active):
        from size_cpu_planner import attach
        cpu_pool=attach(active,3)
    errors=[]
    with ThreadPoolExecutor(max_workers=max(1,len(active))) as pool:
        futures={pool.submit(ep.run):ep for ep in active}
        for future in as_completed(futures):
            ep=futures[future]
            try:
                future.result()
            except Exception:
                message=traceback.format_exc()
                save(ep.out/"error.json",dict(seed=ep.seed,error=message))
                errors.append(ep.seed)
            finally:
                if ep.sam:
                    ep.sam.reset(ep.id)
    if cpu_pool is not None:
        cpu_pool.shutdown()
        from size_cpu_planner import STATS,WORKERS
        save(args.output/f"cpu-planner-{os.getpid()}.json",dict(**STATS,workers=len(WORKERS),seeds=[ep.seed for ep in active]))
    for ep in active:
        ep.env.offload(clear_cache=True)
    print(json.dumps(dict(started=len(active),requested=len(args.seeds),failed=errors)),flush=True)
    if errors:
        raise SystemExit(1)
