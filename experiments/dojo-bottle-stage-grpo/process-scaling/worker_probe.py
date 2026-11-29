"""Measure inside a private native evaluation worker; the training process never imports Isaac here."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

def write(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def run(loop, box):
    box=Path(box)
    case=json.loads(Path(os.environ["DOJO_PROBE_CASE"]).read_text())
    if case["label"]=="direct":
        from direct_worker import run as replay
        return replay(loop,box)
    from bottle_geometry import reuse_bottom, static_box_reader
    from utils.transformer import calc_polygon
    if not case["label"].startswith("fabric"):
        reset=loop.reset
        def reset_eval(request):
            response=reset(request)
            import carb
            settings=carb.settings.get_settings()
            write(box/"fabric-settings.json",dict(fabric=settings.get("/physics/fabricEnabled"),update_usd=settings.get("/physics/updateToUsd"),env_flag=bool(loop.env.use_fabric)))
            parser=loop.env.reward_manager.func_parser
            read_box=static_box_reader(parser.layout_manager) if case["fast"] else None
            parser.is_A_on_B_bottom=lambda args:reuse_bottom(parser,args,calc_polygon,read_box)
            return response
        loop.reset=reset_eval
        if case["label"]=="eval-fabric" and case["gpu"]==5:
            # Passive cross-check. The task uses local poses; PhysX supplies world poses.
            # Relative motion cancels the constant environment offset of each rigid body.
            reset_with_settings=loop.reset
            advance=loop.step
            views=[];initial={};readings=[];count=0
            def read_poses(step):
                layout=loop.env.reward_manager.func_parser.layout_manager
                for label,view in views:
                    pos=layout.get_instance_pose(env_idx=0,label=label)[0]
                    task_pos=np.asarray(pos,dtype=float).reshape(-1)[:3]
                    phys=np.asarray(view.get_transforms(),dtype=float).reshape(-1,7)[0,:3].copy()
                    if label not in initial:initial[label]=(task_pos.copy(),phys.copy())
                    origin,world=initial[label]
                    readings.append(dict(step=step,bottle=label,task_motion_mm=float(np.linalg.norm(task_pos-origin)*1000),physx_motion_mm=float(np.linalg.norm(phys-world)*1000),motion_disagreement_mm=float(np.linalg.norm((task_pos-origin)-(phys-world))*1000)))
                write(box/"physx-pose-check.json",{"rows":readings})
            def start_check(request):
                result=reset_with_settings(request)
                try:
                    import omni.physics.tensors as tensors
                    api=tensors.create_simulation_view("numpy");api.set_subspace_roots("/")
                    layout=loop.env.reward_manager.func_parser.layout_manager
                    for label in ("bottle0","bottle1","bottle2","bottle3"):
                        obj=layout.get_scene_object(0,layout.get_instance_name(env_idx=0,label=label))
                        body=api.create_rigid_body_view(str(obj.prim_path))
                        if body.count==1:views.append((label,body))
                    loop._diagnostic_physx_view=api
                    read_poses(0)
                except Exception as exc:
                    views.clear();write(box/"physx-pose-check.json",{"read_error":str(exc)})
                return result
            def step_check(request):
                nonlocal count
                result=advance(request);count+=1
                if views and count in (1,2,3,4,8):
                    try:read_poses(count*50)
                    except Exception as exc:
                        views.clear();write(box/"physx-pose-check.json",{"rows":readings,"read_error":str(exc)})
                return result
            loop.reset=start_check;loop.step=step_check
        return loop.serve()
    import carb
    env=loop.env
    clocks={"obs_calls":0,"pack_and_capture_s":0.0,"capture_s":0.0,"renders":0,"render_s":0.0}
    setup=env.setup_scene
    def measured_setup(*args, **kwargs):
        obs=env.obs_manager
        get,render,cap=obs.get_obs,obs.render_for_capture,obs.capture_manager.step
        def measure(fn,name,count=None):
            def call(*a,**kw):
                start=perf_counter()
                try:return fn(*a,**kw)
                finally:
                    clocks[name]+=perf_counter()-start
                    if count:clocks[count]+=1
            return call
        obs.get_obs=measure(get,"pack_and_capture_s","obs_calls")
        obs.render_for_capture=measure(render,"render_s","renders")
        obs.capture_manager.step=measure(cap,"capture_s")
        try:return setup(*args, **kwargs)
        finally:
            obs.get_obs,obs.render_for_capture,obs.capture_manager.step=get,render,cap
    env.setup_scene=measured_setup
    settings=carb.settings.get_settings()
    def fabric_settings():
        sim=getattr(getattr(env,"sim",None),"sim",None)
        return dict(request=case["fabric"], env_flag=bool(getattr(env,"use_fabric",False)), device=str(getattr(env,"device","")), fabric=settings.get("/physics/fabricEnabled"), update_usd=settings.get("/physics/updateToUsd"), fabric_interface=getattr(sim,"_fabric_iface",None) is not None)
    tape=Path(os.environ.get("DOJO_BENCH_TAPE",box.parents[2]/"dojo-perf-ab56/tape.npz"))
    lanes=[0,8,16,24,1,9,17,25]
    with np.load(tape) as f:
        ids=f["layouts"][lanes].tolist()
        actions=f["actions"][lanes,:200]
    t=perf_counter()
    ready=loop.reset(dict(mode="eval",layout_ids=ids,group_size=1,request_id=2026112903))
    reset_s=perf_counter()-t
    manager=env.reward_manager
    parser=manager.func_parser
    shape=static_box_reader(parser.layout_manager)
    checks={"calls":0,"duplicates":0,"different":0,"duplicate_s":0.0}
    seen={}
    original_step=manager.step
    def measured_step(*a,**kw):
        seen.clear()
        return original_step(*a,**kw)
    manager.step=measured_step
    def bottom(args):
        key=(args["env_idx"],args["label_A"],args["label_B"],args.get("min_z_gap",0.),args["max_z_gap"])
        start=perf_counter()
        value=reuse_bottom(parser,args,calc_polygon,shape)
        elapsed=perf_counter()-start
        checks["calls"]+=1
        if key in seen:
            checks["duplicates"]+=1
            checks["different"]+=int(value!=seen[key])
            checks["duplicate_s"]+=elapsed
        seen[key]=value
        return value
    parser.is_A_on_B_bottom=bottom
    samples={}
    def sample(idx, obs):
        for name in ("states","main_images","wrist_images"):
            a=np.asarray(obs[name])
            samples[f"{idx}-{name}"]=a if name=="states" else a[...,::8,::8,:]
        poses=[]
        for i in range(loop.n):
            row=[]
            for name in ("bottle0","bottle1","bottle2","bottle3","dustbin"):
                pos,rot=parser.layout_manager.get_instance_pose(env_idx=i,label=name)
                row.append(np.r_[np.asarray(pos).flatten()[:3],np.asarray(rot).flatten()[:4]])
            poses.append(row)
        samples[f"{idx}-poses"]=np.asarray(poses,dtype=np.float64)
    states=fabric_settings()
    write(box/"reset.json",dict(settings=states,reset_s=reset_s,warmup=clocks))
    sample(0,ready["obs"])
    chunks=[]
    t=perf_counter()
    for j in range(0,actions.shape[1],50):
        rsp=loop.step(dict(mode="eval",actions=actions[:,j:j+50],capture_every_action=False))
        sample(j+50,rsp["obs"])
        chunks.append(dict(step=j+50,counts=list(map(int,rsp["counts"])),bottles=list(map(int,manager.score_completed_count[:loop.n])),success=list(map(bool,rsp["success"]))))
    duration=perf_counter()-t
    np.savez_compressed(box/"measurements.npz",**samples)
    episodes=[loop.bottles.episode(i) for i in range(loop.n)]
    write(box/"result.json",dict(settings=states,reset_s=reset_s,warmup=clocks,rollout_s=duration,profile=loop.trial_profile,checks=checks,layouts=ready["audit"]["layout_ids"],prompts=list(ready["obs"]["task_descriptions"]),chunks=chunks,episodes=episodes))
