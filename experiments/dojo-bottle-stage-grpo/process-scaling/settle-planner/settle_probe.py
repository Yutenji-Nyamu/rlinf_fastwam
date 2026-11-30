"""Measure the official reset on one physical clock, using an isolated test process."""
import inspect
import json
import os
from time import perf_counter
from pathlib import Path
from types import MethodType
from textwrap import dedent

def compare_pose_reads(layout, n):
    import numpy as np
    import torch
    keys = [(i,layout.get_instance_name(i,f"bottle{j}")) for i in range(n) for j in range(4)]
    objects = [layout.get_scene_object(i,name) for i,name in keys]
    def reference():
        pairs = [layout.get_instance_pose(env_idx=i,inst_name=name) for i,name in keys]
        return [np.stack([v[k].detach().cpu().numpy().reshape(-1) for v in pairs]) for k in (0,1)]
    def assembled():
        pairs = [obj.get_local_pose() for obj in objects]
        first = pairs[0][0]
        backend = str(first.device) if torch.is_tensor(first) else type(first).__name__
        outputs = []
        for index,width in ((0,3),(1,4)):
            fields = [v[index] for v in pairs]
            if torch.is_tensor(fields[0]):
                array = torch.stack(fields).reshape(len(keys),-1)[:,:width].float().cpu().numpy()
            else:
                array = np.asarray(fields,dtype=np.float32).reshape(len(keys),-1)[:,:width]
            outputs.append(array)
        return outputs,backend
    # Alternating order, same physical instant; no physics tick during either read.
    samples = {"official":[],"assembled":[]}
    for rep in range(4):
        for label in (("official","assembled") if rep%2==0 else ("assembled","official")):
            start = perf_counter()
            if label=="official": expected = reference()
            else: actual,backend = assembled()
            samples[label].append(perf_counter()-start)
    return dict(n=len(keys),backend=backend,serial_ms=1000*float(np.median(samples["official"])),
                assembled_ms=1000*float(np.median(samples["assembled"])),
                max_xyz=float(np.max(np.abs(actual[0]-expected[0]))),
                max_quat=float(np.max(np.abs(actual[1]-expected[1]))))

def install(loop):
    env=loop.env
    layout=env.scene_manager.layout_manager
    variant=os.environ["DOJO_AB_VARIANT"]
    if variant=="repeat":
        from gripper_probe import install as shadow_control
        shadow_control(loop)
    misses=[]
    if variant in ("short150","repeat"):
        native=type(layout).check_layout_stability
        source=dedent(inspect.getsource(native))
        assert source.count("maxstep = 300")==1 and "window = 100" in source
        if variant=="short150":source=source.replace("maxstep = 300","maxstep = 150")
        def record_miss(i,step,actor,reason,angle,p,q,prev_p,prev_q):
            import numpy as np
            u=np.asarray(q,dtype=float);v=np.asarray(prev_q,dtype=float)
            rot=abs(np.dot(u,v))/(np.linalg.norm(u)*np.linalg.norm(v))
            misses.append(dict(pool_id=int(env.env_seeds[i]),lane=int(i),tick=step+1,bottle=str(actor),reason=reason,
                          max_axis_mm=float(1000*np.max(np.abs(p-prev_p))),angle_deg=float(np.rad2deg(2*np.arccos(np.clip(rot,0,1)))),
                          allowed_deg=angle))
            return False
        for condition,why in (("if rot_diff(prev_rot, cur_rot) > angle:","rotation"),("if any(delta > eps):","translation"),
                ('if cur_pos[2] < self.table_info[env_idx].get("height", 0.765) - 0.05:',"below_table")):
            target=condition+"\n            return False"
            if target not in source:raise ValueError(condition)
            source=source.replace(target,condition+"\n            return record_miss(env_idx, step, actor, "+repr(why)+", angle, cur_pos, cur_rot, prev_pos, prev_rot)")
        namespace={**native.__globals__,"record_miss":record_miss}
        exec(compile(source,inspect.getfile(native),"exec"),namespace)
        layout.check_layout_stability=MethodType(namespace["check_layout_stability"],layout)
    elif variant=="zero":
        # Isolated ablation; pre-existing layout and reset validity flags still apply.
        layout.check_layout_stability=lambda own_env,render=False:(any(own_env.success),[])
    phase=["generic"]
    active=[False]
    calls={}
    seconds={}
    physical={}
    camera_samples={}
    warm_trace=[]
    def bottle_poses():
        import numpy as np
        frames=[]
        for idx in range(loop.n):
            for j in range(4):
                p,q=layout.get_instance_pose(env_idx=idx,label=f"bottle{j}")
                frames.append(np.r_[p,q])
        return np.asarray(frames).reshape(loop.n,4,7)
    def snapshot(label):
        physical[label]=bottle_poses()
    def charge(name,dt):
        calls[name]=calls.get(name,0)+1
        seconds[name]=seconds.get(name,0.)+dt
    def surround(obj, attr, label):
        if not hasattr(obj,attr):return
        original=getattr(obj,attr)
        def wrapped(*a,**kw):
            if not active[0]:return original(*a,**kw)
            phase.append(label)
            start=perf_counter()
            try:return original(*a,**kw)
            finally:
                duration=perf_counter()-start
                if label in ("capture","explicit_render"):
                    camera_samples.setdefault(label,[]).append([phase[-2],duration])
                charge(label,duration)
                phase.pop()
        setattr(obj,attr,wrapped)
    surround(env,"setup_scene","camera_setup")
    surround(env,"launch_sim","create_scene")
    surround(env.robot_manager,"reset","robot_reset")
    native_check=layout.check_layout_stability
    def check_with_initial(*a,**kw):
        snapshot("start")
        return native_check(*a,**kw)
    layout.check_layout_stability=check_with_initial
    surround(layout,"check_layout_stability","stability")
    surround(env.scene_manager,"apply_saved_poses","place")
    surround(env.scene_manager,"reload_scene","reload")
    surround(env.scene_manager,"reload_env_scene","load_one_layout")
    surround(env.obs_manager,"get_obs","assemble_obs")
    surround(env.obs_manager,"render_for_capture","capture")
    surround(env,"render","explicit_render")
    step=env.sim_step
    def count_step(*a,**kw):
        if not active[0]:return step(*a,**kw)
        tick=perf_counter()
        try:return step(*a,**kw)
        finally:
            key="step_"+phase[-1]
            charge(key,perf_counter()-tick)
            if key=="step_stability" and calls[key] in (50,150,300):
                snapshot(str(calls[key]))
            if key=="step_camera_setup" and variant=="zero":
                begin=perf_counter()
                warm_trace.append(bottle_poses())
                charge("shadow_pose_overhead",perf_counter()-begin)
    env.sim_step=count_step
    reset=loop.reset
    def reset_metrics(*a,**kw):
        calls.clear()
        seconds.clear()
        physical.clear()
        camera_samples.clear()
        warm_trace.clear()
        active[0]=True
        start=perf_counter()
        try:return reset(*a,**kw)
        finally:
            duration=perf_counter()-start
            active[0]=False
            receipt=dict(variant=variant,wall_s=duration,seconds=seconds,calls=calls,
                         unstable=sorted(getattr(env,"unstable_envs",[])))
            receipt["camera_calls"]=camera_samples
            receipt["rejections_detail"]=misses
            context=getattr(env.sim,"sim",None)
            if hasattr(context,"get_physics_dt"):receipt["physics_dt"]=float(context.get_physics_dt())
            if "start" in physical:
                import numpy as np
                snapshot("first_observation")
                first=physical["start"]
                limits=np.array([layout.table_info[i].get("height",.765)-.05 for i in range(loop.n)])[:,None]
                summaries={}
                for name,values in physical.items():
                    dot=np.sum(first[:,:,3:]*values[:,:,3:],axis=-1)
                    norms=np.linalg.norm(first[:,:,3:],axis=-1)*np.linalg.norm(values[:,:,3:],axis=-1)
                    angle=np.rad2deg(2*np.arccos(np.clip(np.abs(dot.astype(float)/np.maximum(norms.astype(float),1e-12)),0,1)))
                    shift=np.max(np.abs(values[:,:,:3]-first[:,:,:3]),axis=-1)
                    summaries[name]=dict(max_axis_mm=float(1000*shift.max()),max_rot_deg=float(angle.max()),
                              below_table=int((values[:,:,2]<limits).sum()),beyond_4cm=int((shift>.04).sum()),
                              beyond_30deg=int((angle>30).sum()))
                receipt["bottles_from_placement"]=summaries
                if len(warm_trace)==200:
                    # Independent shadow calculation; nothing here sets simulator validity.
                    trace=np.asarray(warm_trace,dtype=float)
                    dist=type(layout).check_layout_stability.__globals__["cal_quat_dis"]
                    failed={}
                    for tick,frame in enumerate(trace):
                        for lane in range(loop.n):
                            if lane in failed:continue
                            for bottle in range(4):
                                cur=frame[lane,bottle]
                                refs=[(trace[0,lane,bottle],30)]
                                if tick>=100:refs.append((trace[100,lane,bottle],10))
                                if any(abs(dist(ref[3:],cur[3:]))*180/np.pi>angle or np.max(np.abs(cur[:3]-ref[:3]))>.04 or cur[2]<limits[lane,0] for ref,angle in refs):
                                    failed[lane]=dict(tick=tick+1,bottle=bottle)
                                    break
                    receipt["gate_during_camera_preheat"]=dict(ticks=200,lanes=loop.n,failed=failed)
                if "150" in physical and "300" in physical:
                    left,right=physical["150"].astype(float),physical["300"].astype(float)
                    dot=np.sum(left[:,:,3:]*right[:,:,3:],axis=-1)
                    norms=np.linalg.norm(left[:,:,3:],axis=-1)*np.linalg.norm(right[:,:,3:],axis=-1)
                    receipt["150_to_300"]=dict(max_axis_mm=float(1000*np.max(np.abs(left[:,:,:3]-right[:,:,:3]))),
                        max_rot_deg=float(np.rad2deg(2*np.arccos(np.clip(abs(dot)/norms,0,1))).max()))
            if loop.output.name.endswith("p0"):
                try:receipt["read_pair"]=compare_pose_reads(layout,loop.n)
                except Exception as exc:receipt["read_error"]=repr(exc)
            (loop.output/"reset-parts.json").write_text(json.dumps(receipt))
    loop.reset=reset_metrics
