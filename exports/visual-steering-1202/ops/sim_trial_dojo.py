"""Run within the existing per-GPU private Isaac launcher, without a learner or RPC."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import time


def warmup(env, change):
    # Keep the installed layout/stability checks, ten static frames, 200 simulation
    # steps and ten sensor reads. Isolate the two parts of RoboScope's reset patch.
    import camera_warmup
    source = inspect.getsource(camera_warmup.setup_scene)
    tick = "        self.sim_step()\n"
    draw = "        if idx % camera_stride == 0:\n"
    if source.count(tick) != 1 or source.count(draw) != 1:
        raise RuntimeError("Unknown camera_warmup revision")
    if change == "physics":
        source = source.replace(tick, "        self.sim_step(render=idx >= 198)\n")
    elif change == "tail":
        source = source.replace(draw, "    for _ in range(10):\n")
    elif change == "skip_reads":
        # Keep the render schedule. The warm-up discards these ten results.
        raw = "            self.obs_manager.get_obs()\n"
        if source.count(raw)!=1:raise RuntimeError("warm-up read changed")
        source=source.replace(raw,"")
    elif change == "short_static":
        static="    for _ in range(10):\n"
        if source.count(static)!=1:raise RuntimeError("static draw count changed")
        source=source.replace(static,"    for _ in range(2):\n")
    elif change not in ("ref", "repeat"):
        raise ValueError(change)
    scope = dict(vars(camera_warmup))
    exec(compile(source, "trial_camera_warmup.py", "exec"), scope)
    env.setup_scene = lambda: scope["setup_scene"](env, 20)


def record(loop):
    import carb
    import numpy as np
    import torch

    cfg = loop.cfg
    spec = cfg["sim_trial"]
    mode = "eval" if spec["route"] == "DE" else "train"
    scaled="shard" in spec
    if scaled:
        with np.load(spec["tape"],allow_pickle=False) as f:
            ids=f["ids"].tolist()
            actions=f["actions"].copy()
        if mode=="train":
            assert all(len(set(ids[k:k+8]))==1 for k in (0,8))
            warmup(loop.env,spec["change"] if spec["change"] in ("short_static","skip_reads") else "ref")
    elif mode == "eval":
        with np.load(spec["tape"], allow_pickle=False) as a:
            ids = a["layouts"][[0, 8, 16, 24]].tolist()
            actions = a["actions"][[0, 8, 16, 24], :200].copy()
        assert ids == [0, 2, 9, 11] and cfg["eval_renderer"] == "native"
    else:
        ids = [x for x in spec["ids"] for _ in range(8)]
        actions = np.load(spec["tape"], allow_pickle=False)
        assert cfg["train_reset_camera_stride"] == 20 and ids == [102]*8+[106]*8
        warmup(loop.env, spec["change"])
    assert len(ids) == cfg["num_envs"] and actions.shape == (len(ids), 200 if mode == "eval" and not scaled else 50, 14)
    trace = {"actions": actions}
    target = loop.output
    settings = carb.settings.get_settings()
    info = dict(route=spec["route"], change=spec["change"], gpu=cfg["gpu"], ids=ids,
                viewport=settings.get("/isaaclab/render/active_viewport"),
                fabric=settings.get("/physics/fabricEnabled"), steps=actions.shape[1])
    if scaled:
        info["dispatcher"]=settings.get("/physics/physxDispatcher")
        info["threads"]=settings.get("/persistent/physics/numThreads")
        info["persistent"]=settings.get("/app/settings/persistent")
        info["pacing"]=settings.get("/app/runLoops/main/rateLimitEnabled")
        if spec["change"]=="threads4":
            assert info["dispatcher"]==True and info["threads"]==4 and info["persistent"]==False
    import sys
    info['sim_callers']={}
    sizes = []
    events = {}
    def metric(obj, name, label):
        original = getattr(obj, name)
        rec = events[label] = dict(calls=0, seconds=0.)
        def wrapped(*args, **kwargs):
            rec["calls"] += 1
            if label=="sim_step" and spec["change"] in ("unpaced","threads4"):
                site=sys._getframe(1)
                key=f"{Path(site.f_code.co_filename).name}:{site.f_lineno}/{site.f_code.co_name}"
                caller=info['sim_callers'].setdefault(key,dict(calls=0,seconds=0.))
                caller["calls"]+=1
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed=time.perf_counter()-start
                rec["seconds"] += elapsed
                if label=="sim_step" and spec["change"] in ("unpaced","threads4"):
                    caller["seconds"]+=elapsed
        setattr(obj, name, wrapped)

    if spec["change"]=="unpaced":
        # MINT-SJTU/RoboScope-Kit unpaced-render.patch, only inside a manual tick.
        import math
        render_native=loop.env.render
        key="/app/runLoops/main/rateLimitEnabled"
        info.update(manual=None,unpaced=0)
        def render_unpaced(*args,**kwargs):
            if loop.env.sim is None:
                return render_native(*args,**kwargs)
            import omni.kit.loop._loop as omni_loop
            clock=omni_loop.acquire_loop_interface()
            sim=loop.env.sim.sim
            dt=sim.get_rendering_dt()
            info["manual"]=bool(clock.get_manual_mode())
            prev=settings.get(key)
            if not (clock.get_manual_mode() and math.isclose(clock.get_manual_step_size(),dt,rel_tol=1e-9,abs_tol=1e-12) and prev is True):
                return render_native(*args,**kwargs)
            tick=sim.current_time_step_index
            try:
                settings.set_bool(key,False)
                out=render_native(*args,**kwargs)
            finally:
                settings.set_bool(key,prev)
            assert sim.current_time_step_index==tick and math.isclose(dt,sim.get_rendering_dt())
            info["unpaced"]+=1
            return out
        loop.env.render=render_unpaced
    metric(loop.env, "render", "static")
    metric(loop.env.obs_manager, "render_for_capture", "capture")
    if scaled:metric(loop.env.obs_manager, "get_obs", "obs")
    metric(loop.env, "sim_step", "sim_step")
    started = time.monotonic()
    request = 2026112911 if mode == "eval" else ids[0]+1
    first = loop.reset(dict(mode=mode, layout_ids=ids, group_size=1 if mode == "eval" else 8, request_id=request))
    info["reset_callers"] = {k:v.copy()for k,v in info["sim_callers"].items()}
    info["reset_s"] = time.monotonic() - started
    info["reset_nested"] = {k: v.copy() for k,v in events.items()}
    if first["audit"]["layout_ids"] != ids:
        raise ValueError("Native reset replaced a requested layout")
    info["prompts"] = list(first["obs"]["task_descriptions"])
    info["renderer"] = loop.train_renderer if mode == "train" else cfg["eval_renderer"]
    manager = loop.env.reward_manager.func_parser.layout_manager

    def snapshot(i, obs):
        for k in ("states", "main_images", "wrist_images"):
            trace[f"{i}_{k}"] = np.asarray(obs[k]).copy()
        rows = []
        for j in range(len(ids)):
            row = []
            for label in ("bottle0", "bottle1", "bottle2", "bottle3", "dustbin"):
                xyz, quat = manager.get_instance_pose(env_idx=j, label=label)
                row.append(np.r_[np.asarray(xyz).reshape(-1)[:3], np.asarray(quat).reshape(-1)[:4]])
            rows.append(row)
        trace[f"{i}_poses"] = np.asarray(rows)
        if loop.bottles is not None:
            trace[f"{i}_first_steps"] = loop.bottles.first_steps.copy()
        if spec["change"] in ("spatial","zbuffer"):
            import sys, traceback
            sys.path.insert(0,str(Path(__file__).resolve().parent))
            import sim_spatial_capture
            try:
                sim_spatial_capture.snapshot(loop,target/"usd",i,with_depth=spec["change"]=="zbuffer")
            except Exception:
                traceback.print_exc()
        free, total = torch.cuda.mem_get_info()
        sizes.append((total-free)/2**30)

    snapshot(0, first["obs"])
    chunks = []
    for i in range(0, actions.shape[1], 50):
        start = time.monotonic()
        result = loop.step(dict(mode=mode, actions=actions[:,i:i+50], capture_every_action=False))
        chunks.append(time.monotonic()-start)
        for k in ("rewards","terminations","truncations","success","counts"):
            trace[f"{i+50}_{k}"] = np.array(result[k], copy=True)
        snapshot(i+50, result["obs"])
    info.update(chunks_s=chunks, step_s=sum(chunks), operations=dict(loop.trial_profile),
                peak_sample_gib=max(sizes), totals=loop.totals,
                digest=hashlib.sha256(actions.tobytes()).hexdigest(), nested_totals=events)
    np.savez(target/"observations.npz", **trace)
    (target/"measurement.json").write_text(json.dumps(info))
    return False


if __name__ == "__main__":
    config = json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_bytes())
    if config["gpu"] not in (5,6) or os.environ.get("DOJO_PRIVATE_GPU_VIEW") != config["device_view"]["uuid"]:
        raise RuntimeError("Wrong private GPU binding")
    import native_entry
    def logged(loop):
        try:
            return record(loop)
        except Exception:
            import traceback
            (loop.output/"record-error.txt").write_text(traceback.format_exc())
            raise
    native_entry.NativeLoop.serve = logged
    native_entry.main()
