"""Inspect the real physics scene. Sample tracing on the final repeat only."""
import json
import os
from pathlib import Path
import time

def save(path, obj):
    path.write_text(json.dumps(obj, default=str))

def scene_info(loop):
    import carb.settings
    import omni.usd
    from pxr import UsdPhysics, PhysxSchema
    settings = carb.settings.get_settings()
    keys = ("/plugins/carb.tasking.plugin/threadCount", "/plugins/omni.tbb.globalcontrol/maxThreadCount", "/persistent/physics/numThreads")
    data = {k: settings.get(k) for k in keys}
    data["pxr"] = os.getenv("PXR_WORK_THREAD_LIMIT")
    data["openblas"] = os.getenv("OPENBLAS_NUM_THREADS")
    data["device"] = str(getattr(getattr(loop.env, "sim", None), "device", None))
    data["affinity"] = len(os.sched_getaffinity(0))
    stage = omni.usd.get_context().get_stage()
    data["scenes"] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Scene):
            continue
        api = PhysxSchema.PhysxSceneAPI(prim)
        data["scenes"].append({name: getattr(api, name)().Get() for name in
             ("GetEnableGPUDynamicsAttr", "GetBroadphaseTypeAttr", "GetSolverTypeAttr") if hasattr(api,name)})
    return data

def tracy_capture(out):
    """Connect to the profiler port owned by this worker, never another GPU job."""
    import sys, subprocess
    own = set()
    for f in Path("/proc/self/fd").iterdir():
        try: link = os.readlink(f)
        except OSError: continue
        if link.startswith("socket:["): own.add(link[8:-1])
    ports = []
    for source in ("/proc/net/tcp","/proc/net/tcp6"):
        for row in Path(source).read_text().splitlines()[1:]:
            fields = row.split()
            p = int(fields[1].split(":")[1],16)
            if fields[3]=="0A" and fields[9] in own and 8085<=p<=8190:
                ports.append(p)
    sites=[Path(v) for v in sys.path if "site-packages" in v and Path(v).is_dir()]
    bins = [p for s in sites for p in s.glob("isaacsim/extscache/omni.kit.profiler.tracy-*/bin/capture")]
    save(out/"tracy-port.json", dict(ports=ports, executable=bool(bins)))
    if len(set(ports))==1 and bins:
        with (out/"capture.log").open("wb") as log:
            subprocess.Popen([str(bins[0]),"-a","127.0.0.1","-p",str(ports[0]),"-f","-s","4","-o",str(out/"action.tracy")], stdout=log, stderr=subprocess.STDOUT)

def install(loop):
    out = loop.output
    try: save(out/"thread-settings.json", scene_info(loop))
    except Exception as e: save(out/"thread-settings.json", {"error":repr(e)})
    if os.environ.get("DOJO_AB_VARIANT")!="repeat32" or not out.name.endswith("p1"): return
    from camera_probe import profile_action
    profile_action(loop.env, out)
    base = loop.env.take_action_batch
    gpu = loop.cfg["gpu"] if hasattr(loop,"cfg") else json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_bytes())["gpu"]
    state = {"count":0}
    # The camera profiler restores take_action_batch after five calls; install at the native step boundary instead.
    step = loop.step
    def measured(*args, **kw):
        state["count"] += 1
        if state["count"] != 2:
            return step(*args, **kw)
        loop.step = step
        if gpu==6:
            try: tracy_capture(out)
            except Exception as e: save(out/"tracy-port.json",{"error":repr(e)})
            return step(*args,**kw)
        import torch
        from torch.profiler import profile, ProfilerActivity, record_function
        sim = loop.env.sim_step
        durations = []
        prof = profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])
        try: prof.start()
        except Exception as e:
            save(out/"kineto-status.json",{"error":repr(e)})
            return step(*args,**kw)
        def marked(*a, **kwargs):
            if len(durations)>=50: return sim(*a,**kwargs)
            with record_function("dojo/physics"):
                start = time.perf_counter()
                try: return sim(*a,**kwargs)
                finally: durations.append(time.perf_counter()-start)
        loop.env.sim_step=marked
        try: return step(*args, **kw)
        finally:
            loop.env.sim_step=sim
            try:
                prof.stop()
                prof.export_chrome_trace(str(out/"action-trace.json"))
                save(out/"kineto-status.json",dict(steps=len(durations),wall_s=sum(durations),size=(out/"action-trace.json").stat().st_size))
            except Exception as e: save(out/"kineto-status.json",{"error":repr(e)})
    loop.step=measured
