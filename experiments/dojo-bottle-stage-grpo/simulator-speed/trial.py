"""One-shot Dojo replay at a normal simulator-generation boundary."""
import cProfile
import json
import os
import pstats
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def put(where, obj):
    tmp = where.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(where)

def sample_memory(gpu):
    try:
        result = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
        return int(result.stdout.strip())
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return None

def before_native(cfg, script):
    gpu = cfg["gpu"]
    if gpu not in (5,6) or os.environ.get("DOJO_RESET_PAIR_CHILD") or not (ROOT/"armed").is_file():
        return
    if os.environ.get("DOJO_PRIVATE_GPU_VIEW") != cfg["device_view"]["uuid"]:
        raise ValueError("The replay needs the same isolated physical GPU as its parent")
    if (ROOT/'closed/armed').is_file() and (ROOT/f'gpu{gpu}/released.json').is_file():
        from closed_pair import before
        before(cfg,script)
        return
    run = ROOT/f"gpu{gpu}"
    try:
        run.mkdir()
    except FileExistsError:
        return
    put(run/"start.json", {"time": time.time()})
    normal = Path(cfg["output"]).parent
    cases = [(1,400),(2,100)] if gpu == 5 else [(2,400),(1,100)]
    summary = []
    try:
        for nproc, steps in cases:
            base = run/f"workers{nproc}"
            base.mkdir()
            (base/"active-renderer.json").write_bytes((normal/"active-renderer.json").read_bytes())
            processes = []
            begin = time.monotonic()
            peak = sample_memory(gpu)
            try:
                for i in range(nproc):
                    box = base/f"part{i}"
                    box.mkdir()
                    shadow = {**cfg, "num_envs":32//nproc, "output":str(box),
                              "socket":str(box/"unused.sock"), "bottle_geometry":False}
                    plan = { "index":i, "num_envs":32//nproc, "steps":steps, "gpu":gpu, "nproc":nproc}
                    put(box/"cfg.json", shadow)
                    put(box/"spec.json", plan)
                    argv = list(sys.argv[1:])
                    argv[argv.index("--num_envs")+1] = str(shadow["num_envs"])
                    argv[argv.index("--port")+1] = str(61500 + 10*gpu + i)
                    pos = argv.index("--kit_args")+1
                    kit = argv[pos].split()
                    kit = [f"--/app/userConfigPath={box}/user.config.json" if arg.startswith("--/app/userConfigPath=") else arg for arg in kit]
                    # Use the installed extension cache shared by production; isolate writable preferences and Kit logging.
                    argv[pos] = " ".join([*kit, f"--/log/file={box}/kit.log"])
                    env = {**os.environ,"DOJO_GRPO_NATIVE_CONFIG":str(box/"cfg.json"),
                           "DOJO_PERF_REPLAY_CHILD":str(box), "DOJO_RESET_PAIR_CHILD":str(box),
                           "ROBODOJO_RUN_ID":f"bottle_replay_g{gpu}_w{nproc}_p{i}"}
                    log = (box/"simulator.log").open("w")
                    try:
                        processes.append(subprocess.Popen([sys.executable, "-uB", str(script), *argv], env=env, stdout=log,stderr=subprocess.STDOUT))
                    finally:
                        log.close()
                while any(p.poll() is None for p in processes):
                    value = sample_memory(gpu)
                    if value is not None:
                        peak = max(peak or 0, value)
                    # If one shard failed there is no paired measurement for this configuration.
                    if any(p.poll() not in (0,None) and not (base/f"part{i}"/"result.json").exists() for i,p in enumerate(processes)):
                        break
                    if time.monotonic()-begin > (1160 if steps==400 else 620):
                        break
                    time.sleep(4)
            finally:
                for p in processes:
                    if p.poll() is None:
                        p.terminate()
                for p in processes:
                    try:
                        p.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
            stats = {"processes":nproc,"horizon":steps,"elapsed_s":time.monotonic()-begin,"peak_device_MiB":peak,
                     "exits":[p.returncode for p in processes],
                     "reports":sum((base/f"part{i}"/"result.json").is_file() for i in range(nproc))}
            summary.append(stats)
            put(run/"cases.json",summary)
            if not (ROOT/"armed").exists():
                break
    finally:
        put(run/"released.json",{"time":time.time(),"cases":summary})

def replay(loop, directory):
    if os.environ.get('DOJO_POLICY_PAIR_CHILD'):
        from closed_pair import environment
        return environment(loop)
    import carb
    import numpy as np
    from bottle_geometry import reuse_bottom
    from utils.transformer import calc_polygon

    box = Path(directory)
    spec = json.loads((box/"spec.json").read_text())
    size = spec["num_envs"]
    sl = slice(spec["index"]*size,(spec["index"]+1)*size)
    with np.load(ROOT/"tape.npz") as saved:
        tape = saved["actions"][sl]
        layouts = saved["layouts"][sl].tolist()
    if loop.env.num_envs != size:
        raise ValueError(f"Requested {size} scenes, simulator made {loop.env.num_envs}")
    # The archived actions came from the evaluation layouts. Use those layouts with the training renderer and stage accounting.
    loop.pools["train"] = loop.pools["eval"]
    loop.invalid_layouts["train"] = set()
    start = time.monotonic()
    packet = loop.reset({"mode":"train","group_size":8,"layout_ids":layouts,"request_id":f"perf-{spec['gpu']}-{spec['index']}"})
    reset = time.monotonic()-start
    parser = loop.env.reward_manager.func_parser
    parser.is_A_on_B_bottom = lambda args: reuse_bottom(parser,args,calc_polygon)
    settings = carb.settings.get_settings()
    switches = {k:settings.get(k) for k in ("/physics/updateToUsd","/physics/updateVelocitiesToUsd","/physics/fabricEnabled","/isaaclab/render/active_viewport")}
    audit = packet["audit"]
    sums = []
    observations = {"states0":np.asarray(packet["obs"]["states"]).copy()}
    for k in ("main_images","wrist_images"):
        if packet["obs"].get(k) is not None:
            observations[k+"0"] = np.asarray(packet["obs"][k])[...,::8,::8,:].copy()
    t0 = time.monotonic()
    chunk_records = []
    def meet(query):
        if spec['nproc'] == 1:
            return
        (box/f'q{query}.ready').touch()
        other = box.parent/f"part{1-spec['index']}"/f'q{query}.ready'
        while not other.exists():
            time.sleep(0.02)
    meet(0)
    t0=time.monotonic()
    for offset in range(0,spec["steps"],50):
        response = loop.step({"mode":"train","actions":tape[:,offset:offset+50],"capture_every_action":False})
        counter = [int(i) for i in loop.env.take_action_cnt[:size]]
        sums = [int(i) for i in loop.env.reward_manager.score_completed_count[:size]]
        chunk_records.append({"end":offset+50,"wall_s":response["trial_seconds"],"counts":counter,"stages":sums,
                              "success":[bool(x) for x in response["success"]], "profile":dict(response["trial_profile"])})
        observations[f"states{offset+50}"] = np.asarray(response["obs"]["states"]).copy()
        put(box/"chunks.json",chunk_records)
        meet(offset+50)
    wall = time.monotonic()-t0
    np.savez_compressed(box/"observations.npz",**observations)
    record = {"spec":spec,"reset_s":reset,"rollout_s":wall,"layouts":audit["layouts"],"requested":layouts,
              "delivered":audit["layout_ids"],"native_replacements":audit["physical_reset_replacements"],
              "prompts":list(packet["obs"]["task_descriptions"]),"settings":switches,"chunks":chunk_records}
    put(box/"result.json",record)
    # Profile a separate five-action window. It is outside the wall times above.
    if spec["num_envs"]==32 and spec["steps"]==400:
        prof = cProfile.Profile()
        tick=time.monotonic()
        prof.enable()
        try:
            loop.step({"mode":"train","actions":tape[:,-5:],"capture_every_action":False})
        finally:
            prof.disable()
        stats=pstats.Stats(prof).stats
        names = [(str(f),int(n),round(t,5),round(c,5)) for f,(_,n,t,c,_) in stats.items()
                 if any(k in f[-1] for k in ("fetch_results","simulate","_on_usd_changed","_on_objects_changed","get_instance_bbox_vertices","calc_polygon","SceneUpdate","physx_sim","_step"))]
        put(box/"python-profile.json", {"elapsed":time.monotonic()-tick,"functions":sorted(names,key=lambda x:x[-1],reverse=True)[:55]})
    try:
        from extra_measurements import run
        run(loop,tape,spec,box)
    except Exception as error:
        (box/"extra-error.txt").write_text(f"{type(error).__name__}: {error}")
