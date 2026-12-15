"""A single queued feasibility pass for the simulation part of four workloads."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

if Path(__file__).parent.name=="src" and Path(__file__).parent.parent.name=="accel59":
    sys.path.append(str(Path(__file__).resolve().parents[4]/"ops"))

from size_runtime import AP, B, environment, setting

OPS = Path(__file__).resolve().parent
TRIAL = B / "size-ranking-1207/sim-261214"
FORMAL = Path.home() / "deployment-20261204/bottle-terminal-fp32-56"
OBS = B.parents[1] / "deployment-20261201/reset-stride40-56/gpu6/g6-base/worker"
KIT = TRIAL / "roboscope.headless.exact.kit"
KIT_HASH = "c4e6cd81bc092c651be8f6a274aa3922f86f235957c2454b67854bb9abd4c1db"
CASES = {"TE": (5, ("ref","force","defer","repeat")), "TG": (6, ("ref","force","defer","repeat")),
         "DE": (5, ("ref","kit","repeat")), "DG": (6, ("ref","physics","tail","repeat"))}


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_suffix(".next")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def bound(cmd, env, cwd, log, seconds, card):
    # Same process-group lifetime control as the November 30 replay.
    from reuse_job import run_bound
    import threading
    assert card in (5,6)
    peaks = []
    missed = []
    stop = threading.Event()
    def sample():
        while not stop.wait(2):
            try:
                mem = subprocess.check_output(["nvidia-smi","-i",str(card),"--query-gpu=memory.used",
                    "--format=csv,noheader,nounits"],text=True,timeout=5)
                peaks.append(int(mem.strip()))
            except (OSError,subprocess.SubprocessError,ValueError) as e:
                missed.append(type(e).__name__)
                continue
    thread = threading.Thread(target=sample,daemon=True)
    thread.start()
    try:
        return run_bound(list(map(str,cmd)),env,cwd,log,seconds)
    finally:
        stop.set()
        thread.join()
        save(log.with_suffix(".memory.json"),dict(card=card,samples=len(peaks),missed=len(missed),last_error=missed[-1] if missed else None,
             sampled_card_peak_mib=max(peaks,default=None)))


def dojo_policy(card, route, mode):
    plan = read(FORMAL/"plan.json")
    src = Path(plan["training_source"])
    env = {**os.environ, **read(FORMAL/"training-environment.json")}
    env.update(CUDA_VISIBLE_DEVICES=read(FORMAL/f"native-g{card}.json")["device_view"]["uuid"],
               OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",PYTHONPATH=str(src)+":"+env.get("PYTHONPATH",""))
    return bound([plan["python"], "-uB", OPS/"sim_trial_policy.py", FORMAL, route, OBS, mode],
                 env, src, route/f"{mode}.log", 360, card)


def dojo(case, route, change, card, prepare=False, shard=None, eval_width=None):
    """Rebuild the archived native private-GPU command with an isolated output/cache."""
    plan = read(FORMAL/"plan.json")
    assert plan["task"] == "put_bottles_into_dustbin" and plan["gpus"]==[5,6]
    src, repo = Path(plan["training_source"]), Path(plan["native_repo"])
    tools = src / "tools/dojo_grpo"
    cfg = read(FORMAL/f"native-g{card}.json")
    assert cfg["gpu"] == card and card in (5,6)
    worker = case/"worker"
    worker.mkdir(parents=True,exist_ok=True)
    for key in ("active-renderer.json","native-g5/geometry-baseline.json","native-g6/geometry-baseline.json"):
        (case/key).parent.mkdir(exist_ok=True)
        shutil.copyfile(FORMAL/key,case/key)
    original = FORMAL / (f"native-g{card}-eval-p0" if route=="DE" else f"native-g{card}-p0")
    for name in (["geometry-baseline.json"] if route=="DE" else ["geometry-train-2.json"]):
        shutil.copyfile(original/name, worker/name)

    tape = Path.home()/"deployment-20261129/dojo-perf-ab56/tape.npz" if route=="DE" else case.parent/"actions.npy"
    width = 4 if route=="DE" else 16
    spec = dict(route=route,change=change,tape=str(tape),ids=[102,106])
    if shard is not None:
        width=8 if route=="DE" else 16
        assert shard in range(2 if route=="DE" else 4)
        tape_file=case.parent/"tape.npz"
        spec.update(shard=shard,tape=str(tape_file))
        original = FORMAL/(f"native-g{card}-eval-p{shard}" if route=="DE" else f"native-g{card}-p{shard}")
        for name in (["geometry-baseline.json"] if route=="DE" else ["geometry-train-2.json"]):
            shutil.copyfile(original/name,worker/name)
    if eval_width is not None:
        assert route=='DE' and shard is not None and eval_width in (8,16)
        width=eval_width
    cfg.update(num_envs=width,train_sim_processes=1,eval_sim_processes=1,eval_envs_per_card=width,
               fresh_process_per_wave=False,output=str(worker),socket=str(case/"rpc.sock"),sim_trial=spec)
    if change=="eval_stride20":
        assert route=="DE" and shard is not None
        cfg["eval_reset_camera_stride"]=20
    cfg_file = case/"native.json"
    save(cfg_file,cfg)
    cache = case.parent / "cache"
    cache.mkdir(exist_ok=True)
    # The archived environment snapshot was retained in the earlier bottle deployment.
    archived = Path.home()/"deployment-20261127/bottle-score56"
    original_plan = read(archived/"plan.json")
    assert all(plan[k]==original_plan[k] for k in ("native_python","native_repo"))
    env = {**os.environ,**read(archived/"sim-environment.json")}
    env.update(CUDA_VISIBLE_DEVICES=str(card), DOJO_GRPO_NATIVE_CONFIG=str(cfg_file),
               ROBODOJO_RENDER_GPU=str(card), ROBODOJO_RUN_ID=f"sim261214-{route}-{change}-g{card}",
               XDG_CACHE_HOME=str(cache/"xdg"),CUDA_CACHE_PATH=str(cache/"cuda"),
               __GL_SHADER_DISK_CACHE_PATH=str(cache/"gl"),EVAL_ENV_TYPE="sim",EVAL_NUM="55",
               OMP_NUM_THREADS="1",PYTHONPATH=os.pathsep.join(map(str,[tools,src/"rlinf/envs/robodojo",
                                                        src,repo,repo/"XPolicyLab"])))
    if shard is not None:
        env["ROBODOJO_RUN_ID"]+=f"-p{shard}"
    lab = repo/"third_party/IsaacLab"
    ext = [*plan["native_extension_folders"],lab/"apps",lab/"source"]
    opts = ("--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera "
            f"--/renderer/multiGpu/enabled=false --/renderer/activeGpu={card} "
            f"--portable --portable-root {cache}/kit --/app/userConfigPath={case}/user.config.json "
            f"--/log/file={case}/kit.log " + " ".join(f"--ext-folder {v}" for v in ext))
    if change=="threads4":
        opts+=" --/persistent/physics/numThreads=4 --/app/settings/persistent=false --/physics/physxDispatcher=true"
    py = plan["native_python"]
    cmd = [py,"-uB",tools/"device_entry.py",cfg_file,"--",py,plan["vulkan_compat"],"--isaac51",
           "--gpu-index","0","--",py,"-u","-B",OPS/"sim_trial_dojo.py","--task_name",plan["task"],
           "--num_envs",width,"--env_cfg_type","arx_x5","--device_id",card,"--policy_name","Pi_05",
           "--port",62110+card+(shard or 0)*10,"--host","127.0.0.1","--additional_info","grpo_clean",
           "--seed",1,"--enable_cameras","--headless","--kit_args",opts]
    if change=="head_pair":
        cmd[cmd.index(OPS/"sim_trial_dojo.py")]=OPS/"sim_kit61.py"
    if change=="head_pair65":
        cmd[cmd.index(OPS/"sim_trial_dojo.py")]=OPS/"sim_kit65.py"
    if change=="kit":
        assert route=="DE" and hashlib.sha256(KIT.read_bytes()).hexdigest()==KIT_HASH
        cmd += ["--experience", KIT]
    if prepare:
        assert all(Path(x).exists() for x in [*ext,py,plan["vulkan_compat"],tools/"device_entry.py",
                    tools/"native_entry.py",OPS/"sim_trial_dojo.py",cfg["layout_root"],plan["model"]])
        return width, str(cfg["device_view"]["uuid"]), "--experience" in cmd
    # Paired policy trials execute up to 700 actions vs. 50 in the capacity sweep.
    timeout = 2100 if change=="head_pair65" else (1200 if shard is not None else 720)
    return bound(cmd,env,repo,case/"native.log",timeout,card)


def compare(route, ref, test):
    import numpy as np
    if route[0]=="T":
        old,new=[read(c/"lane-0.json")["episodes"] for c in (ref,test)]
        assert len(old)==len(new)==(12 if route=="TE" else 8)
        keys = ("seed","member","goal","actions","steps","physics_ticks","checks","first_success_tick",
                "state","scores","rgb","success")
        return {k: [i for i,(a,b) in enumerate(zip(old,new)) if a[k]!=b[k]] for k in keys}
    with np.load(ref/"worker/observations.npz") as a,np.load(test/"worker/observations.npz") as b:
        assert set(a.files)==set(b.files)
        changed,mae,peak = [],{},{}
        for key in a.files:
            x,y = a[key],b[key]
            if x.shape!=y.shape or x.dtype!=y.dtype:
                raise ValueError(f"unmatched {key}")
            if not np.array_equal(x,y):
                changed.append(key)
            if "images" in key:
                mae[key] = float(np.abs(x.astype(np.float32)-y).mean())
            elif x.dtype.kind == "f":
                peak[key] = float(np.abs(x-y).max())
    old,new=[read(c/"worker/measurement.json") for c in (ref,test)]
    return dict(different=changed, image_mae=mae, max_abs=peak,
                metadata_changes=[k for k in ("ids","renderer","prompts","steps","digest") if old[k]!=new[k]])


def series(key, folder, labels=None):
    card, defaults = CASES[key]
    labels = defaults if labels is None else tuple(labels)
    box = folder/key
    box.mkdir(exist_ok=True)
    result = {}
    def mark(phase):
        save(box/"status.json", dict(phase=phase,time=time.time(),results=result))
    mark("prepare")
    try:
        if key=="TG":
            command = [setting("--pi05-python"),"-uB",OPS/"sim_trial_twin.py","tape",box]
            bound(command,environment(card),B/"rpent",box/"policy.log",360,card)
        elif key=="DG":
            dojo_policy(card,box,"tape")
        for label in labels:
            case = box/label
            case.mkdir()
            mark(label)
            try:
                if key.startswith("T"):
                    cmd = [AP,"-uB",OPS/"sim_trial_twin.py",key,case,label]
                    wall = bound(cmd,environment(card),B/"rpent",case/"twin.log",600,card)
                    data = read(case/"lane-0.json")
                    metric = dict(setup_s=data["setup_seconds"],run_s=data["seconds"]-data["setup_seconds"],
                                  planner=data["planner_stats"],lane0=data["episodes"][0]["timers"],counts=[r["counts"] for r in data["episodes"]])
                else:
                    wall = dojo(case,key,label,card)
                    metric = read(case/"worker/measurement.json")
                    metric.pop("prompts")
                memory = read(case/("twin.memory.json" if key[0]=="T" else "native.memory.json"))
                result[label] = dict(wall_s=wall,memory=memory,**metric)
                if label!="ref":
                    result[label]["comparison"] = compare(key,box/"ref",case)
            except Exception:
                (case/"error.txt").write_text(traceback.format_exc())
                result[label] = dict(error=True)
                if label=="ref":
                    break
        if key.startswith("D") and "wall_s" in result.get("ref",{}):
            dojo_policy(card,box,"compare")
            result["first_call"] = read(box/"fixed-state-policy.json")
        mark("finished")
    except Exception:
        (box/"error.txt").write_text(traceback.format_exc())
        result["error"] = True
        mark("error")
    return result


def ready(summary):
    return (set(summary.get("results",{}))=={"final","best","early"} and
            all(r.get("total")==192 for r in summary["results"].values()))


def after_regrasp(q, root):
    """Invoked once by the next stage process, after all three signed-off evaluations."""
    end = root/"regrasp-v1/extend-50k/complete.json"
    if not (TRIAL/"request.json").is_file() or (TRIAL/"released.json").exists():
        return
    if not end.is_file() or not ready(read(end)):
        return
    sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
    folder = TRIAL / f"run-{time.time_ns()}"
    folder.mkdir(mode=0o700)
    started = time.time()
    save(TRIAL/"started.json",dict(started=started,folder=folder.name,source=read(end)))
    results = {}
    for pair in (("TE","TG"), ("DE","DG")):
        q.status("simulator_replay",cases=pair,directory=str(folder),cards=[5,6])
        with ThreadPoolExecutor(2) as pool:
            tasks = {key: pool.submit(series,key,folder) for key in pair}
            for key,task in tasks.items():
                try:
                    results[key] = task.result()
                except Exception:
                    (folder/f"{key}-error.txt").write_text(traceback.format_exc())
                    results[key] = dict(error=True)
        save(folder/"comparison.json",results)
    failed = [key for key,r in results.items() if r.get("error") or any(
        "wall_s" not in r.get(label,{}) for label in CASES[key][1])]
    save(TRIAL/"released.json",dict(folder=folder.name,start=started,end=time.time(),
                                    incomplete=failed,return_to=read(end)["return_to"]))
