"""Run matched frozen-policy trajectories through the existing Dojo RPC policy loop."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import traceback

ORDERS = {5: ("base", "end", "repeat"), 6: ("end", "repeat", "base")}


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def run_wave(spec, root, formal, plan, arm):
    gpu, official, native_env = spec
    case = root/f"g{gpu}-{arm}"
    worker = case/"worker"
    worker.mkdir(parents=True)
    cfg = read(formal/f"native-g{gpu}.json")
    if cfg["gpu"] != gpu or cfg["num_envs"]//cfg["train_sim_processes"] != 16:
        raise ValueError("Expected the 16-scene formal training shard")
    sources = [(formal/"active-renderer.json", case/"active-renderer.json"),
               (formal/f"native-g{gpu}-p0/geometry-train-2.json", worker/"geometry-train-2.json")]
    for n in (5,6):
        relative = f"native-g{n}/geometry-baseline.json"
        sources.append((formal/relative, case/relative))
    for src, dst in sources:
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dst)
    if read(case/"active-renderer.json")["training"] != "chunk":
        raise ValueError("Expected the active chunk renderer for all three variants")
    lanes = list(range(16*(gpu-5), 16*(gpu-4)))
    pos = next(i for i,arg in enumerate(official) if arg.endswith("/device_entry.py"))
    cmd = list(official[pos-2:])
    if cmd[0] != plan["native_python"] or not cmd[3].endswith(f"/native-g{gpu}.json"):
        raise ValueError("Unexpected formal native device launcher")
    cmd[3] = str(case/"config.json")
    cmd[next(i for i,arg in enumerate(cmd) if arg.endswith("/native_entry.py"))] = str(root/"closed_native.py")
    cmd[cmd.index("--num_envs")+1] = "16"
    cmd[cmd.index("--port")+1] = str(62210+gpu)
    kit_index = cmd.index("--kit_args")+1
    cmd[kit_index] = " ".join(f"--/app/userConfigPath={case}/user.config.json" if opt.startswith("--/app/userConfigPath=")
                              else opt for opt in cmd[kit_index].split()) + f" --/log/file={case}/kit.log"
    source = Path(plan["training_source"])
    nenv = dict(native_env, DOJO_GRPO_NATIVE_CONFIG=str(case/"config.json"), ROBODOJO_RUN_ID=f"closed-pose-g{gpu}-{arm}")
    nenv["PYTHONPATH"] = os.pathsep.join([str(root),str(source/"tools/dojo_grpo"), str(source/"rlinf/envs/robodojo"),
                                         nenv.get("PYTHONPATH","")])
    menv = dict(os.environ)
    menv.update(read(formal/"training-environment.json"))
    menv.update(CUDA_VISIBLE_DEVICES=cfg["device_view"]["uuid"], PYTHONPATH=str(source)+":"+menv.get("PYTHONPATH",""),
                OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix=f"dojo-pose-g{gpu}-") as tmp:
        address = Path(tmp)/"rpc"
        cfg.update(num_envs=16, train_sim_processes=1, eval_sim_processes=1, eval_envs_per_card=16,
                   output=str(worker),socket=str(address),fresh_process_per_wave=False,pose_policy_arm=arm)
        save(case/"config.json",cfg)
        save(worker/"next-mode.json","train")
        save(worker/"case.json",dict(label=arm,gpu=gpu,lanes=lanes,start=time.time()))
        model_args = [plan["python"], "-uB", str(root/"closed_policy.py"),str(formal),str(worker),str(address),cfg["authkey"]]
        children = []
        try:
            for name, args, cwd, env in (("sim",cmd,plan["native_repo"],nenv),("policy",model_args,source,menv)):
                with (case/f"{name}.log").open("w") as log:
                    children.append(subprocess.Popen(args,cwd=cwd,env=env,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            deadline=time.monotonic()+20*60
            while children[1].poll() is None and time.monotonic()<deadline:
                if children[0].poll() not in (None,0) and not (worker/"closing").exists():
                    raise RuntimeError(f"{case.name}: simulator exit {children[0].returncode}, see sim.log")
                time.sleep(1)
            if children[1].poll() != 0:
                raise RuntimeError(f"{case.name}: policy exit {children[1].poll()}, see policy.log")
            result = read(worker/"result.json")
            if result["layouts"]!=lanes or [r["layout"] for r in result["rows"]]!=lanes:
                raise ValueError(f"{case.name}: layout order or coverage changed")
            physics = read(worker/"writeback.json")
            count=physics["physics_steps"]
            if not count or count!=10*physics["actions"] or physics["pose_writes"]!=(count//10 if arm=="end" else count):
                raise ValueError("Actual native physics steps or writes do not match the case")
            result["physics"]=physics
            return result
        finally:
            for child in children:
                if child.poll() is None:
                    try: os.killpg(child.pid,signal.SIGTERM)
                    except ProcessLookupError: pass
            for child in children:
                try: child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    try: os.killpg(child.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    child.wait()


def summarize(rows):
    by_arm={arm:[rows[g][arm] for g in (5,6)] for arm in ("base","repeat","end")}
    ref_fields=("layouts","digests","prompts","requested","frozen_model","noise_seed_scheme")
    for g in rows:
        for arm in ("repeat","end"):
            for field in ref_fields:
                if rows[g][arm][field]!=rows[g]["base"][field]:
                    raise ValueError(f"GPU{g}: changed {field} in {arm}")
    if len({d for row in by_arm["base"] for d in row["digests"]})!=32:
        raise ValueError("The official evaluation pool did not yield 32 different layout digests")
    stats={}
    paired={}
    for arm, halves in by_arm.items():
        episodes=[r for half in halves for r in half["rows"]]
        stats[arm]=dict(success=sum(r["success"] for r in episodes),episodes=len(episodes),
            bottles=sum(r["bottles"] for r in episodes)/len(episodes),
            episode_actions=sum(r["actions"] for r in episodes),gpu_times={
                str(half["gpu"]):{field:half[field] for field in ("act_s","reset_s","wall_s","physics")} for half in halves})
        if arm!="base":
            pairs=[(a,b) for g in (5,6) for a,b in zip(rows[g]["base"]["rows"],rows[g][arm]["rows"])]
            paired[arm]=dict(gained=[a["layout"] for a,b in pairs if not a["success"] and b["success"]],
                             lost=[a["layout"] for a,b in pairs if a["success"] and not b["success"]])
    return dict(frozen_model=by_arm["base"][0]["frozen_model"], noise_seed_scheme=by_arm["base"][0]["noise_seed_scheme"],
                pool="official eval layouts 0-31, training renderer and physical task",per_gpu_order=ORDERS,arms=stats,paired=paired)


def run_job(root,full,plan):
    root=Path(root)
    formal=Path(plan["training_source"]).parent
    save(root/"started.json",dict(time=time.time(),step=read(root/"ready.json")["step"],order=ORDERS))
    try:
        if sorted(s[0] for s in full)!=[5,6] or plan["task"]!="put_bottles_into_dustbin":
            raise ValueError("Expected only the 5/6 bottle formal pair")
        def card(spec):
            return {arm: run_wave(spec,root,formal,plan,arm) for arm in ORDERS[spec[0]]}
        with ThreadPoolExecutor(2) as pool:
            jobs={s[0]:pool.submit(card,s) for s in full}
            results={}
            for gpu,job in jobs.items():
                try:
                    results[gpu]=job.result()
                except Exception:
                    (root/f"error-g{gpu}.txt").write_text(traceback.format_exc())
        if len(results)==2:
            save(root/"comparison.json",summarize(results))
    except Exception:
        (root/"error.txt").write_text(traceback.format_exc())
    finally:
        save(root/"released.json",dict(time=time.time(),complete=(root/"comparison.json").is_file()))
