"""One checkpoint, two render schedules, two GPU roles crossed on the same 32 layouts."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import traceback


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def run_wave(spec, job, ready, formal, plan, half):
    gpu, official, native_env = spec
    renderer = "native" if gpu == (5 if half == 0 else 6) else "chunk"
    parent = job/f"half{half}-g{gpu}-{renderer}"
    box = parent/"worker"
    box.mkdir(parents=True)
    save(parent/"active-renderer.json", {"training":"chunk"})
    lanes = list(range(half*16, half*16 + 16))
    save(box/"case.json", dict(label="trained-"+renderer, gpu=gpu, lanes=lanes,
                              fast=renderer=="chunk", start=time.time()))
    cfg = read(formal/f"native-g{gpu}.json")
    assert cfg["gpu"] == gpu and cfg["device_view"]["uuid"]
    device = next(i for i, arg in enumerate(official) if arg.endswith("/device_entry.py"))
    argv = list(official[device-2:])
    assert argv[0] == plan["native_python"] and argv[3].endswith(f"/native-g{gpu}.json")
    argv[3] = str(box/"config.json")
    argv[argv.index("--num_envs")+1] = "16"
    argv[argv.index("--port")+1] = str(61300+gpu)
    with tempfile.TemporaryDirectory(prefix=f"dojo-pair-g{gpu}-") as tmp:
        address = Path(tmp)/"rpc"
        cfg.update(output=str(box), socket=str(address), num_envs=16, train_sim_processes=4,
                   eval_sim_processes=2, eval_envs_per_card=16, eval_renderer=renderer,
                   bottle_geometry=False, fresh_process_per_wave=False)
        save(box/"config.json", cfg)
        save(box/"next-mode.json", "eval")
        env = dict(native_env, DOJO_GRPO_NATIVE_CONFIG=str(box/"config.json"),
                   ROBODOJO_RUN_ID=f"trained-pair-{half}-g{gpu}")
        model_env = dict(os.environ)
        model_env.update(read(formal/"training-environment.json"))
        model_env.update(CUDA_VISIBLE_DEVICES=cfg["device_view"]["uuid"],
                         PYTHONPATH=plan["training_source"]+":"+model_env.get("PYTHONPATH",""),
                         OMP_NUM_THREADS="2")
        model_args = [plan["python"], "-uB", str(job.parent/"checkpoint_policy_eval.py"),
                      str(formal), str(box), str(address), cfg["authkey"], ready["weights"]]
        children = []
        try:
            for name, cmd, cwd, vars_ in (("sim", argv, plan["native_repo"], env),
                                          ("policy", model_args, plan["training_source"], model_env)):
                with (parent/f"{name}.log").open("w") as log:
                    children.append(subprocess.Popen(cmd, cwd=cwd, env=vars_, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
            deadline = time.monotonic() + 21*60
            while children[1].poll() is None and time.monotonic() < deadline:
                if children[0].poll() not in (None, 0) and not (box/"closing").exists():
                    raise RuntimeError(f"{parent.name}: simulator exit {children[0].returncode}")
                time.sleep(1)
            if children[1].poll() != 0:
                raise RuntimeError(f"{parent.name}: policy exit {children[1].poll()}, see policy.log")
            result = read(box/"result.json")
            if result["layouts"] != lanes or len(result["rows"]) != len(lanes):
                raise ValueError(f"{parent.name}: layouts or number of rollouts changed")
            return renderer, result
        finally:
            for child in children:
                if child.poll() is None:
                    try: os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
            for child in children:
                try: child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    try: os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    child.wait()


def run_job(job, full, plan):
    if (job/"started.json").exists():
        return
    ready = read(job/"ready.json")
    formal = Path(plan["training_source"]).parent
    with (job/"started.json").open("x") as fp:
        json.dump(dict(step=ready["step"], time=time.time()), fp)
    try:
        assert [gpu for gpu,_,_ in full] == [5,6]
        results = {mode:[] for mode in ("native", "chunk")}
        with ThreadPoolExecutor(max_workers=2) as pool:
            for half in (0, 1):
                calls = [pool.submit(run_wave, spec, job, ready, formal, plan, half) for spec in full]
                halves = dict(call.result() for call in calls)
                for field in ("layouts", "digests", "prompts"):
                    assert halves["native"][field] == halves["chunk"][field], field
                for mode in results:
                    results[mode].extend(halves[mode]["rows"])
        report = {mode:dict(episodes=len(rows), success=sum(r["success"] for r in rows),
                            mean_bottles=sum(r["bottles"] for r in rows)/len(rows)) for mode,rows in results.items()}
        paired = list(zip(results["native"], results["chunk"]))
        report.update(chunk_gains=sum(not a["success"] and b["success"] for a,b in paired),
                      chunk_losses=sum(a["success"] and not b["success"] for a,b in paired))
        save(job/"result.json", dict(step=ready["step"], **report))
    except Exception:
        (job/"error.txt").write_text(traceback.format_exc())
    finally:
        save(job/"released.json", dict(time=time.time(), completed=(job/"result.json").is_file(),
                                      next="resume formal Dojo from the latest complete checkpoint"))
