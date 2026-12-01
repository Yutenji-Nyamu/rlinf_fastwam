"""One 5/6 checkpoint slot. Keep each case isolated and hand the GPUs back on return."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

KIT = Path.home()/"deployment-20261130/dojo-kit-reuse56"
PHYSX = Path.home()/"deployment-20261201/dojo-physx-buffer56"
sys.path[:0] = [str(PHYSX), str(KIT)]
from physx_job import replay
from reuse_job import read, save, run_bound


def card(spec, root, formal, plan):
    gpu = spec[0]
    native = read(formal/f"native-g{gpu}.json")
    shard = native["num_envs"] // native["train_sim_processes"]
    if shard not in (8,16):
        raise ValueError(f"Unsupported formal shard width {shard}")
    inputs = read(PHYSX/"inputs.json")
    ids = inputs["layout_ids"]
    if len(set(ids)) != 2 or len(ids)!=2:
        raise ValueError("Expected two known stable layouts from the preceding fixed-action replay")
    box = root/f"gpu{gpu}"
    box.mkdir()
    inputs["layout_ids"] = ids if shard==16 else [ids[gpu-5]]
    inputs["chunks"] = 1
    save(box/"inputs.json", inputs)
    shutil.copyfile(root/"prelude_native.py", box/"physx_native.py")
    labels = ("base","three","repeat") if gpu==5 else ("three","base","repeat")
    timings = {}
    for label in labels:
        timings[label] = replay(spec, formal, plan, box, label, None)
    src = Path(plan["training_source"])
    env = dict(os.environ)
    env.update(read(formal/"training-environment.json"))
    env.update(CUDA_VISIBLE_DEVICES=native["device_view"]["uuid"], OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(src)+":"+env.get("PYTHONPATH",""))
    args = [plan["python"],"-uB",str(root/"prelude_policy.py"),str(formal),str(box),str(gpu)]
    run_bound(args, env, src, box/"policy.log", 300)
    return dict(gpu=gpu, shard=shard, sequence=labels, timings=timings, comparisons=read(box/"policy.json"))


def run_job(root, full, plan):
    if sorted(s[0] for s in full)!=[5,6] or plan["task"]!="put_bottles_into_dustbin":
        raise ValueError("Expected the GPU5/6 bottle pair")
    root = Path(root)
    formal = Path(plan["training_source"]).parent
    save(root/"started.json", dict(time=time.time(), step=read(root/"ready.json")["step"]))
    try:
        with ThreadPoolExecutor(2) as pool:
            jobs = {s[0]:pool.submit(card,s,root,formal,plan) for s in full}
            results = {}
            for gpu, job in jobs.items():
                try:
                    results[str(gpu)] = job.result()
                except Exception:
                    (root/f"error-g{gpu}.txt").write_text(traceback.format_exc())
        if len(results)==2:
            save(root/"comparison.json",results)
    finally:
        save(root/"released.json",dict(time=time.time()))
