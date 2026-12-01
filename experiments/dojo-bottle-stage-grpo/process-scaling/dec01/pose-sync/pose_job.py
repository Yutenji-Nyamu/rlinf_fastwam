"""Run the native two-card crossover in the existing checkpoint-gated queue slot."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

PHYSX=Path.home()/"deployment-20261201/dojo-physx-buffer56"
KIT=Path.home()/"deployment-20261130/dojo-kit-reuse56"
sys.path[:0]=[str(PHYSX),str(KIT)]
from physx_job import replay
from reuse_job import read,save,run_bound


def card(spec,root,formal,plan):
    gpu=spec[0]
    settings=read(formal/f"native-g{gpu}.json")
    width=settings["num_envs"]//settings["train_sim_processes"]
    inputs=read(PHYSX/"inputs.json")
    if width not in (8,16) or len(set(inputs["layout_ids"]))!=2 or inputs["chunks"]!=14:
        raise ValueError("Expected the measured two-layout 700-step training tape")
    box=root/f"gpu{gpu}"
    box.mkdir()
    if width==8:
        inputs["layout_ids"]=[inputs["layout_ids"][gpu-5]]
    save(box/"inputs.json",inputs)
    shutil.copyfile(root/"pose_native.py",box/"physx_native.py")
    labels=("base","end") if gpu==5 else ("end","base")
    for label in labels:
        replay(spec,formal,plan,box,label,None)
    # NumPy and torch are in the formal interpreter; the queue uses system Python.
    src=Path(plan["training_source"])
    env=dict(os.environ)
    env.update(read(formal/"training-environment.json"))
    env.update(CUDA_VISIBLE_DEVICES=settings["device_view"]["uuid"],OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=str(src)+":"+env.get("PYTHONPATH",""))
    for name in ("pose_compare","pose_policy"):
        args=[plan["python"],"-uB",str(root/f"{name}.py"),str(formal),str(box),str(gpu)]
        run_bound(args,env,src,box/f"{name}.log",300)
    data=read(box/"matching.json")
    data["same_noise_policy"]=read(box/"policy.json")
    data["order"]=labels
    return data


def run_job(root,full,plan):
    root=Path(root)
    if sorted(spec[0] for spec in full)!=[5,6] or plan["task"]!="put_bottles_into_dustbin":
        raise ValueError("Expected the GPU5/6 bottle GRPO pair")
    formal=Path(plan["training_source"]).parent
    save(root/"started.json",dict(time=time.time(),step=read(root/"ready.json")["step"]))
    try:
        with ThreadPoolExecutor(2) as pool:
            jobs={s[0]:pool.submit(card,s,root,formal,plan) for s in full}
            rows={}
            for gpu,job in jobs.items():
                try:
                    rows[str(gpu)]=job.result()
                except Exception:
                    (root/f"error-g{gpu}.txt").write_text(traceback.format_exc())
        if len(rows)==2:
            save(root/"comparison.json",rows)
    finally:
        save(root/"released.json",dict(time=time.time()))
