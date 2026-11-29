"""Confirm the four-worker choice with the exact frozen policy before the new learner starts."""
import json
import os
from pathlib import Path
import subprocess
import time
from scaling_trial import ROOT, child, finish, save

def start(cfg,script):
    if cfg["gpu"]!=5 or os.environ.get("DOJO_RESET_PAIR_CHILD"):
        return
    assert os.environ["DOJO_PRIVATE_GPU_VIEW"]==cfg["device_view"]["uuid"]
    root=ROOT/"selected"
    root.mkdir(exist_ok=True)
    box=root/"gpu5"
    try:box.mkdir()
    except FileExistsError:return
    begin=time.time()
    deploy=Path(cfg["output"]).parent
    plan=json.loads((deploy/"plan.json").read_text())
    n=cfg["train_sim_processes"]
    (box/"active-renderer.json").write_bytes((deploy/"active-renderer.json").read_bytes())
    save(box/"spec.json",dict(start=begin,processes=n,key=cfg["authkey"],widths=[32//n]*n))
    procs=[]
    try:
        for i in range(n):
            part=box/f"part{i}";part.mkdir()
            procs.append(child(dict(cfg,bottle_geometry=False,train_sim_processes=1),script,part,32//n,i,part/"env.sock",
                         dict(DOJO_SCALING_CHILD="1",DOJO_SCALING_POLICY="1",ROBODOJO_RUN_ID=f"selected_g5_p{i}"),60600))
        env={**os.environ,**json.loads((deploy/"training-environment.json").read_text()),"CUDA_VISIBLE_DEVICES":cfg["device_view"]["uuid"],"OMP_NUM_THREADS":"2"}
        env["PYTHONPATH"]=plan["training_source"]+":"+env.get("PYTHONPATH","")
        with (box/"policy.log").open("w") as log:
            model=subprocess.Popen([plan["python"],"-uB",str(Path(__file__).with_name("dual_policy.py")),str(root),str(deploy),"5"],env=env,cwd=plan["training_source"],stdout=log,stderr=subprocess.STDOUT)
        procs.append(model)
        while time.time()-begin<690 and model.poll() is None:
            if any(p.poll() is not None for p in procs[:-1]) and not (box/"closing").exists():break
            time.sleep(1)
    finally:
        finish(procs)
        save(box/"release.json",dict(time=time.time(),complete=(box/"result.json").is_file(),exits=[x.returncode for x in procs]))
