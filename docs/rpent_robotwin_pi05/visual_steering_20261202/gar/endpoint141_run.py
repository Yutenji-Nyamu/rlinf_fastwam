"""Call only from a checkpoint handoff. This entry never changes queue ownership."""
from pathlib import Path
from endpoint141_runtime import add_endpoint_path
import json
import os
import subprocess
import sys
import time
from omegaconf import OmegaConf, open_dict


def main(mode, here, base):
    if mode not in ("check","run") or not __debug__:
        raise ValueError("Use check or run with asserts enabled")
    from endpoint141_probe import Probe141
    from targets140 import recipe, sha
    from gar_checkpoint125 import WEIGHTS
    from targets140 import TEACHER
    import torch
    assert here.name == "endpoint141" and here.parent.name == "gar117"
    selected = json.loads((here.parent / "raw-selection/selected.json").read_bytes())
    teacher = Path(selected["checkpoint"])
    assert selected["success"] == 184 and teacher.name == "global_step_50000"
    cfg = OmegaConf.load(sorted(teacher.parents[1].glob("launches/*/size_ranking.yaml"))[-1])
    add_endpoint_path(cfg)
    root = here / "runs" / str(time.time_ns())
    job = root / "endpoint141-probe"
    cfg.runner.logger.log_path = str(root)
    cfg.runner.logger.experiment_name = job.name
    cfg.runner.resume_dir = None
    cfg.runner.max_steps = 32
    cfg.runner.save_interval = -1
    cfg.actor.group_name = "Endpoint141"
    cfg.data.num_workers = 0
    assert str(cfg.cluster.component_placement.actor.placement) == "5,6"
    a = cfg.actor
    assert a.global_batch_size == 32 and a.micro_batch_size == 16
    assert not a.gar_parent and a.gar_shared130 and a.gar_compact125
    assert a.gar_prefix125 == "cache_full" and len(a.size_retained_layers) == 12
    assert not a.get("size_recompute") and not a.get("size_checkpoint_trial")
    bank = here / "first32.pt"
    if mode == "check":
        assert sha(teacher/WEIGHTS) == TEACHER
    source = base / "training"
    entry = (source/"size_entry.py").read_text().replace(
        "from size_worker import SizeWorker", "from endpoint141_probe import Probe141 as SizeWorker"
        ).replace("runner.run()", "actor.measure141().wait()")
    assert "Probe141 as SizeWorker" in entry and "actor.measure141().wait()" in entry
    compile(entry,"size_entry.py","exec")
    if mode == "check" and not bank.exists():
        print("CHECK141 pending CPU fixture", flush=True)
        return
    b = torch.load(bank,map_location="cpu",weights_only=True,mmap=True)
    assert b["recipe"] == recipe(cfg) and b["smoke"] and len(b["digests"]) == 32
    assert b["noise"].shape == (2,32,50,32) and b["target"].shape == (2,32,50,14)
    with open_dict(a):
        a.teacher140 = str(teacher)
        a.bank140 = str(bank)
        a.bank_sha140 = sha(bank)
    if mode=="check":
        print("CHECK141 ready",a.bank_sha140,flush=True)
        return
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,6"
    job.mkdir(parents=True)
    (job/"size_entry.py").write_text(entry)
    driver = job/"acceptance_driver.py"
    driver.write_bytes((source/driver.name).read_bytes())
    OmegaConf.save(cfg,job/"size_ranking.yaml")
    cmd = [sys.executable,"-Bu",str(driver),"--config-dir",str(job),"--config-name","size_ranking",
           "--runtime",str(base/"rlinf"),"--receipt-dir",str(job),"--namespace","VisualSteeringSftEndpoint141"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str,(here,source,base/"rlinf",base/"ops"))),
               JAX_PLATFORMS="cpu",XLA_PYTHON_CLIENT_PREALLOCATE="false",
               RLINF_CODE_WORKING_DIR=str(base/"rlinf"),RLINF_PATH_ENV_MERGE_MODE="override")
    print(time.ctime(), "start endpoint141", job, flush=True)
    with (job/"driver.log").open("xb") as stream:
        proc = subprocess.Popen(cmd,cwd=base,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=420)
        except subprocess.TimeoutExpired:
            proc.terminate()
            rc = proc.wait(timeout=155)
    outcome = json.loads((job/"outcome.json").read_bytes())
    print(time.ctime(),"done",rc,outcome["cleanup_completed"],flush=True)
    if not outcome["cleanup_completed"] or rc != 0:
        raise RuntimeError("Verify trial driver.log and namespace receipt")


if __name__ == "__main__":
    main(sys.argv[1],Path(__file__).resolve().parent,Path.cwd())
