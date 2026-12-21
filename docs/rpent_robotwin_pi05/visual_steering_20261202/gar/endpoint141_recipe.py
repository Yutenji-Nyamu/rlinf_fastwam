"""Prepare, but do not launch, a dedicated Direct config and existing acceptance entry."""
from pathlib import Path
import json
import time
import sys
from omegaconf import OmegaConf, open_dict

from endpoint141_student import Fresh141
from endpoint141_runtime import add_endpoint_path
from endpoint141_bank import spec, sha, TEACHER
from gar_checkpoint125 import WEIGHTS
import torch


def make_config(template, teacher, root, bank):
    cfg = OmegaConf.load(template)
    add_endpoint_path(cfg)
    assert str(cfg.cluster.component_placement.actor.placement) == "5,6"
    cfg.runner.max_steps = 6000
    cfg.runner.save_interval = 500
    cfg.runner.resume_dir = None
    cfg.runner.logger.log_path = str(root)
    cfg.runner.logger.experiment_name = "gar141-direct"
    a = cfg.actor
    assert a.global_batch_size == 32 and a.micro_batch_size == 16
    assert not a.gar_parent and not cfg.data.size_guided and cfg.data.size_phase_clip
    assert a.gar_shared130 and a.gar_compact125 and a.gar_prefix125 == "cache_full"
    assert len(a.size_retained_layers) == 12
    a.group_name = "GAR141Direct"
    assert a.optim.lr == 2.5e-5 and a.optim.adam_beta1 == .9 and a.optim.adam_beta2 == .95
    # Transfer 5% warmup from single-task Direct and the native GAR scheduler shape.
    a.optim.total_training_steps = cfg.runner.max_steps
    a.optim.lr_warmup_steps = 300
    a.optim.weight_decay = 1e-10
    with open_dict(a):
        a.teacher140 = str(teacher)
        a.bank141 = str(bank)
        a.gar_keep = [2000,4000,6000]
    return cfg


def prepare(template, teacher, root, bank, training):
    if not all(p.is_absolute() for p in (template,teacher,root,bank,training)):
        raise ValueError("Pass absolute paths")
    cfg = make_config(template,teacher,root,bank)
    ids, meta = spec(cfg,cfg.runner.max_steps)
    payload = torch.load(bank,map_location="cpu",mmap=True,weights_only=True)
    assert sha(teacher / WEIGHTS) == TEACHER and payload["meta"] == meta
    assert payload["target"].shape == (len(ids),50,14)
    assert torch.equal(payload["frames"],torch.from_numpy(ids))
    with open_dict(cfg.actor):
        cfg.actor.bank_sha141 = sha(bank)
    job = root/cfg.runner.logger.experiment_name
    recipe = dict(meta=meta,target_sha=cfg.actor.bank_sha141,
                  optimizer=OmegaConf.to_container(cfg.actor.optim,resolve=True),batch=32,save=500)
    receipt = job/"recipe141.json"
    if job.exists():
        assert json.loads(receipt.read_bytes()) == recipe
    else:
        job.mkdir(parents=True)
        receipt.write_text(json.dumps(recipe,indent=2))
    launch = job/"launches"/str(time.time_ns())
    launch.mkdir(parents=True)
    src = (training/"size_entry.py").read_text()
    old = "from size_worker import SizeWorker"
    assert src.count(old)==1
    (launch/"size_entry.py").write_text(src.replace(old,"from endpoint141_student import Fresh141 as SizeWorker"))
    (launch/"acceptance_driver.py").write_bytes((training/"acceptance_driver.py").read_bytes())
    OmegaConf.save(cfg,launch/"size_ranking.yaml")
    print(launch)


if __name__=="__main__":
    assert __debug__
    prepare(*map(Path,sys.argv[1:]))
