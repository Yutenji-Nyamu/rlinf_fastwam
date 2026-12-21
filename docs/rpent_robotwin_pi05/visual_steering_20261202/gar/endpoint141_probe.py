"""Bounded A/B on real two-rank optimizer updates using one official B32."""
import copy
import json
import time
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
import torch.distributed as dist
from omegaconf import open_dict
from torch.utils._pytree import tree_map
from rlinf.utils.pytree import register_pytree_dataclasses
from size_pools import build_loader
from gar_checkpoint125 import WEIGHTS, load_weights
from gar_prefix130 import GarWorker125
from gar_speed_worker123 import snapshots
from size_batch32_probe import run_update, signature
from endpoint141_direct import Direct141, forward
from targets140 import TEACHER, sha, recipe


class Probe141(Direct141):
    def model_provider_func(self):
        net = GarWorker125.model_provider_func(self)
        a = self.cfg.actor
        assert not a.gar_parent and not self.cfg.runner.resume_dir
        assert self.job117.name == "endpoint141-probe"
        self.teacher = Path(a.teacher140)
        assert sha(self.teacher / WEIGHTS) == TEACHER and sha(a.bank140) == a.bank_sha140
        net.load_state_dict(load_weights(self.teacher / WEIGHTS), strict=True)
        self.targets140 = torch.load(a.bank140, weights_only=True, map_location="cpu", mmap=True)
        b = self.targets140
        assert b["smoke"] and b["recipe"] == recipe(self.cfg)
        assert b["replicas"] == 2 and len(b["digests"]) == 32
        net.sft_forward = MethodType(forward, net)
        return net

    def build_dataloader(self, data_paths, eval_dataset=False):
        assert not eval_dataset
        self.cfg.data.num_workers = 0
        return build_loader(self.cfg, self._world_size, self._rank, sequential_frames=32)

    def save_checkpoint(self, *args, **kwargs):
        raise RuntimeError("No training artifacts for a probe")

    def measure141(self):
        a = self.cfg.actor
        assert self._world_size == 2 and self.micro_batch_size == 16 and self.gradient_accumulation == 1
        assert a.gar_shared130 and len(a.size_retained_layers) == 12
        obs, action, _, keys = next(self.data_iter)
        register_pytree_dataclasses(obs)
        assert torch.equal(torch.as_tensor(keys), torch.arange(self._rank, 32, 2))
        # First 32 starts are all in the initial 272-step trajectory.
        batch = tree_map(lambda v: torch.as_tensor(v) if v is not None else v,
                         (obs, action, torch.full((16,), 50), keys))
        params = [(n,p) for n,p in self.model.named_parameters() if p.requires_grad and p.numel()]
        base = snapshots(params, False)
        opt = copy.deepcopy(self.optimizer.state_dict())
        sched = copy.deepcopy(self.lr_scheduler.state_dict())
        scaler = copy.deepcopy(self.grad_scaler.state_dict())
        start_steps = self.optimizer_steps
        ref = {}
        report = dict(rank=self._rank, trainable=sum(p.numel() for _,p in params), runs={})
        out = self.job117 / f"trial-{self._rank}.json"
        def flush():
            partial = out.with_suffix(".tmp")
            partial.write_text(json.dumps(report))
            partial.replace(out)
        for name in ("plain12", "shared12"):
            reuse = name == "shared12"
            with open_dict(a):
                a.gar_shared130 = reuse
                a.gar_prefix125 = "cache_full" if reuse else None
            self.optimizer.zero_grad(set_to_none=True)
            self.optimizer.state.clear()
            self.optimizer.load_state_dict(copy.deepcopy(opt))
            self.lr_scheduler.load_state_dict(copy.deepcopy(sched))
            self.grad_scaler.load_state_dict(copy.deepcopy(scaler))
            self.optimizer_steps = start_steps
            self.step117 = 0
            self.loss118.clear()
            with torch.no_grad():
                for n,p in params:
                    p.copy_(base[n])
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            r = dict(ms=[], loss=[], checked={})
            report["runs"][name] = r
            def check(tag, grad):
                now = snapshots(params, grad)
                if not reuse:
                    ref[tag] = now
                r["checked"][tag] = (set(ref[tag]) == set(now) and all(
                    torch.equal(v,ref[tag][n]) for n,v in now.items()))
                if grad:
                    r["gradient_numel"] = sum(t.numel() for t in now.values())
            for i in range(10):
                if i < 2:
                    original = self.optimizer_step
                    def update():
                        check(f"gradient_{i}",True)
                        return original()
                    with patch.object(self,"optimizer_step",new=update):
                        value = run_update(self,batch,i)
                    check(f"updated_{i}",False)
                else:
                    dist.barrier()
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    value = run_update(self,batch,i)
                    torch.cuda.synchronize()
                    r["ms"].append(round(1000*(time.perf_counter()-started),3))
                r["loss"].append(float(value["loss"]))
                r["allocated_gib"] = torch.cuda.max_memory_allocated()/2**30
                r["reserved_gib"] = torch.cuda.max_memory_reserved()/2**30
                flush()
            check("final", False)
            r["updated"] = any(not torch.equal(v,base[n]) for n,v in snapshots(params,False).items())
            if reuse:
                r["loss_equal"] = report["runs"]["plain12"]["loss"] == r["loss"]
                r["warm_batches"] = self._prefix125.warm_batches
                r["shared"] = self._prefix125.shared
            flush()
            dist.barrier()
