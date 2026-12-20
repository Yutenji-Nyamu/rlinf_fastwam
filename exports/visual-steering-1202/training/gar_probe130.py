"""Reuse the guided parity test on the latest autonomous checkpoint.
Compare rank-local storage, two-writer storage and a fresh cache object.
All optimization steps are disposable, under an isolated logger directory.
"""
import copy
import json
import math
import time
from unittest.mock import patch

import torch
import torch.distributed as dist
from omegaconf import open_dict
from torch.utils._pytree import tree_map

from gar_guided_worker126 import schedule, rng, continuous, snapshots, run_update
from gar_prefix130 import GarWorker125


class SharedProbe130(GarWorker125):
    def build_dataloader(self, data_paths, eval_dataset=False):
        self.cfg.data.num_workers = 0
        return super().build_dataloader(data_paths, eval_dataset)

    def measure123(self):
        a, job, rank = self.cfg.actor, self.job117, self._rank
        assert job.name == "guided" and job.parent.name == "shared130"
        assert self.priority is not None and len(a.size_retained_layers) == 12
        assert self._world_size == 2 and self.micro_batch_size == 16
        batches = schedule(self, job)
        params = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad and p.numel()]
        init = snapshots(params, False)
        opt = tree_map(lambda t: t.detach().to("cpu", copy=True) if torch.is_tensor(t)
                       else copy.deepcopy(t), self.optimizer.state_dict())
        sched = copy.deepcopy(self.lr_scheduler.state_dict())
        scale = copy.deepcopy(self.grad_scaler.state_dict())
        steps = self.optimizer_steps
        frames = {}
        report = {"rank": rank, "params": sum(p.numel() for n, p in params), "runs": {}}
        output = job / f"shared-{rank}.json"
        for mode in ("private", "shared", "reopen"):
            if hasattr(self, "_prefix125"):
                del self._prefix125
            with open_dict(a):
                a.gar_shared130 = mode != "private"
            self.optimizer.zero_grad(set_to_none=True)
            self.optimizer.state.clear()
            self.optimizer.load_state_dict(copy.deepcopy(opt))
            self.lr_scheduler.load_state_dict(copy.deepcopy(sched))
            self.grad_scaler.load_state_dict(copy.deepcopy(scale))
            self.optimizer_steps = steps
            with torch.no_grad():
                for n, p in params:
                    p.copy_(init[n])
            self.step117 = 0
            self.loss118.clear()
            self.hist[:] = 0
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            dist.barrier()
            run = dict(check={}, inputs=[], loss=[], rng=[], warm=[], ms=[])
            def compare(key, gradient):
                now = snapshots(params, gradient)
                if mode == "private":
                    frames[key] = now
                previous = frames[key]
                run["check"][key] = previous.keys() == now.keys() and all(
                    torch.equal(v, previous[n]) for n, v in now.items())
            for i, batch in enumerate(batches):
                if i < 2:
                    original = self.optimizer_step
                    def update():
                        compare(f"grad{i}", True)
                        return original()
                    with patch.object(self, "optimizer_step", new=update):
                        loss = float(run_update(self, batch, i, run["inputs"])["loss"])
                    compare(f"weights{i}", False)
                else:
                    dist.barrier()
                    torch.cuda.synchronize()
                    before = time.perf_counter()
                    loss = continuous(self, batch, i)
                    torch.cuda.synchronize()
                    run["ms"].append(1000 * (time.perf_counter() - before))
                assert math.isfinite(loss)
                run["loss"].append(loss)
                run["rng"].append(rng())
                run["warm"].append(self._prefix125.recent[-1])
            compare("final", False)
            run.update(hist=self.hist.tolist(), bank=self._prefix125.stats(),
                       peak=torch.cuda.max_memory_allocated()/2**30)
            report["runs"][mode] = run
            base = report["runs"]["private"]
            run["equal"] = all(run["check"].values()) and all(
                run[k] == base[k] for k in ("inputs", "loss", "rng", "hist"))
            tmp = output.with_suffix(".part")
            tmp.write_text(json.dumps(report))
            tmp.replace(output)
            print("prefix-test", rank, mode, run["equal"], sum(run["warm"]), flush=True)
