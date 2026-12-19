"""Isolated two-card guided GAR trial, exercising the actual lazy cache and compact saves."""
from collections import Counter
from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

from omegaconf import open_dict
import torch
import torch.distributed as dist
from torch.utils._pytree import tree_map

import gar_checkpoint125 as ckpt
from gar_modes124 import fusion
from gar_prefix125 import GarWorker125
from gar_speed_worker123 import snapshots
from size_batch32_probe import disk_batch, run_update, signature


def schedule(worker, job):
    batches = [disk_batch(worker, job / f"batch-{i}-{worker._rank}.pt", with_keys=True)
               for i in range(8)]
    def rotate(b, i):
        return tree_map(lambda t: t.roll(i, 0) if t is not None else None, b)
    a, b = batches[:2]
    mixed = tree_map(lambda x, y: torch.cat([x[:8], y[8:]]) if x is not None else None, a, b)
    # Both cold, both hit after reordering, rank 1 cold, both hit, rank 0 cold.
    first = [a, rotate(a, 7), b if worker._rank else a, mixed if worker._rank else rotate(a, 3),
             a if worker._rank else b]
    return first + batches[2:] + [rotate(mixed if i % 3 == 0 else batches[i % 8], i+1) for i in range(10)]


def continuous(worker, batch, step):
    worker.set_global_step(step + 1)
    worker.data_iter = iter([batch])
    return float(worker.run_training()["loss"])


def rng():
    return signature((torch.get_rng_state(), torch.cuda.get_rng_state()))


class Guided126(GarWorker125):
    def build_dataloader(self, data_paths, eval_dataset=False):
        self.cfg.data.num_workers = 0
        return super().build_dataloader(data_paths, eval_dataset)

    def measure123(self):
        rank, job = self._rank, self.job117
        assert self.priority is not None and self._world_size == 2 and self.micro_batch_size == 16
        assert job.name == "guided" and job.parent.name == "guided126"
        a = self.cfg.actor
        batches = schedule(self, job)
        ref, rows = {}, {}
        params = [(n,p) for n,p in self.model.named_parameters() if p.requires_grad and p.numel()]
        numel = torch.tensor(sum(p.numel() for _,p in params), device="cuda")
        dist.all_reduce(numel)
        assert numel.item() == 693436448
        state = snapshots(params, False)
        opt = tree_map(lambda t: t.detach().to("cpu", copy=True) if torch.is_tensor(t) else copy.deepcopy(t),
                       self.optimizer.state_dict())
        sched, scale = copy.deepcopy(self.lr_scheduler.state_dict()), copy.deepcopy(self.grad_scaler.state_dict())
        steps = self.optimizer_steps
        layers = list(a.size_retained_layers)
        assert len(layers) == 6
        path = job / f"report-{rank}.json"
        report = dict(rank=rank, params=sum(p.numel() for _,p in params), rows=rows)
        def flush():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report))
            tmp.replace(path)
        for name in ("base", "live6", "live12", "parallel12", "fused12"):
            reuse = name != "base"
            with open_dict(a):
                a.gar_prefix125 = "cache_full" if reuse else None
                a.gar_parallel_gather126 = name == "parallel12"
                a.size_retained_layers = layers + ([1,4,7,10,13,16] if name.endswith("12") else [])
            if hasattr(self, "_prefix125"):
                if self._prefix125.pool is not None:
                    self._prefix125.pool.shutdown()
                del self._prefix125
            self.optimizer.zero_grad(set_to_none=True)
            self.optimizer.state.clear()
            self.optimizer.load_state_dict(copy.deepcopy(opt))
            self.lr_scheduler.load_state_dict(copy.deepcopy(sched))
            self.grad_scaler.load_state_dict(copy.deepcopy(scale))
            self.optimizer_steps = steps
            with torch.no_grad():
                for n,p in params:
                    p.copy_(state[n])
            self.step117 = 0
            self.loss118.clear()
            self.hist[:] = 0
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            calls = Counter()
            data = dict(checked={}, inputs=[], loss=[], rng=[], ms=[], warm=[])
            def check(tag, grad):
                now = snapshots(params, grad)
                if not reuse:
                    ref[tag] = now
                old = ref[tag]
                data["checked"][tag] = (old.keys() == now.keys()
                                          and all(torch.equal(x,now[n]) for n,x in old.items()))
            with fusion(calls) if name == "fused12" else nullcontext():
                for i,batch in enumerate(batches):
                    if i < 4:
                        original = self.optimizer_step
                        def update():
                            check(f"grad{i}", True)
                            return original()
                        with patch.object(self, "optimizer_step", new=update):
                            loss = float(run_update(self, batch, i, data["inputs"])["loss"])
                        check(f"weights{i}", False)
                    else:
                        dist.barrier()
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        loss = continuous(self, batch, i)
                        torch.cuda.synchronize()
                        data["ms"].append((time.perf_counter() - t) * 1000)
                    assert math.isfinite(loss)
                    data["loss"].append(loss)
                    data["rng"].append(rng())
                    if reuse:
                        data["warm"].append(self._prefix125.recent[-1])
            check("weights20", False)
            data.update(hist=self.hist.tolist(), fusion=calls["fused"],
                        allocated=torch.cuda.max_memory_allocated()/2**30,
                        reserved=torch.cuda.max_memory_reserved()/2**30)
            if reuse:
                data["live"] = self._prefix125.stats()
            rows[name] = data
            data["equal"] = all(data["checked"].values()) and all(
                data[k] == rows["base"][k] for k in ("inputs", "loss", "hist", "rng"))
            data["applied"] = (not reuse or data["warm"] == [False,True,False,True,False]+[False]*6+[True]*10)
            if name == "fused12":
                data["applied"] &= calls["fused"] > 0
            flush()
            print(name, data["equal"], data["applied"], flush=True)
        del ref, state
        # A pair of independent snapshots. Exercise a real update on both sides of a reload.
        with open_dict(a):
            a.size_retained_layers = layers
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        report["saves"] = []
        def save(step):
            folder = job / "test-saves" / f"global_step_{step}"
            ckpt.save(self, str(folder / "actor"), step)
            report["saves"].append(json.loads((folder/"size_complete.json").read_text()))
            flush()
            return folder
        saved = save(21)
        before = rng()
        y = continuous(self, batches[1], 21)
        end, final = rng(), snapshots(params, False)
        save(22)
        self.optimizer.zero_grad(set_to_none=True)
        del self._prefix125
        assert ckpt.resume(self, str(saved/"actor"))
        self.step117 = 21
        same_rng = rng() == before
        y2 = continuous(self, batches[1], 21)
        restored = snapshots(params, False)
        report["restore"] = dict(rng_before=same_rng, rng_after=rng()==end, losses=[y,y2],
                                 weights=all(torch.equal(v,restored[k]) for k,v in final.items()))
        flush()
