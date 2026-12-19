"""Disposable dual-rank A/B: identical B32, compare two updates, then time without copying gradients."""
import copy
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_map

from gar_worker117 import GarWorker
from size_batch32_probe import disk_batch, run_update, signature
from size_worker import SizeWorker


def stop_image_text_gradient(model):
    """No prompts. Prefix queries cannot read the action tokens in pi0.5."""
    tower = model.paligemma_with_expert.paligemma
    if hasattr(model, "size_prompts") or any(p.requires_grad for p in tower.parameters()):
        raise ValueError("Requires frozen image/text and no prompts")
    layers = tower.language_model.layers
    assert len(layers) == 18
    def freeze(module, inputs):
        x, = inputs
        return (x.detach(),)
    return [layer.self_attn.o_proj.register_forward_pre_hook(freeze) for layer in layers]


def snapshots(params, grad):
    out = {}
    for name, p in params:
        value = p.grad if grad else p
        if value is not None and value.numel():
            out[name] = value.detach().to(device='cpu', copy=True)
    return out


def measure(worker, gar):
    job = Path(worker.cfg.runner.logger.log_path) / worker.cfg.runner.logger.experiment_name
    rank = worker._rank
    assert worker.micro_batch_size == 16 and worker.gradient_accumulation == 1 and worker._world_size == 2
    params = [(n, p) for n, p in worker.model.named_parameters() if p.requires_grad and p.numel()]
    local = torch.tensor(sum(p.numel() for _, p in params), device="cuda", dtype=torch.int64)
    dist.all_reduce(local)
    expected = (693422112 + (14336 if worker.priority is not None else 0)) if gar else 786432
    assert local.item() == expected
    start = snapshots(params, False)
    # AdamW may already contain preallocated moments. Keep the pristine copy off GPU.
    opt = tree_map(lambda t: t.detach().to("cpu", copy=True) if torch.is_tensor(t) else copy.deepcopy(t),
                   worker.optimizer.state_dict())
    sched = copy.deepcopy(worker.lr_scheduler.state_dict())
    scaler = copy.deepcopy(worker.grad_scaler.state_dict())
    count = worker.optimizer_steps
    batches = [disk_batch(worker, job / f"batch-{i}-{rank}.pt", with_keys=True) for i in range(4)]
    rows = {}
    refs = {}
    report = dict(rank=rank, stage=job.name, device=torch.cuda.get_device_name(), torch=torch.__version__,
                  raw=[signature(b) for b in batches], local_elements=sum(p.numel() for _, p in params), rows=rows)
    a = worker.cfg.actor
    layers = list(a.size_retained_layers)
    modes = ["base", "stop", "stop_plus", "repeat"] if gar else ["base", "defer", "repeat"]
    supplement = job.parent.name in ("catch125", "prefix125")
    grid = gar and job.parent.name in ("layers123", "catch125", "prefix125")
    trials = None
    if grid:
        from gar_modes124 import Experiments, variants
        modes = variants() + ["live125"]
        if job.name == "guided" or supplement:
            # Prioritize testable B32/B64 and prefix reuse within the existing slot.
            modes = ["base", "retain12", "capacity", "cache_fill", "cache_full", "cache", "live125"]
        if supplement:
            modes = ["base", "cache_fill", "cache_full", "live125", "prefetch", "fuse"]
            if job.parent.name == "catch125":
                modes.append("capacity")
        trials = Experiments(worker, batches)
        report["planned"] = modes
        report["skipped"] = {}
    additions = {"stop_plus": [7, 13], "retain12": [1, 4, 7, 10, 13, 16],
                 "retain15": [1, 4, 7, 10, 13, 16, 3, 9, 15]}
    additions["retain18"] = [i for i in range(18) if i not in layers]
    last = 0
    for mode in modes:
        if mode == "stage" and job.name == "raw":
            from gar_resume124 import restore_ab
            torch.cuda.empty_cache()
            restore_ab(worker, job, batches, params, snapshots)
        if mode == "live125":
            from gar_prefix125 import prefix_update
            choice = None
            for candidate in ("cache_full",) if supplement else ("cache", "cache_full"):
                ok = torch.tensor(int(rows.get(candidate, {}).get("equal", False)), device="cuda")
                dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                if ok.item():
                    choice = candidate
                    break
            if not choice:
                report["skipped"][mode] = "No exact KV mode"
                continue
            report["live125_mode"] = choice
            trials.cache = None
            trials.step = lambda mode, i: prefix_update(worker, choice)
        extra = additions.get(mode, [])
        # In the follow-up trial use the already checked 12-layer retention for both misses and hits.
        if supplement and mode in ("cache_fill", "cache_full", "live125"):
            extra = additions["retain12"]
        if extra:
            # Measure available room on both cards. Extrapolate from the prior successful level.
            spare = torch.tensor(torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()
                                 - torch.cuda.max_memory_allocated(), device="cuda")
            dist.all_reduce(spare, op=dist.ReduceOp.MIN)
            required = 8 + 3.3 * (len(extra) - last)
            if spare.item() < required * 2**30:
                report.setdefault("skipped", {})[mode] = dict(spare_gib=spare.item()/2**30, need_gib=required)
                continue
            last = len(extra)
        if mode.startswith("cache") and mode != "cache_fill" and "cache_fill" not in rows:
            continue
        worker.optimizer.zero_grad(set_to_none=True)
        worker.optimizer.state.clear()
        worker.optimizer.load_state_dict(copy.deepcopy(opt))
        worker.lr_scheduler.load_state_dict(copy.deepcopy(sched))
        worker.grad_scaler.load_state_dict(copy.deepcopy(scaler))
        worker.optimizer_steps = count
        with torch.no_grad():
            for name, p in params:
                p.copy_(start[name])
        if gar:
            worker.hist[:] = 0
            worker.step117 = 0
            worker.loss118.clear()
        else:
            a.size_defer_loss_read = mode == "defer"
        if mode == "capacity":
            from gar_batch125 import measure64
            a.size_retained_layers = layers
            measure64(worker, job, batches, rows["base"]["allocated_gib"])
            continue
        a.size_retained_layers = layers + extra
        retries125 = torch.cuda.memory_stats()["num_alloc_retries"]
        torch.cuda.empty_cache()
        handles = stop_image_text_gradient(worker.model.module) if mode.startswith("stop") else []
        if trials:
            trials.prepare(mode)
        checked = {}
        digests = []
        def verify(tag, current):
            if mode == "base":
                refs[tag] = current
            reference = refs[tag]
            ok = current.keys() == reference.keys() and all(torch.equal(v, reference[k]) for k, v in current.items())
            checked[tag] = dict(equal=ok, elements=sum(v.numel() for v in current.values()))
        losses = []
        step_fn = worker.optimizer_step
        # Compare two actual optimizer updates, including the full trainable FSDP shards.
        for i in range(2):
            def capture():
                verify(f"grad{i}", snapshots(params, True))
                return step_fn()
            with (trials.step(mode, i) if trials else nullcontext()), patch.object(worker, "optimizer_step", new=capture):
                metrics = run_update(worker, batches[i], i, digests)
            verify(f"weights{i}", snapshots(params, False))
            losses.append(float(metrics["loss"]))
        timings = []
        for i in range(2, 15):
            if i == 5:
                torch.cuda.reset_peak_memory_stats()
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            def update():
                events[2].record()
                return step_fn()
            forward_fn = worker.get_train_model_output
            def forward(batch):
                out = forward_fn(batch)
                events[1].record()
                return out
            with patch.object(worker, "get_train_model_output", new=forward), patch.object(
                    worker, "optimizer_step", new=update), (trials.step(mode, i) if trials else nullcontext()):
                dist.barrier()
                torch.cuda.synchronize()
                begin = time.perf_counter()
                events[0].record()
                metrics = run_update(worker, batches[i % len(batches)], i)
                events[3].record()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
            losses.append(float(metrics["loss"]))
            if i >= 5:
                timings.append([elapsed * 1000] + [x.elapsed_time(y) for x, y in zip(events, events[1:])])
        assert all(map(math.isfinite, losses))
        for handle in handles:
            handle.remove()
        row = rows[mode] = dict(loss=losses, inputs=digests, checked=checked, ms=timings,
                                alloc_retries=torch.cuda.memory_stats()["num_alloc_retries"] - retries125,
                                hist=worker.hist.tolist() if gar else None,
                                allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                                reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        row["equal"] = all(s["equal"] for s in checked.values()) and all(
            row[k] == rows["base"][k] for k in ("loss", "inputs", "hist"))
        if trials:
            trials.finish(mode, row)
            if mode == "live125":
                row["live"] = worker._prefix125.stats()
                row["applied"] = row["live"]["warm_batches"] == 11
                del worker._prefix125
                del trials.step
        (job / f"speed-rank-{rank}.json").write_text(json.dumps(report, indent=2))
        print(job.name, mode, row["equal"], row["allocated_gib"], flush=True)
    if grid and not supplement and "capacity" not in modes:
        from gar_batch125 import measure64
        refs.clear()
        del trials
        torch.cuda.empty_cache()
        a.size_retained_layers = layers
        worker.optimizer.zero_grad(set_to_none=True)
        worker.optimizer.state.clear()
        worker.optimizer.load_state_dict(copy.deepcopy(opt))
        worker.lr_scheduler.load_state_dict(copy.deepcopy(sched))
        worker.grad_scaler.load_state_dict(copy.deepcopy(scaler))
        worker.optimizer_steps = count
        with torch.no_grad():
            for name, p in params:
                p.copy_(start[name])
        if gar:
            worker.hist[:] = 0
            worker.step117 = 0
            worker.loss118.clear()
        measure64(worker, job, batches, rows["base"]["allocated_gib"])


def trial_loader(worker, fn, data_paths, eval_dataset):
    # Only four batches are read in this disposable trial. The first raw trial
    # measured full worker startup. Time only the subsequently replayed batches.
    if (worker.cfg.runner.logger.experiment_name in ("guided", "soft") or
            Path(worker.cfg.runner.logger.log_path).name in ("layers123", "catch125", "prefix125")):
        worker.cfg.data.num_workers = 0
    return fn(data_paths, eval_dataset)


class GarSpeed123(GarWorker):
    def build_dataloader(self, data_paths, eval_dataset=False):
        return trial_loader(self, super().build_dataloader, data_paths, eval_dataset)

    def measure123(self):
        measure(self, True)


class SoftSpeed123(SizeWorker):
    def build_dataloader(self, data_paths, eval_dataset=False):
        return trial_loader(self, super().build_dataloader, data_paths, eval_dataset)

    def measure123(self):
        measure(self, False)
