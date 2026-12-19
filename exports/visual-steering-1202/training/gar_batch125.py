"""Disposable GAR B64 capacity trial. Preserve the production B32 recipe."""
import json
import math
import statistics
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.utils._pytree import tree_map

from gar_worker117 import targets
from size_batch32_probe import run_update, signature
from size_worker import SizeWorker


def _join(left, right):
    def combine(x, y):
        if x is None and y is None:
            return None
        assert len(x) == len(y) == 16
        return torch.cat((x, y), dim=0)
    return tree_map(combine, left, right)


def _trial(worker, pairs, row):
    # Match GarWorker.get_train_model_output, with 32 local rows and private
    # counters so the B32 update and guidance receipts remain untouched.
    hist = np.zeros(5, dtype=np.int64)
    def forward(batch):
        obs, actions, lengths, keys = batch
        assert len(actions) == len(lengths) == len(keys) == worker.micro_batch_size == 32
        known = None
        if worker.priority is None:
            hist[0] += len(keys)
        else:
            mask = targets(worker.priority, keys.cpu().numpy(), worker.cfg.actor.seed, worker._rank, i)
            hist[:] += np.bincount(mask[..., [0, 7, 6, 13]].sum((1, 2)), minlength=5)
            known = torch.from_numpy(mask)
        out = SizeWorker.get_train_model_output(worker, (obs, actions, lengths, known, keys))
        events[1].record()
        return out

    native_step = worker.optimizer_step
    def update():
        events[2].record()
        return native_step()

    start = worker.optimizer_steps
    probes = [(p, p.detach().reshape(-1)[:256].float().clone())
              for name, p in worker.model.named_parameters()
              if p.requires_grad and p.numel() and "gemma_expert" in name]
    torch.cuda.reset_peak_memory_stats()
    with patch.object(worker, "get_train_model_output", forward), patch.object(worker, "optimizer_step", update):
        for i in range(15):
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            dist.barrier()
            torch.cuda.synchronize()
            begin = time.perf_counter()
            events[0].record()
            metrics = run_update(worker, pairs[i % 2], i)
            events[3].record()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - begin) * 1000
            loss = float(metrics["loss"])
            assert math.isfinite(loss) and math.isfinite(float(metrics["grad_norm"]))
            row["loss"].append(loss)
            if i == 4:
                changes = [(p.detach().reshape(-1)[:256].float() - old).abs().amax() for p, old in probes]
                row["expert_delta"] = max((x.item() for x in changes), default=0.)
                row["warm_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
                row["warm_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
                torch.cuda.reset_peak_memory_stats()
            if i >= 5:
                row["ms"].append([elapsed] + [x.elapsed_time(y) for x, y in zip(events, events[1:])])
    row.update(hist=hist.tolist(), updates=worker.optimizer_steps - start,
               allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
               reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    assert row["updates"] == 15 and hist.sum() == 15 * 32
    slow = torch.tensor([x[0] for x in row["ms"]] + [row["expert_delta"]], device="cuda")
    dist.all_reduce(slow, op=dist.ReduceOp.MAX)
    assert slow[-1].item() > 0
    times = slow[:-1].tolist()
    row.update(slow_ms=times, median_ms=statistics.median(times),
               windows_per_s=64000 / statistics.median(times), mean_windows_per_s=64000 / statistics.mean(times))


def measure64(worker, job, batches, base_gib=35.0):
    assert (worker._world_size, worker.gradient_accumulation, worker.micro_batch_size,
            worker.global_batch_size, len(batches)) == (2, 1, 16, 32, 4)
    pairs = [_join(batches[j], batches[j+1]) for j in (0, 2)]
    actor = worker.cfg.actor
    original = list(actor.size_retained_layers)
    assert len(original) == 6
    layers = original + [7, 13, 1, 4, 10, 16]
    path = job / f"batch64-rank-{worker._rank}.json"
    data = dict(rank=worker._rank, stage=job.name, batch=64, micro=32, accumulation=1,
                raw=[signature(b) for b in pairs], rows={}, skipped={})
    # Two ranks agree before any FSDP forward. Use the B32 measured 2.83 GiB
    # per added layer at twice the local width, and the same 8 GiB margin.
    previous, peak = 6, 2 * base_gib
    try:
        with patch.object(worker, "micro_batch_size", 32), patch.object(worker, "global_batch_size", 64):
            for attempt in range(2):
                torch.cuda.empty_cache()
                capacity = (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()) / 2**30
                spare = torch.tensor(capacity - peak, device="cuda")
                dist.all_reduce(spare, op=dist.ReduceOp.MIN)
                options = (3, 2, 1, 0) if not attempt else ((6, 5, 4) if job.name == "raw" else (6,))
                for n in options:
                    key = f"retain{n}"
                    need = 8 + 5.66 * (n - previous)
                    if spare.item() >= need:
                        break
                    data["skipped"][key] = dict(spare_gib=spare.item(), need_gib=need)
                else:
                    break
                if n <= previous and attempt:
                    break
                actor.size_retained_layers = layers[:n]
                row = data["rows"][key] = dict(layers=layers[:n], ms=[], loss=[], capacity_gib=capacity)
                retries = torch.cuda.memory_stats()["num_alloc_retries"]
                _trial(worker, pairs, row)
                row["alloc_retries"] = torch.cuda.memory_stats()["num_alloc_retries"] - retries
                previous, peak = n, max(row["warm_allocated_gib"], row["allocated_gib"],
                                        row["reserved_gib"] - 10.0)
                data["skipped"].pop(key, None)
                path.write_text(json.dumps(data, indent=2))
                print(job.name, "B64", key, row["windows_per_s"], peak, flush=True)
    except torch.cuda.OutOfMemoryError as exc:
        data["oom"] = dict(error=str(exc), allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                           reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        raise
    finally:
        actor.size_retained_layers = original
        path.write_text(json.dumps(data, indent=2))
