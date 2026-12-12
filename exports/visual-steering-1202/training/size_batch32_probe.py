"""Controlled two-rank capacity trial through the installed RLinf SFT update."""
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_flatten, tree_map

from rlinf.utils.pytree import register_pytree_dataclasses
from size_recompute_probe import cpu_shards
from size_worker import save_atomic


def signature(tree):
    values, _ = tree_flatten(tree)
    digest = hashlib.sha256()
    for value in values:
        if value is None:
            digest.update(b"None")
            continue
        t = torch.as_tensor(value).detach().cpu().contiguous()
        digest.update(str((tuple(t.shape), t.dtype)).encode())
        digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def disk_batch(worker, path, *, with_keys=False):
    if path.is_file():
        batch = torch.load(path, map_location="cpu", weights_only=False)
        register_pytree_dataclasses(batch[0])
        return batch
    parts = [next(worker.data_iter) for _ in range(worker.gradient_accumulation)]
    register_pytree_dataclasses(parts[0][0])
    expected_fields = 2 + int(with_keys) + int(bool(worker.cfg.data.get("size_phase_clip")))
    if len(parts[0]) != expected_fields:
        raise ValueError(f"Expected {expected_fields} fields for this loss and frame-cache configuration")
    batch = tree_map(lambda *xs: torch.cat([torch.as_tensor(x) for x in xs]) if xs[0] is not None else None, *parts)
    if len(batch[1]) != 16:
        raise ValueError("Each rank needs exactly 16 windows per update")
    save_atomic(batch, path)
    return batch


def sliced(tree, start, end):
    return tree_map(lambda t: t[start:end] if t is not None else None, tree)


def run_update(worker, raw, step, digests=None):
    """Feed actual observations to the standard worker. Only inspect tensors outside timed updates."""
    actor = worker.model.module
    obs, actions, *extras = raw
    if getattr(actor.config, "sft_image_augmentation", True):
        raise ValueError("This controlled trial requires the native clean-task recipe with augmentation off")
    seed = 46018 + 1000 * worker._rank + step
    torch.manual_seed(seed)
    m = worker.micro_batch_size
    worker.set_global_step(step + 1)
    if not getattr(worker, "_probe_continuous", False):
        worker.data_iter = ((sliced(obs, i, i+m), actions[i:i+m], *(v[i:i+m] for v in extras))
                            for i in range(0,len(actions),m))
    if digests is None:
        return worker.run_training()
    captured = {}
    def recorder(fn, key):
        captured[key] = []
        def record(*args, **kwargs):
            value = fn(*args, **kwargs)
            captured[key].append(tree_map(lambda x: x.detach().cpu() if x is not None else None,value))
            return value
        return record
    with ExitStack() as stack:
        for name, key in (("_preprocess_observation","processed"),("sample_noise","noise"),("sample_time","time")):
            stack.enter_context(patch.object(actor,name,new=recorder(getattr(actor,name),key)))
        metrics = worker.run_training()
    hashes = {}
    for key, parts in captured.items():
        count = worker.gradient_accumulation if key=="processed" else 1
        if len(parts) != count:
            raise ValueError(f"Expected {count} native calls for {key}, observed {len(parts)}")
        full=tree_map(lambda *xs: torch.cat(xs) if xs[0] is not None else None, *parts)
        hashes[key]=signature(full)
    digests.append(dict(step=step,seed=seed,**hashes))
    return metrics


def _measure(worker, p):
    out = Path(p.output)
    common = Path(p.shared)
    rank = worker._rank
    m = worker.micro_batch_size
    if worker._world_size != 2 or worker.global_batch_size != 32 or m * worker.gradient_accumulation != 16:
        raise ValueError("Requires two FSDP ranks, 16 windows per rank, one B32 optimizer step")
    params = [(n, v) for n, v in worker.model.named_parameters() if v.requires_grad]
    if not params or any("size_prompts" not in n for n, _ in params):
        raise ValueError("Expected task-prompt parameter shards")
    if p.get("checkpoint"):
        worker.load_checkpoint(str(Path(p.checkpoint) / "actor"))
    # Also share the randomly initialized action-side prompt for fresh 256-row jobs.
    initial_file = common / f"initial-rank-{rank}.pt"
    if not initial_file.exists():
        save_atomic(cpu_shards(params, False), initial_file)
    initial = torch.load(initial_file, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, value in params:
            if value.numel():
                value.copy_(initial[name].reshape_as(value))
    initial_sig = signature(cpu_shards(params, False))
    with_keys = bool(worker.cfg.actor.get("size_vision_cache_gib") or worker.cfg.actor.get("size_vision_trial_keys"))
    batches = [disk_batch(worker, common / f"batch-{i}-rank-{rank}.pt", with_keys=with_keys) for i in range(2)]
    raw_hashes = [signature(batch) for batch in batches]
    digests = []
    optimizer_step = worker.optimizer_step
    returns = {"gradient":{}, "delta":{}, "initial":initial_sig}
    losses = []
    for step in range(2):
        before = cpu_shards(params,False)
        def save_gradients():
            returns["gradient"].update({f"{step}/{n}":g for n,g in cpu_shards(params,True).items()})
            return optimizer_step()
        with patch.object(worker, "optimizer_step", new=save_gradients):
            metrics = run_update(worker,batches[step],step,digests)
        returns["delta"].update({f"{step}/{n}":v-before[n] for n,v in cpu_shards(params,False).items()})
        losses.append(float(metrics["loss"]))
    save_atomic(returns, out / f"numerics-rank-{rank}.pt")
    if not all(math.isfinite(value) for value in losses):
        raise FloatingPointError("Nonfinite loss during gradient comparison")
    timings = []
    for step in range(2, 2 + p.warmup + p.steps):
        dist.barrier()
        torch.cuda.synchronize()
        if step == 2 + p.warmup:
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        metrics = run_update(worker, batches[step % 2], step)
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
        if not math.isfinite(float(metrics["loss"])):
            raise FloatingPointError(f"Nonfinite loss on update {step}")
        if step >= 2 + p.warmup:
            timings.append(elapsed)
    free,total = torch.cuda.mem_get_info()
    peak_reserved = torch.cuda.max_memory_reserved()
    headroom = free + torch.cuda.memory_reserved() - peak_reserved
    result = dict(rank=rank, micro=m, accumulation=worker.gradient_accumulation, batch=32,
                  loss=losses[0], checked_losses=losses, initial=initial_sig, raw=raw_hashes,
                  controlled_inputs=digests, seconds=timings,
                  allocated_bytes=torch.cuda.max_memory_allocated(),
                  reserved_bytes=peak_reserved, total_bytes=total, headroom_bytes=headroom,
                  torch=torch.__version__, device=torch.cuda.get_device_name())
    if len(digests) != 2:
        raise ValueError("Expected native preprocessing evidence for both reference updates")
    (out / f"rank-{rank}.json").write_text(json.dumps(result, indent=2))
    if p.profile:
        dist.barrier()
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            run_update(worker, batches[0], step + 1)
            torch.cuda.synchronize()
        trace.export_chrome_trace(str(out / f"trace-rank-{rank}.json.gz"))
    return {"rank":rank,"timed_updates":len(timings)}


def measure(worker, p):
    try:
        if (Path(p.shared)/"drawer.json").is_file():
            from cabinet_speed_grid import measure_grid
            return measure_grid(worker,p,_measure)
        if worker.cfg.actor.get("size_slot2_trial"):
            from size_slot2_attention_trial import instrument
            return instrument(worker, p, _measure)
        return _measure(worker, p)
    except torch.cuda.OutOfMemoryError as exc:
        device = torch.cuda.current_device()
        result = dict(rank=worker._rank, error=str(exc), allocated_bytes=torch.cuda.max_memory_allocated(device),
                      reserved_bytes=torch.cuda.max_memory_reserved(device),
                      part="profile" if (Path(p.output)/f"rank-{worker._rank}.json").is_file() else "training")
        (Path(p.output) / f"oom-rank-{worker._rank}.json").write_text(json.dumps(result, indent=2))
        raise
