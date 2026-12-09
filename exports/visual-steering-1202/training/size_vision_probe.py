"""Paired native B32 updates with identical pixels, noise, time and model state."""
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_map

from size_batch32_probe import disk_batch, run_update, signature, sliced
from size_worker import save_atomic


def shard_signature(named, gradients=False):
    digest = hashlib.sha256()
    elements = 0
    for name, param in named:
        x = param.grad if gradients else param
        digest.update(name.encode())
        if x is None:
            digest.update(b'None')
            continue
        x = x.detach().reshape(-1).contiguous().cpu()
        digest.update(str((x.dtype, x.numel())).encode())
        digest.update(memoryview(x.view(torch.uint8).numpy()))
        elements += x.numel()
    return dict(sha256=digest.hexdigest(), elements=elements)


def measure(worker, args):
    root, shared = Path(args.output), Path(args.shared)
    rank = worker._rank
    if worker._world_size != 2 or worker.micro_batch_size != 16 or worker.gradient_accumulation != 1:
        raise ValueError('Vision cache trial requires native B32 with two microbatches of 16, one per GPU')
    if args.checkpoint:
        worker.load_checkpoint(str(Path(args.checkpoint) / 'actor'))
    params = [(n,p) for n,p in worker.model.named_parameters() if p.requires_grad]
    if not params:
        raise ValueError('Expected trainable parameters')
    if worker.cfg.actor.get('prompt_length') and not args.checkpoint:
        initial_path = shared / f'prompt-start-rank-{rank}.pt'
        if not initial_path.exists():
            save_atomic({n:p.detach().cpu() for n,p in params}, initial_path)
        else:
            initial = torch.load(initial_path, weights_only=True, map_location='cpu')
            with torch.no_grad():
                for n,p in params:
                    p.copy_(initial[n])
    data = [disk_batch(worker, shared/f'batch-{i}-rank-{rank}.pt', with_keys=True) for i in range(2)]
    report = dict(initial=shard_signature(params), raw=[signature(batch) for batch in data], checked=[], seconds=[])
    cache = getattr(worker, 'frame_features', None)
    worker.model.train()
    # The same two cold forwards in both cases distinguish warm-up from incremental host-cache cost.
    # Interleaving windows and reversing their order checks identity independently of the original batch slot.
    mixed = tree_map(lambda a,b: torch.cat((a,b), dim=0) if a is not None else None, *data)
    order = torch.arange(32).reshape(2,16).T.flip(0).reshape(-1)
    mixed = tree_map(lambda x: x[order] if x is not None else None, mixed)
    torch.cuda.synchronize()
    started = perf_counter()
    with torch.no_grad():
        for start in (0,16):
            from size_attention_audit import inspect_attention
            enabled = start == 0 and root.name in {"baseline","cached"} and root.parent.name.startswith("shared-vision-")
            with inspect_attention(worker, root/"attention-audit.json", enabled):
                worker.get_train_model_output(sliced(mixed,start,start+16))
    torch.cuda.synchronize()
    report['prime_seconds'] = perf_counter()-started
    if cache:
        report['primed'] = cache.stats()
    tower = worker.model.module.paligemma_with_expert
    native_embed, native_step = tower.embed_image, worker.optimizer_step
    for i in range(2):
        outputs, controls, check = [], [], {}
        def record_features(image):
            output = native_embed(image)
            outputs.append(signature(output))
            return output
        def record_gradients():
            check['gradient'] = shard_signature(params, gradients=True)
            return native_step()
        with patch.object(tower, 'embed_image', new=record_features), patch.object(worker, 'optimizer_step', new=record_gradients):
            loss = float(run_update(worker,data[i],i,controls)['loss'])
        if not math.isfinite(loss) or len(outputs)!=3:
            raise ValueError('Invalid loss or camera outputs during comparison')
        check.update(controls=controls, features=outputs, loss=loss, updated=shard_signature(params),
                     cuda_rng=signature(torch.cuda.get_rng_state()), cpu_rng=signature(torch.get_rng_state()))
        report['checked'].append(check)
    for step in range(2, 2+args.warmup+args.steps):
        dist.barrier()
        torch.cuda.synchronize()
        if step==2+args.warmup:
            torch.cuda.reset_peak_memory_stats()
        started=perf_counter()
        loss=float(run_update(worker, data[step%2],step)['loss'])
        torch.cuda.synchronize()
        elapsed=perf_counter()-started
        if not math.isfinite(loss):
            raise FloatingPointError('Nonfinite timed update')
        if step>=2+args.warmup:
            report['seconds'].append(elapsed)
    report.update(cache=cache.stats() if cache else None, allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    if root.name in {"native", "shared-angles"}:
        # CUDA events are on the training stream. Profile after the independent wall-clock sample.
        from contextlib import ExitStack
        def timed(fn, events):
            def measured(*a, **kw):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                try:
                    return fn(*a,**kw)
                finally:
                    end.record()
                    events.append((begin,end))
            return measured
        report["phase_ms"] = []
        for offset in range(4):
            step = 2 + args.warmup + args.steps + offset
            phases = {k:[] for k in ("forward","backward","optimizer")}
            with ExitStack() as hooks:
                for obj, name, key in ((worker,"get_train_model_output","forward"),
                                       (torch.autograd,"backward","backward"),(worker,"optimizer_step","optimizer")):
                    hooks.enter_context(patch.object(obj,name,new=timed(getattr(obj,name),phases[key])))
                run_update(worker,data[step%2],step)
            torch.cuda.synchronize()
            report["phase_ms"].append({k:sum(a.elapsed_time(b) for a,b in v) for k,v in phases.items()})
    if root.name == "native" and not worker.cfg.actor.get("prompt_length"):
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA], record_shapes=True) as profiler:
            run_update(worker,data[0],args.warmup+args.steps+10)
        rows = []
        for event in profiler.key_averages(group_by_input_shape=True):
            if not event.key.startswith("aten::"):
                continue
            device_us = getattr(event,"self_device_time_total",0)
            if device_us:
                rows.append(dict(op=event.key, shapes=event.input_shapes, ms=device_us/1000, calls=event.count))
        report["device_ops"] = sorted(rows,key=lambda r:r["ms"],reverse=True)[:24]
    (root/f'rank-{rank}.json').write_text(json.dumps(report,indent=2))
    return {'rank':rank,'timed_updates':len(report['seconds'])}
