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
    input_trial = bool(worker.cfg.actor.get("size_profile_input", False))
    if input_trial:
        from itertools import cycle
        from size_input_staging import text_width
        worker._probe_continuous = True
        continuous = data + [disk_batch(worker, shared/f"batch-{i}-rank-{rank}.pt", with_keys=True)
                             for i in range(2, 2+args.warmup+args.steps)]
        worker.data_iter = cycle(continuous)
        report["text_widths"] = [text_width(row[0].tokenized_prompt_mask) for row in continuous]
    numeric = []
    if input_trial:
        report["observed_text_widths"] = []
        report["residual_reuse"] = bool(getattr(tower,"size_reuse_residual",False))
    for i in range(2):
        outputs, controls, check = [], [], {}
        def record_features(image):
            output = native_embed(image)
            outputs.append(signature(output))
            return output
        def record_gradients():
            if input_trial:
                numeric.append({n:p.grad.detach().cpu().clone() for n,p in params if p.grad is not None})
            check['gradient'] = shard_signature(params, gradients=True)
            return native_step()
        from contextlib import ExitStack
        with ExitStack() as hooks:
            hooks.enter_context(patch.object(tower,'embed_image',new=record_features))
            hooks.enter_context(patch.object(worker,'optimizer_step',new=record_gradients))
            if input_trial:
                embed_text=tower.embed_language_tokens
                widths=[]
                report["observed_text_widths"].append(widths)
                def observed(tokens):
                    widths.append(int(tokens.shape[1]))
                    return embed_text(tokens)
                hooks.enter_context(patch.object(tower,"embed_language_tokens",new=observed))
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
    if input_trial:
        save_atomic(numeric, root/f"gradients-rank-{rank}.pt")
        stager = getattr(cache,"stager",None)
        report["prefetched_batches"] = stager.match_count if stager else 0
    if root.name in {"native", "shared-angles"} or input_trial:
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
    if (root.name == "native" and not worker.cfg.actor.get("prompt_length")) or (input_trial and root.name == "reference"):
        from torch.profiler import profile, ProfilerActivity
        if input_trial:
            from size_input_operator_trace import linear_times
            report["linear_modules"] = linear_times(worker, lambda:run_update(worker,data[0],args.warmup+args.steps+9))
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA], record_shapes=not input_trial) as profiler:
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
