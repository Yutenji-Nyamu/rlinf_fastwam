"""Isolated B32 tests on complete, frozen camera features and small MLP outputs."""
from collections import Counter
from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.utils.checkpoint as cp

SMALL = (0, 3, 6)
WIDE = (0, 3, 6, 9, 12, 15)


def fill_bank(worker, root):
    """Use the production loader, transforms and encoder. Only visit unfilled rows."""
    from size_pools import SequentialFrames, build_loader
    cache = worker.frame_features
    bank = cache.shared
    assert bank.total == 23170 and not cache.disabled
    dist.barrier()
    missing = [np.flatnonzero(~np.all(bank.ready, axis=1)).tolist() if worker._rank == 0 else None]
    dist.broadcast_object_list(missing, src=0)
    indices = missing[0]
    count = len(indices)
    start = time.monotonic()
    if count:
        def subset(dataset, total, batch):
            assert total == bank.total and batch == 32
            order = indices + [indices[-1]] * (-count % batch)
            return torch.utils.data.Subset(SequentialFrames(dataset, total, batch), order)
        with patch("size_pools.SequentialFrames", subset):
            loader, _ = build_loader(worker.cfg, worker._world_size, worker._rank, sequential_frames=bank.total)
        worker.model.train()
        with torch.no_grad():
            for i, batch in zip(range(math.ceil(count / 32)), loader):
                worker.get_train_model_output(batch)
                if worker._rank == 0 and i % 50 == 0:
                    (root / "warm.txt").write_text(str(bank.complete_frames()))
    dist.barrier()
    assert bank.complete_frames() == bank.total and not cache.disabled
    summary = dict(**cache.stats(), elapsed_s=time.monotonic()-start, missing=count)
    (root / f"bank-{worker._rank}.json").write_text(json.dumps(summary))


def down(op, args):
    return op == torch.ops.aten.mm.default and tuple(args[1].shape) == (16384, 2048)


@contextmanager
def retain(layers, save_mlp_layers=(), *, host, chosen, hits, retained_scope=nullcontext):
    """Leave six whole layers untouched. Cache only 16384 -> 2048 outputs elsewhere."""
    import size_host_activation as cpu
    assert not save_mlp_layers and not set(chosen).intersection(layers)
    original = cp.checkpoint
    calls = Counter()
    def policy(ctx, op, *args, **kw):
        if down(op, args):
            hits["replayed" if ctx.is_recompute else "saved"] += 1
            return cp.CheckpointPolicy.MUST_SAVE
        return cp.CheckpointPolicy.PREFER_RECOMPUTE
    def apply(fn, *args, **kw):
        if fn.__name__ == "compute_layer_complete" and fn.__module__.endswith("gemma_pytorch"):
            i = args[0]
            calls[i] += 1
            if i in layers:
                with retained_scope():
                    return fn(*args)
            if i in chosen:
                kw["context_fn"] = cpu.contexts if host else lambda: cp.create_selective_checkpoint_contexts(policy)
        return original(fn, *args, **kw)
    with patch.object(cp, "checkpoint", apply):
        yield calls


@contextmanager
def experiment(worker, option, hits):
    import size_host_activation as cpu
    if option == "ordered":
        from size_slot2_hotspots import Probability
        from size_slot2_ordered_softmax import backward_for
        with patch.object(Probability, "backward", staticmethod(backward_for(_fma, hits))):
            yield
    elif option == "ready":
        cache = worker.frame_features
        assert cache.shared.complete_frames() == cache.shared.total and not cache.disabled
        dist.barrier()
        @contextmanager
        def hot(keys):
            frames = tuple(int(k) for k in torch.as_tensor(keys).tolist())
            assert cache.shared.all_present(frames)
            cache.keys, cache.view, cache.warm, cache.staged = frames, 0, True, None
            cache.batch_count += 1
            cache.warm_batches += 1
            hits["warm_fast"] += 1
            try:
                yield
                assert cache.view == 3
            finally:
                cache.keys = None
        with patch.object(cache, "batch", hot):
            yield
    elif option in ("host3", "host6", "device3"):
        from functools import partial
        before = cpu.STATS.copy()
        handler = partial(retain, host=option.startswith("host"), chosen=WIDE if option=="host6" else SMALL, hits=hits)
        with patch.object(cpu, "projection", down), patch("size_worker.retain_joint_layers", handler):
            yield
        for k in before:
            hits[k] = cpu.STATS[k] - before[k]
    else:
        raise ValueError(option)


def compare(worker, root, run, report, wins):
    global _fma
    fill_bank(worker, root)
    run("control")
    options = ["host3", "device3", "host6", "ready"]
    try:
        from size_slot2_ordered_softmax import qualify
        _fma = qualify()
        verdict = dict(ok=True, fma=_fma)
    except Exception as e:
        verdict = dict(ok=False, error=str(e)[:350])
    results = [None] * 2
    dist.all_gather_object(results, verdict)
    if worker._rank == 0:
        (root/"ordered-check.json").write_text(json.dumps(results))
    if all(r["ok"] for r in results) and results[0] == results[1]:
        options.append("ordered")
    for option in options:
        run(option, memory=option)
    run("control-repeat")
    # Repeat only plausible wins. Never rewrite a live training policy from a probe.
    for option in options:
        again = [wins(option) if worker._rank == 0 else None]
        dist.broadcast_object_list(again, src=0)
        if again[0]:
            run("repeat-"+option, memory=option)
    if worker._rank == 0:
        (root/"selected.json").write_text("[]")
        (root/"current.txt").write_text("profile")
    dist.barrier()
