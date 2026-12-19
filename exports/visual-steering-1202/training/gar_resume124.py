"""Disposable A/B of two full updates after native and compact 9500 restores."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import time

import torch
import torch.distributed as dist


def restore_ab(worker, job, batches, params, snapshot):
    from size_batch32_probe import run_update
    root = job.parents[1]
    work = root / "ae124"
    original = Path(json.loads((root / "returned.json").read_bytes())["resume"])
    assert original.name == "global_step_9500" and job.name == "raw" and job.parent.name == "layers123"
    meta = json.loads((original / "size_policy.json").read_bytes())
    assert not meta["gar_guided"] and meta["step"] == 9500
    ops = str(Path(__file__).resolve().parents[1] / "ops")
    sys.path.insert(0, ops)
    try:
        from gar_compact124 import rebuild, load_rank
    finally:
        sys.path.remove(ops)
    rank = worker._rank
    actor = original / "actor"
    expected = actor / f"local_shard_checkpoint/checkpoint_rank_{rank}.pt"
    data = {"rank": rank, "step": 9500}
    refs = {}
    for compact in (False, True):
        key = "compact" if compact else "original"
        worker.optimizer.zero_grad(set_to_none=True)
        dist.barrier()
        torch.cuda.synchronize()
        begin = time.perf_counter()
        if compact:
            state = load_rank(work, rank, rebuild(work, Path(meta['base_model'])))
            native = torch.load
            reads = []
            def source(path, *args, **kwargs):
                if isinstance(path, (str, Path)) and Path(path) == expected:
                    reads.append(rank)
                    return state
                return native(path, *args, **kwargs)
            with patch.object(torch, "load", source):
                worker.load_checkpoint(str(actor))
            assert reads == [rank]
            del state
        else:
            worker.load_checkpoint(str(actor))
        torch.cuda.synchronize()
        row = data[key] = dict(load_seconds=time.perf_counter()-begin, losses=[], inputs=[], checks={})
        worker.step117 = 9500
        worker.optimizer_steps = 9500
        worker.loss118.clear()
        def check(name, grad):
            current = snapshot(params, grad)
            if not compact:
                refs[name] = current
            ref = refs[name]
            row["checks"][name] = current.keys() == ref.keys() and all(
                torch.equal(x, ref[k]) for k, x in current.items())
        check("initial", False)
        native_step = worker.optimizer_step
        for i in range(2):
            def update():
                check("grad"+str(i), True)
                return native_step()
            with patch.object(worker, "optimizer_step", update):
                metrics = run_update(worker, batches[i], 9500+i, row["inputs"])
            row["losses"].append(float(metrics["loss"]))
            check("update"+str(i), False)
    data["equal"] = all(data["compact"]["checks"].values()) and all(
        data["compact"][k] == data["original"][k] for k in ("losses", "inputs"))
    (job / f"restore-rank-{rank}.json").write_text(json.dumps(data, indent=2))
