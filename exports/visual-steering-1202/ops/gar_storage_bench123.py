"""Benchmark the serialization portion only, on disposable files beside a real GAR save."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch
from gar_audit123 import load


def equal(x, y):
    if type(x) is not type(y):
        return False
    if torch.is_tensor(x):
        return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(equal(a, b) for a, b in zip(x, y))
    if isinstance(x, np.ndarray):
        return x.dtype == y.dtype and np.array_equal(x, y)
    return x == y


def run(checkpoint, workspace):
    assert shutil.disk_usage(workspace).free > 120 * 2**30
    full = load(checkpoint / "actor/model_state_dict/full_weights.pt")
    ranks = [load(checkpoint / f"actor/local_shard_checkpoint/checkpoint_rank_{i}.pt") for i in (0, 1)]
    assert len(full) == 813 and all(not any(not torch.equal(v, full[k]) for k, v in r['model'].items())
                                   and r['model'].keys() == full.keys() for r in ranks)
    small = [{k: v for k, v in r.items() if k != "model"} for r in ranks]
    results = {}
    for mode, states in (("compact", small), ("native", ranks)):
        with tempfile.TemporaryDirectory(prefix="io123-", dir=workspace) as tmp:
            folder = Path(tmp)
            paths = [folder / f"rank{i}.pt" for i in (0, 1)]
            start = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(torch.save, states, paths))
            split = time.monotonic()
            torch.save(full, folder / "full.pt")
            done = time.monotonic()
            report = dict(files_bytes=sum(f.stat().st_size for f in folder.iterdir()),
                          ranks_s=split-start, full_s=done-split, elapsed_s=done-start)
            recovered = load(folder / "full.pt")
            assert equal(recovered, full)
            for saved, path in zip(ranks, paths):
                rebuilt = load(path)
                if mode == "compact":
                    rebuilt["model"] = dict(recovered)
                assert equal(saved, rebuilt)
            del recovered, rebuilt
            report["cpu_restored_equal"] = True
            results[mode] = report
            print(mode, report, flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("workspace", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = run(args.checkpoint, args.workspace)
    (args.workspace / "save-times.json").write_text(json.dumps(result, indent=2))
