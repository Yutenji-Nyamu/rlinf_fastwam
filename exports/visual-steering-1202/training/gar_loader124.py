"""Compare post-transform caching against the exact production loader, one CPU process."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from omegaconf import OmegaConf
import torch
from torch.utils._pytree import tree_flatten
from rlinf.utils.pytree import register_pytree_dataclasses
from size_batch32_probe import signature
from size_pools import build_loader
from openpi.training import data_loader as dl


def measure(cfg):
    original = dl.transform_dataset
    cache = {}
    mode = None
    def wrap(*args, **kw):
        ds = original(*args, **kw)
        class ReadOnly:
            def __getitem__(self, idx):
                k = (id(ds), idx)
                if mode == 'reuse':
                    return cache[k]
                value = ds[idx]
                if mode == 'fill':
                    cache[k] = value
                return value
        return ReadOnly()

    cfg.data.num_workers = 0
    with patch.object(dl, "transform_dataset", wrap):
        loader, _ = build_loader(cfg, 2, 0)
    stats = {}
    refs = []
    sizes = []
    for mode in ('fill','reuse','native','reuse2','native2'):
        key = mode
        mode = mode.rstrip('2')
        it = iter(loader)
        seconds = []
        for i in range(12):
            t = perf_counter()
            batch = next(it)
            seconds.append((perf_counter()-t)*1000)
            if not refs:
                register_pytree_dataclasses(batch[0])
            dig = signature(batch)
            if mode == 'fill':
                refs.append(dig)
                leaves = tree_flatten(batch)[0]
                sizes.append(sum(torch.as_tensor(x).nbytes for x in leaves if x is not None))
            elif dig != refs[i]:
                raise RuntimeError(f"Changed batch {key} {i}")
        stats[key] = round(median(seconds[1:]),3)
    return dict(unique=len(cache), median_ms=stats, identical=48, frames=192,
                output_bytes_per_batch=median(sizes))


if __name__ == '__main__':
    import sys
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    results = {}
    for name in ('raw', 'guided', 'soft'):
        cfg = OmegaConf.load(root/'speed123'/name/'size_ranking.yaml')
        results[name] = measure(cfg)
        print(name,results[name],flush=True)
    with (root/'loader124.json').open('x') as out:
        json.dump(results,out,indent=2)
