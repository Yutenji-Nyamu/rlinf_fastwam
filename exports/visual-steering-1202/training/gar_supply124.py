"""Measure loader readiness at the measured GAR cadence. No GPU or optimizer."""
import json
from pathlib import Path
import statistics
import sys
import time


def measure(root, cfg):
    import torch
    from size_pools import build_loader
    torch.set_num_threads(1)
    assert cfg.data.num_workers == 4 and cfg.actor.micro_batch_size == 16
    source, _ = build_loader(cfg, 2, 0)
    it = iter(source)
    widths = [0.703] * 20 + [0.35] * 20 + [0.] * 36
    rows = []
    for delay in widths:
        t = time.perf_counter()
        batch = next(it)
        ms = (time.perf_counter()-t)*1000
        assert batch[-1].shape[0] == 16
        rows.append((delay, ms))
        del batch
        if delay:
            time.sleep(delay)
    result = dict(workers=4, rank=0, first_ms=rows[0][1], samples=rows)
    for i, pair in enumerate(((4,20),(24,40),(52,76))):
        vals = sorted(m for _, m in rows[slice(*pair)])
        result[str(rows[pair[0]][0])] = dict(count=len(vals),median=statistics.median(vals),
                                             avg=statistics.mean(vals), maximum=max(vals))
    print({k:v for k,v in result.items() if k!='samples'})
    with (root/'supply124.json').open('x') as f:
        json.dump(result, f)


if __name__ == '__main__':
    from omegaconf import OmegaConf
    measure(Path(sys.argv[1]), OmegaConf.load(sys.argv[2]))
