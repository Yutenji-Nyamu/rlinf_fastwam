"""CPU replay all save boundaries. No inference or GPU contexts."""
from pathlib import Path
import json
import sys
import time
import hashlib
import numpy as np
import torch
from omegaconf import OmegaConf
from endpoint141_recipe import make_config
from endpoint141_direct import FullWindows
from endpoint141_plan import rows, grouped, noise, summary
from endpoint141_bank import spec


def test(template, teacher, folder):
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    cfg = make_config(template,teacher,folder,folder/"teacher141.pt")
    ids, meta = spec(cfg,cfg.runner.max_steps)
    pools = json.loads(Path(cfg.data.size_manifest).read_bytes())
    n = int(cfg.runner.max_steps)
    seed = int(cfg.actor.seed)
    output = dict(plan=summary(ids),batch=32,optimizer=OmegaConf.to_container(cfg.actor.optim,resolve=True))
    t = time.monotonic()
    seen = np.zeros(len(ids),dtype=np.int64)
    # Densely check every slot produced by both teacher workers, including padded groups.
    for frames, grid in grouped(ids):
        for slice_ in grid:
            keep = slice_ >= 0
            assert np.array_equal(ids[slice_[keep]],np.asarray(frames)[keep])
            seen[slice_[keep]] += 1
    assert (seen==1).all()
    output["teacher_delta_rows"] = int((seen!=1).sum())
    count = 0
    resumed_hash, uninterrupted = hashlib.sha256(), hashlib.sha256()
    for start in range(0,n,500):
        local = FullWindows(pools, {}, seed, start, n, 32)
        for step in range(start,start+500):
            for r in (0,1):
                ix = rows(step,r).tolist()
                q = noise(ix,seed)
                for i in ix:
                    _, row, frame, valid = local.locate(i - 32*start)
                    assert valid == 50 and ids[i] == row["offset"]+frame
                resumed_hash.update(q.numpy().tobytes())
                count += len(ix)
            z = noise(range(step*32,step*32+32),seed)
            for r in (0,1):
                uninterrupted.update(z[r::2].numpy().tobytes())
    assert resumed_hash.digest() == uninterrupted.digest()
    output.update(noise_sha=resumed_hash.hexdigest(),verified_draws=count,actual_restarts=n//500-1,
                  elapsed_cpu_seconds=round(time.monotonic()-t,2))
    print("RESUME141",json.dumps(output),flush=True)


if __name__=="__main__":
    test(*(Path(arg) for arg in sys.argv[1:]))
