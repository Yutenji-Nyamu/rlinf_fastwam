"""Replay per-rank sampler choices, compare finite noise reuse to the historical fresh-noise target."""
import json
import math
from pathlib import Path
from statistics import median
import sys
import numpy as np

def replay(teacher, seed=1000, updates=6000):
    # FullWindows.locate first draws a uniformly distributed index among valid starts.
    windows, all_rows = 11010, 13460
    idx = np.fromiter((np.random.default_rng([seed,i]).integers(windows)
                      for i in range(updates*32)), dtype=np.int64).reshape(updates,16,2)
    assert np.unique(idx).size == windows
    timing = teacher["times"]
    prefix = median(timing["prefix"])
    endpoint = median(timing["teacher10"])
    data = {"updates":updates,"seed":seed,"draws":idx.size,"windows":windows,
            "median_ms":{"prefix":prefix,"teacher10":endpoint},"banks":{}}
    for k in (1,2,4,8,16):
        replica = np.zeros_like(idx)
        for rank in (0,1):
            for step in range(updates):
                replica[step,:,rank] = np.random.default_rng([141,seed,rank,step]).integers(k,size=16)
        codes = idx*k+replica
        count = np.bincount(codes.ravel(),minlength=windows*k).reshape(windows,k)
        seen = (count>0).sum(axis=1)
        data["banks"][k] = dict(unique_pairs=int(seen.sum()), all_replicas_seen=int(sum(seen==k)),
              repeat_draws=int(idx.size-seen.sum()), median_replicas=float(np.median(seen)),
              teacher_bank_MiB=round(k*all_rows*50*46*4/2**20,2),
              one_card_build_seconds_compute_only=round(math.ceil(all_rows/16)*(prefix+k*endpoint)/1000,2))
    data["new_noise_each_update"] = dict(unique_pairs=idx.size,
            student_micro_batches_per_rank=updates,
            two_rank_compute_seconds_if_shared_prefix=round(updates*endpoint/1000,2),
            saved_tensors_MiB=round(idx.size*50*46*4/2**20,2))
    return data

if __name__ == "__main__":
    raw = json.loads(Path(sys.argv[1]).read_bytes())["teacher_gpu"]
    print(json.dumps(replay(raw),indent=2))
