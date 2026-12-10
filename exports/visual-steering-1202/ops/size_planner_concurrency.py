"""Compare process/thread splits for twelve native planner lanes on fixed actions."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import multiprocessing as mp
import statistics
import time
from types import SimpleNamespace

import numpy as np
from mplib.planner import Planner
from size_solver_cache import enable
from size_solver_replay import OLD
from size_official_cohort import B, save


def solve(items):
    limits=SimpleNamespace(joint_vel_limits=np.ones(6),joint_acc_limits=np.ones(6))
    digest=hashlib.sha256()
    for path in items:
        for array in Planner.TOPP(limits,path,1/250):
            digest.update(np.asarray(array).tobytes())
    return digest.hexdigest()


def group(lanes):
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        return list(pool.map(solve,lanes))


def main():
    paths=[]
    for f in sorted(OLD.glob("seed-*/input-0000.npz"))[:12]:
        with np.load(f) as pack:
            a=pack["actions"].astype(np.float64)
        paths.append([a[i:i+2,s:s+6] for i in range(10) for s in (0,7)])
    results={}
    reference=None
    for n in (1,2,4,4,2,1):
        width=len(paths)//n
        chunks=[paths[i:i+width] for i in range(0,len(paths),width)]
        with ProcessPoolExecutor(n,mp_context=mp.get_context("spawn"),initializer=enable) as pool:
            for repeat in range(3):
                start=time.monotonic()
                hashes=sum(pool.map(group,chunks),[])
                elapsed=time.monotonic()-start
                if reference is None:reference=hashes
                if hashes!=reference:raise ValueError("Native planner changed its output")
                if repeat:results.setdefault(n,[]).append(elapsed)
    save(B/"public/size-planner-concurrency.json",dict(paths=240,lanes=12,seconds=results,
         medians={n:statistics.median(v) for n,v in results.items()},all_outputs_equal=True))


if __name__=="__main__":main()
