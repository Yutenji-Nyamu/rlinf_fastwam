"""Replay exactly the previous profiled cabinet tapes, with one factor changed."""
import sys
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sim_trial_queue as suite
from sim_profile_suite import run_route


def one(key, base, folder, source):
    path = folder/key
    path.mkdir()
    (path/"ref").mkdir()
    shutil.copyfile(source/key/base/"lane-0.json",path/"ref/lane-0.json")
    if key=="TG":
        shutil.copyfile(source/key/"group.npz",path/"group.npz")
    variant = base+"_engine"
    run_route(key,folder,[variant])
    result = suite.read(path/variant/"summary.json")
    if any(result["differences"].values()):
        raise ValueError(f"{key} replay changed")
    return result


if __name__=="__main__":
    folder=Path(sys.argv[1])
    source=Path(sys.argv[2])
    with ThreadPoolExecutor(2) as pool:
        tasks=[pool.submit(one,key,mode,folder,source) for key,mode in (("TE","pool"),("TG","setup"))]
        for t in tasks:
            t.result()
