"""Exercise the same native path parametrizer from 12 concurrent simulation lanes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import time
import json
from types import SimpleNamespace

def main():
    import numpy as np
    from mplib.planner import Planner
    import toppra.solverwrapper as solvers
    from size_solver_cache import enable
    from size_solver_replay import OLD, ROOT
    rows=[]
    for path in sorted(OLD.glob("seed-*/input-0000.npz"))[:12]:
        with np.load(path,allow_pickle=False) as pack:
            commands=np.asarray(pack["actions"],dtype=np.float64)
            rows.append([(commands[i:i+2,side:side+6]) for i in range(10) for side in (0,7)])
    # A path-level test: fixed joint limits in both arms, identical waypoints in every pass.
    limits=SimpleNamespace(joint_vel_limits=np.ones(6),joint_acc_limits=np.ones(6))
    def solve(paths):
        h=hashlib.sha256()
        for path in paths:
            for part in Planner.TOPP(limits,path,1/250):h.update(np.asarray(part).tobytes())
        return h.hexdigest()
    probe=solvers.available_solvers
    out=[]
    for mode in ("original","cached","cached","original"):
        solvers.available_solvers=probe
        if mode=="cached":enable()
        tick=time.monotonic()
        with ThreadPoolExecutor(len(rows)) as group:hashes=list(group.map(solve,rows))
        out.append(dict(mode=mode,seconds=time.monotonic()-tick,hashes=hashes))
    report=dict(paths=sum(map(len,rows)),threads=len(rows),identical=all(x["hashes"]==out[0]["hashes"] for x in out),passes=out)
    (ROOT/"thread-benchmark.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":main()
