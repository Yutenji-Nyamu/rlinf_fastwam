"""Score how the first commanded joint target changes at a sorting replan. No alternative outcomes."""
import json
from collections import defaultdict
from statistics import median
from pathlib import Path
import numpy as np
from size_runtime import EVALUATION,B

def read(p):
    return json.loads(p.read_bytes())

def step(a,b):
    delta=np.abs(a-b)
    return round(float(max(np.max(delta[:6]),np.max(delta[7:13]))),6)


def study(folder,misses=None):
    missing={r["seed"]:r for r in (misses if misses is not None else read(B/"public/sort-contact-replay-1212.json")["rows"])}
    ds=defaultdict(list)
    examples={}
    for seed in read(B/"public/size-train-origin192-v1.json")["seeds"]:
        src=folder/f"seed-{seed}"
        won=read(src/"result.json")["native_success"]
        chunks=[json.loads(line)for line in (src/"chunks.jsonl").read_bytes().splitlines()]
        prev=None
        used=0
        for c in chunks:
            with np.load(src/f"input-{c['start']:04}.npz")as batch:
                current=batch["actions"]
            if prev is not None:
                executed=step(prev[used-1],current[0])
                if used==50:
                    ds['ordinary'].append((executed,None))
                else:
                    kept=step(prev[used-1],prev[used])
                    ds['cut'].append((executed,kept))
                    if c["route"][0]=="subtask_large":
                        ds["into_large"].append((executed,kept))
                        if won:ds["into_large_success"].append((executed,kept))
                        m=missing.get(seed)
                        if m and m["block"]=="L" and m["route_start"]==c["start"]:
                            ds["into_large_miss"].append((executed,kept))
                            examples[seed]=dict(switch_step=c["start"],suffix=50-used,actual=executed,
                                 discarded=kept,tip_step=m["tilted"],contact_step=m["any_finger"])
            used=c["end"]-c["start"]
            prev=current
    def stats(items):
        actual=np.asarray([a for a,b in items])
        r=dict(n=len(items),median=float(np.median(actual)),p90=float(np.quantile(actual,.9)))
        if items[0][1] is not None:
            kept=np.asarray([b for a,b in items])
            r.update(kept_median=float(np.median(kept)),kept_p90=float(np.quantile(kept,.9)),larger=int(np.sum(actual>kept)))
        return r
    return dict(summary={k:stats(v) for k,v in ds.items()},examples=examples)

if __name__=="__main__":
    res=study(EVALUATION/"slot2-privileged-final-train-origin192-v1/formal/A")
    print(res['summary'],flush=True)
    (B/"public/sort-cut-command-1212.json").write_text(json.dumps(res,indent=2)+"\n")
