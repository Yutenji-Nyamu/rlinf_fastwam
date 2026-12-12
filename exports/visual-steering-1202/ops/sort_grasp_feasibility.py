"""Read-only feasibility counts for 50 x 3 expert grasps. No train manifests or samples."""
import json
from statistics import median
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from size_runtime import OUT,B


def read(p):
    return json.loads(p.read_bytes())


def describe(records):
    return dict(count=len(records),min=int(min(records)),median=median(records),max=int(max(records)))


def main():
    expert = read(OUT/"size-official-subtasks.json")["episodes"]
    src = read(OUT/"size-subtask-pools.json")["objects"]
    targets = defaultdict(list)
    for demo in expert:
        i=demo["episode"]
        suffix=f"episode_{i:06d}"
        raw=Path(src["small"]["raw"][i]["root"])
        with np.load(OUT/"marked"/"geometry"/(suffix+".npz")) as g:
            mapping=g["canonical_native_indices"]
            path=raw/"data/chunk-000"/(suffix+".parquet")
            joints=np.array(pq.read_table(path,columns=["observation.state"]).column(0).to_pylist())
            for e,span in zip(demo["physical_events"],demo["visual_spans"],strict=True):
                arm,name=e["arm"],e["object"]
                first,last=span["start"],span["stop"]
                assert span["object"]==name and span["arm"]==arm
                q=joints[:,6 if arm=="left" else 13]
                crossings=np.where((q[:-1]>.5)&(q[1:]<=.5))[0]+1
                crossings=crossings[(crossings>=first)&(crossings<last)]
                tag=int(np.argmin(np.abs(mapping-e["grasp_native"])))
                assert len(crossings) and first<=tag<last
                close=int(min(crossings,key=lambda x:abs(x-tag)))
                height=g[arm+"_tcp"][mapping,2]
                rise=next((j-close for j in range(close,last) if height[j]-height[close]>.025),None)
                targets[name].append(dict(before=close-first,after=last-close,delta=close-tag,hand_rise25=rise))
    results={}
    for name,records in targets.items():
        desc={k:describe([r[k]for r in records if r[k] is not None]) for k in records[0]}
        desc["full_windows"]={f"{pre}+{50-pre}":sum(r["before"]>=pre and r["after"]>=50-pre for r in records) for pre in [20,25,30,35,40]}
        desc["possible_starts_20_to_35"]=sum(max(0,min(r["before"],35)-max(20,50-r["after"])+1) for r in records)
        results[name]=desc
    print(results)
    return results


if __name__=="__main__":
    print(json.dumps(main()))
