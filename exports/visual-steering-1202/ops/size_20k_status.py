"""Snapshot the two-GPU schedule, input lineage, admitted views and measured timing."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess

from size_runtime import B,OUT,EVALUATION
from size_sft_timing import events,sample_file


def read(path):
    return json.loads(path.read_bytes())


def dataset_state():
    family = {}
    for folder in sorted(EVALUATION.glob("*/formal")):
        counts = {}
        for b in ("A","B"):
            logs = [read(p) for p in (folder/b).glob("seed-*/result.json")]
            if logs:
                counts[b] = dict(runs=len(logs),success=sum(x["native_success"] for x in logs),
                                 complete=(folder/b/"summary.json").is_file())
        if counts:
            family[folder.parent.name] = counts
    roots = OUT/"feedback"
    # Cases may be shared across conditions, labels and model revisions.
    states = Counter()
    packed = Counter()
    for file in (roots/"cases").glob("*/*feedback.json"):
        v = read(file)
        states.update([v["status"]])
        packed.update(v.get("pools",{}).keys())
    base = read(roots/"base"/"inputs.json")
    seen={item["scene"] for item in base["items"] if item["success"]}
    from size_pools import build_manifest
    core=build_manifest(OUT/"marked")
    views={}
    for key in ("raw","marked","recovery"):
        rows=core[key]
        views[key]=dict(official=sum(x["scene"].startswith("official-") for x in rows),
                       earlier_online=sum(not x["scene"].startswith("official-") for x in rows),
                       evaluation_materialized=packed[key])
    return dict(formal=family,base_unique_success=len(seen),
                base_unique_failures=sum(not x["success"] for x in base["items"]),
                shared_feedback_status=dict(states),views=views)


def timing(folder):
    values,_=events(folder)
    end=max(values)
    half=min(500,end-10000-25)
    result={}
    if half>0:
        for label,start,stop in (("prior",10000-half,10000),("six_layers",end-half+1,end+1)):
            samples=[v for i,v in values.items() if start<=i<stop and i%100 and v[2] is not None]
            result[label]=dict(first=start,last=stop-1,n=len(samples),wall_median=median(v[2] for v in samples),
                               training_median=median(v[0] for v in samples),
                               windows_per_second=32/median(v[2] for v in samples))
    return result


def main():
    from sys import path
    path.insert(0,str(B/"training"))
    root=OUT/"training"
    models={}
    for job in ("action-expert-raw","prompt-task-8","prompt-task-16","prompt-task-32"):
        folder=root/job
        recipe=read(folder/"recipe.json")
        checkpoints=list(folder.glob("checkpoints/global_step_*/size_complete.json"))
        last=max(int(f.parent.name.split("_")[-1]) for f in checkpoints)
        manifest=folder/recipe["manifest"]
        models[job]=dict(last_durable=last,target=20000,active_recipe_budget=recipe["steps"],
                         manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                         parameters=recipe["update_scope"])
    state=B/"size-ranking-1207"
    prof=OUT/"prompt32-retain6-own.txt"
    sample=sample_file(prof) if prof.is_file() else {}
    gpu=subprocess.check_output(["nvidia-smi","-i","5,6","--query-gpu=index,memory.used,memory.total,utilization.gpu",
                                 "--format=csv,noheader,nounits"],text=True)
    mem=next(int(x.split()[1])/1024**2 for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    disks={str(p):round(__import__("shutil").disk_usage(p).free/1024**3,1) for p in ("/home","/data","/data2")}
    data=dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),active=read(state/"queue.json"),
              plan=read(state/"sorting-plan.json"),experts=models,data=dataset_state(),timing=timing(root/"prompt-task-32"),
              sample=sample,gpu_mib=gpu.splitlines(),host_available_gib=round(mem,1),disk_free_gib=disks,
              retention=[read(f) for f in sorted((root/"prompt-task-32").glob("activation-policy-rank-*.json"))])
    target=OUT/"size-20k-status.json"
    temp=target.with_suffix(".partial")
    temp.write_text(json.dumps(data,indent=2))
    temp.replace(target)
    print(data["time"], {k:v["last_durable"] for k,v in models.items()},data["timing"],data["sample"],data["data"]["views"])


if __name__=="__main__":
    main()
