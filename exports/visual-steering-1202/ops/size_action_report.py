"""Summarize the live single-task training, checkpoint storage and first recovery batch."""
from collections import Counter
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess

from size_checkpoint_storage import HOT, write
from size_runtime import OUT


def read(path):
    return json.loads(path.read_bytes())


def training(folder):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS
    ids=sorted(folder.glob("launches/*/driver-identity.json"))
    records={}
    for f in ids:
        pid=read(f)["pid"]
        for event in (folder.parent/"tensorboard").glob(f"events.out.tfevents.*.{pid}.*"):
            ev=EventAccumulator(str(event),size_guidance={SCALARS:0}).Reload()
            if "train/loss" in ev.Tags()["scalars"]:
                records.update((e.step+1,(e.wall_time,e.value)) for e in ev.Scalars("train/loss"))
    steps=sorted(records)
    gaps=[records[s][0]-records[s-1][0] for s in steps[-300:] if s>15 and s in records and s-1 in records]
    known=[]
    for f in folder.glob("checkpoints/global_step_*/size_complete.json"):
        byte_count=sum(x.stat().st_size for x in f.parent.rglob("*") if x.is_file())
        known.append(dict(step=read(f)["step"],seconds=read(f).get("save_seconds"),bytes=byte_count))
    report=dict(run=folder.name,step=max(steps,default=0),save_every=100 if folder.name.startswith("prompt-") else 500,
                scope=read(folder/"trainable-scope.json") if (folder/"trainable-scope.json").is_file() else None,
                identity={k:read(ids[-1]).get(k) for k in ("physical_gpus","steps","resume_dir")} if ids else None)
    if steps:
        report["current_loss"]=records[steps[-1]][1]
    if gaps:
        report["median_update_seconds"]=round(median(gaps),4)
        report["timed_updates"]=len(gaps)
    if known:
        report["checkpoints"]=sorted(known,key=lambda r:r["step"])
        t=median([x["seconds"] for x in known if x["seconds"] is not None])
        if gaps:
            report["estimated_5000_minutes"]=round((median(gaps)*5000+t*(5000//report["save_every"]))/60,1)
    hs=HOT/folder.name/"retention.json"
    if hs.is_file():
        report["fast_disk"]={k:read(hs)[k] for k in ("latest","best","mean_loss_500")}
    return report


def recoveries():
    rd=OUT/"feedback/base"
    items=[i for i in read(rd/"inputs.json")["items"] if not i["success"]]
    pause=read(rd/"priority-pause.json")
    interrupted={e["source"] for e in pause["interrupted"]}
    counts=Counter()
    cases=[]
    for i in items:
        case=rd.parent/"cases"/i["scene"]
        outcome=case/"outcome.json"
        row=read(outcome) if outcome.exists() else {}
        status=row.get("status","paused" if i["origins"][0] in interrupted else "waiting")
        counts[status]+=1
        record=dict(branch=Path(i["origins"][0]).parent.name,seed=i["seed"],prefix=i["entry"]["prefix"],status=status)
        reviews=[]
        for review in sorted(case.glob("attempt-*/case-review.json")):
            v=read(review)
            tag=v.get("stage") or {}
            reviews.append(dict(reason=v["reason"][:140],action=tag.get("stage"),arm=tag.get("arm"),
                                block=tag.get("block"),corrective_steps=v.get("actual_steps")))
        if reviews:
            record["teacher_reviews"]=reviews
        if row.get("failed_phase"):
            record["failed_phase"]=row["failed_phase"]
            record["timeout"]="timed out" in row.get("error","").lower()
        cases.append(record)
    return dict(total=len(items),counts=counts,cases=cases)


def main():
    stats=subprocess.check_output(["nvidia-smi","-i","5,6","--query-gpu=index,memory.used,memory.total,utilization.gpu",
                                   "--format=csv,noheader,nounits"],text=True)
    jobs=['action-expert-raw',*(f'prompt-task-{n}' for n in (8,16,32)),
          'action-expert-guide',*(f'prompt-guide-{n}' for n in (8,16,32))]
    report=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                gpus=[[int(x) for x in l.split(",")] for l in stats.splitlines()],
                free_gib={d:round(shutil.disk_usage(d).free/2**30,1) for d in ("/home","/data","/data2")},
                training=[training(OUT/"training"/job) for job in jobs],baseline_recoveries=recoveries())
    write(OUT/"action-expert-status.json",report)
    active=report["training"][0]
    print(json.dumps(dict(time=report["time"],gpus=report["gpus"],free_gib=report["free_gib"],active=active,
                          recovery=report["baseline_recoveries"]["counts"])))


if __name__=="__main__":
    main()
