"""Pin the final, minimum 500-update mean loss and nearest 90%-step candidates on /data."""
import hashlib
import fcntl
import os
from pathlib import Path
import shutil
from size_runtime import OUT
from size_official_cohort import read,save

HOT=Path("/data/chenyiteng/models/size-ranking-1207/eval192")
WEIGHT="actor/model_state_dict/full_weights.pt"

def checksum(path):
    with path.open("rb") as stream:
        h=hashlib.sha256()
        for b in iter(lambda:stream.read(8*1024**2),b""):h.update(b)
        return h.hexdigest()

def payload(folder):
    meta=read(folder/"size_policy.json")
    return WEIGHT if meta["kind"]=="full" else "size_prompt.pt"

def pin(job,step,source):
    dest=HOT/job/f"step-{step}"
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/".pin.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _pin(job,step,source)

def _pin(job,step,source):
    rel=payload(source)
    dest=HOT/job/f"step-{step}"
    f=source/rel
    if not f.is_file():raise FileNotFoundError(f)
    receipt=dest/"eval-weight.json"
    if receipt.is_file():
        r=read(receipt)
        if r["source"]!=str(source) or r["bytes"]!=(dest/rel).stat().st_size or (dest/rel).stat().st_dev!=HOT.stat().st_dev:
            raise ValueError(f"Fast candidate changed: {dest}")
        return dest
    dest.mkdir(parents=True,exist_ok=True)
    for part in ("size_policy.json",rel):
        src=source/part; target=dest/part;target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix(".incoming")
        if src.stat().st_dev==dest.stat().st_dev:
            if tmp.exists():tmp.unlink()
            os.link(src,tmp)
        else:
            if shutil.disk_usage(dest).free-src.stat().st_size < 100*2**30:
                raise RuntimeError("Insufficient fast space for evaluation weights")
            shutil.copyfile(src,tmp)
            if checksum(src)!=checksum(tmp):raise IOError(f"Incomplete copy of {src}")
        tmp.replace(target)
    save(receipt,dict(source=str(source),step=step,bytes=f.stat().st_size,fast=True))
    return dest

def candidates(name,target):
    from size_experiment_queue import select_by_loss
    job=OUT/"training"/name
    if not (job/"checkpoints"/f"global_step_{target}"/"size_complete.json").is_file():return []
    report=job/"selected-by-loss.json"
    if not report.is_file() or read(report)["candidates"][-1]["step"]!=target:
        select_by_loss(job,target)
    available={}
    for record in read(report)["candidates"]:
        step=record["step"]
        paths=[Path(record["checkpoint"]),job/"checkpoints"/f"global_step_{step}",job/"evaluation-weights"/f"global_step_{step}"]
        for path in paths:
            if (path/"size_policy.json").is_file() and (path/payload(path)).is_file():
                available[step]=dict(source=path,mean=record["mean_loss_500"])
                break
    if target not in available:raise RuntimeError(f"No final weights for {name} {target}")
    if len(available)<3:raise RuntimeError(f"Need three distinct checkpoints for {name}")
    remaining=set(available)-{target}
    best=min(remaining,key=lambda s:(available[s]["mean"],s))
    early=min(remaining-{best},key=lambda s:(abs(s-.9*target),s))
    choices=(("final",target),("best",best),("early",early))
    return [dict(model=name,step=s,roles=[role],mean_loss_500=available[s]["mean"],source=str(available[s]["source"]),
                 fast=str(pin(name,s,available[s]["source"]))) for role,s in choices]
