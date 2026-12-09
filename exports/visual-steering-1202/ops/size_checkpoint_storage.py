"""Keep the latest and best complete action-expert checkpoints on the fast data disk."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from statistics import mean

from size_runtime import OUT, SFT_STEPS

HOT=Path("/data/chenyiteng/models/size-ranking-1207")
JOBS=("action-expert-raw","action-expert-guide")
ARCHIVE_EVERY=1000


def write(path, value):
    pending=path.with_name(path.name+".partial")
    pending.write_text(json.dumps(value,indent=2))
    pending.replace(path)


def losses(folder, *, new_launches_only=False):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS
    values={}
    for identity in sorted(folder.glob("launches/*/driver-identity.json")):
        if new_launches_only and identity.parent.is_symlink():
            continue
        pid=json.loads(identity.read_bytes())["pid"]
        for path in (folder.parent/"tensorboard").glob(f"events.out.tfevents.*.{pid}.*"):
            acc=EventAccumulator(str(path),size_guidance={SCALARS:0}).Reload()
            if "train/loss" in acc.Tags()["scalars"]:
                values.update((e.step+1,e.value) for e in acc.Scalars("train/loss"))
    return values


def link(folder, name, target):
    pending=folder/("."+name+".partial")
    pending.unlink(missing_ok=True)
    pending.symlink_to(target,target_is_directory=True)
    pending.replace(folder/name)


def preserve_evaluation_weights(folder, source, step):
    """Keep inference files on Data2 without duplicating a live checkpoint's weight blocks."""
    dest=folder/"evaluation-weights"/source.name
    marker=dest/"inference-only.json"
    weights=Path("actor/model_state_dict/full_weights.pt")
    if marker.is_file():
        if json.loads(marker.read_bytes())["step"]!=step or not (dest/weights).is_file():
            raise ValueError(f"Incomplete inference archive at {dest}")
        return
    (dest/weights.parent).mkdir(parents=True,exist_ok=True)
    for part in (weights,Path("size_policy.json")):
        if not (dest/part).exists():
            os.link(source/part,dest/part)
        elif not os.path.samefile(source/part,dest/part):
            raise ValueError(f"Conflicting inference weights in {dest}")
    write(marker,dict(step=step,bytes=(dest/weights).stat().st_size))


def rotate(folder, hot, checkpoints, values):
    latest=max(checkpoints)
    scores={s:mean(values[i] for i in range(s-499,s+1)) for s in checkpoints
            if s>=500 and all(i in values for i in range(s-499,s+1))}
    best=min(scores,key=lambda s:(scores[s],s)) if scores else None
    if best is None and (hot/"best-loss").exists():
        best=int((hot/"best-loss").resolve().name.split("_")[-1])
    keep={s for s in (latest,best) if s is not None}
    for step in sorted(keep):
        source=checkpoints[step]
        target=hot/source.name
        if not (target/".size-hot-copy.json").exists():
            pending=hot/(source.name+".incoming")
            pending.mkdir(exist_ok=True)
            subprocess.run(["rsync","-a","--partial",str(source)+"/",str(pending)+"/"],check=True)
            if json.loads((pending/"size_complete.json").read_bytes())["step"]!=step:
                raise ValueError("Hot checkpoint has a different training step")
            write(pending/".size-hot-copy.json",{"archive":str(source),"step":step})
            pending.rename(target)
    link(hot,"latest",checkpoints[latest].name)
    if best is not None:
        link(hot,"best-loss",checkpoints[best].name)
    for marker in hot.glob("global_step_[0-9]*/.size-hot-copy.json"):
        if marker.parent.is_symlink() or not marker.parent.name.removeprefix("global_step_").isdigit():
            continue
        old=json.loads(marker.read_bytes())
        s=old["step"]
        if (s not in keep and s in checkpoints and old["archive"]==str(checkpoints[s]) and
                marker.parent.name==checkpoints[s].name and (checkpoints[s]/"size_complete.json").is_file()):
            shutil.rmtree(marker.parent)
    complete=best is not None and len(scores)==len(checkpoints)
    history=folder/"checkpoint-loss-history.json"
    logged=json.loads(history.read_bytes()) if history.exists() else {}
    logged.update({str(s):v for s,v in scores.items()})
    write(history,logged)
    # The training driver writes to data2 first so interrupted fast-disk copies
    # cannot break resume. Retire a non-milestone only after both slots commit.
    if complete:
        for step,source in checkpoints.items():
            if step%ARCHIVE_EVERY==0:
                continue
            if (folder.name not in JOBS or source!=folder/"checkpoints"/f"global_step_{step}"
                    or source.is_symlink() or step<=0 or step%500!=0):
                raise ValueError("Unexpected rolling-checkpoint path")
            meta=json.loads((source/"size_complete.json").read_bytes())
            policy=json.loads((source/"size_policy.json").read_bytes())
            if meta.get("stage")!=folder.name or meta.get("step")!=step or policy.get("update_scope")!="action_expert":
                raise ValueError("Only checkpoints from this action-expert run may rotate")
            preserve_evaluation_weights(folder,source,step)
            if step in keep:
                continue
            retired=source.with_name("."+source.name+".retired")
            source.rename(retired)
            shutil.rmtree(retired)
    write(hot/"retention.json",dict(archive=str(folder/"checkpoints"),latest=latest,best=best,
          mean_loss_500=scores.get(best),compare_every=500,archive_every=ARCHIVE_EVERY,
          evaluation_weights_every=500,updated=time.time()))
    return complete


def follow(job, parent=None, target=SFT_STEPS):
    folder=OUT/"training"/job
    hot=HOT/job
    decision=OUT/"checks"/f"{job}-tiered-checkpoint.json"
    if decision.is_file():
        selected=json.loads(decision.read_bytes())
        hot=Path(selected.get("hot",str(hot)))
    if (hot/"tiered-storage.json").is_file():
        return follow_tiered(folder,hot,parent,target)
    hot.mkdir(parents=True,exist_ok=True)
    lock=(hot/"rotation.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        return
    seen=()
    while True:
        checkpoints={int(p.parent.name.removeprefix("global_step_")):p.parent
                     for p in (folder/"checkpoints").glob("global_step_*/size_complete.json")}
        now=tuple(sorted(checkpoints))
        if now and now!=seen:
            try:
                if rotate(folder,hot,checkpoints,losses(folder)):
                    seen=now
            except (OSError,subprocess.CalledProcessError) as exc:
                if parent is None:
                    raise
                print(f"Hot copy pending for {job}: {exc}",flush=True)
                time.sleep(40)
        if parent is None or not Path(f"/proc/{parent}").exists() or (target in checkpoints and now==seen):
            return
        time.sleep(20)


def follow_tiered(folder,hot,parent,target):
    """Independent archive loop: finish queued copies even after training exits."""
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"training"))
    import size_tiered_checkpoint as storage
    try:
        with storage.lock(hot/"rotation.lock",blocking=True):
            while True:
                try:
                    config=storage.read(hot/storage.CONFIG)
                    volumes={"home":Path.home(),"data":hot,"data2":folder}
                    space={name:round(shutil.disk_usage(path).free/2**30,1) for name,path in volumes.items()}
                    storage.write_json(hot/"volume-status.json",dict(
                        free_gib=space, reserve_gib=config["reserve_bytes"]/2**30, observed_at=time.time()))
                    result=storage.reconcile(config,losses(folder))
                    storage.retire_legacy_cold(config,result,preserve_evaluation_weights)
                    storage.write_json(hot/"archive-status.json",dict(ok=True,**result))
                    alive=parent is not None and Path(f"/proc/{parent}").exists()
                    if result["pending"]==0 and (not alive or result.get("latest",0)>=target):
                        return
                except (OSError,ValueError) as exc:
                    storage.write_json(hot/"archive-status.json",dict(ok=False,error=str(exc),updated=time.time()))
                    print(f"Archive pending for {folder.name}: {exc}",flush=True)
                    if parent is None:
                        raise
                time.sleep(20)
    except BlockingIOError:
        return


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",choices=JOBS)
    p.add_argument("--parent",type=int)
    p.add_argument("--target", type=int, default=SFT_STEPS)
    args=p.parse_args()
    follow(args.job,args.parent,args.target)
