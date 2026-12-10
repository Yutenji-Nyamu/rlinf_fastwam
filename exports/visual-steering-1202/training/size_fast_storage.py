"""Bounded fast working sets for the sorting jobs; optional prompt archives run outside SFT."""
import argparse
import ctypes
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import time

from size_tiered_checkpoint import read, replace_link, sync_dir, write_json

FAST = Path("/data/chenyiteng/models/size-ranking-1207/working")
POLICY = "fast-working-v1.json"
# 200 GiB available to users, plus 4 GiB for this queue's small evaluation outputs.
ARCHIVE_FLOOR_GIB = 204
SORTING_JOBS = ("action-expert-raw","prompt-task-32","prompt-task-256-cspd-adamw",
                "prompt-task-64-cspd-adamw","prompt-task-64-cspd-muon","prompt-task-256-cspd-muon")


def exchange(left, right):
    # Atomic directory-to-link cutover. Readers always see a complete layout.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(-100, os.fsencode(left), -100, os.fsencode(right), 2):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(left))


def copy_complete(source, dest):
    def copy(path, target):
        if os.stat(path).st_dev == dest.parent.stat().st_dev:
            target=Path(target)
            if target.is_file() and os.path.samefile(path,target):
                return target
            pending=target.with_name(target.name+".link-tmp")
            if pending.exists():
                pending.unlink()
            os.link(path,pending)
            os.replace(pending,target)
            return target
        return shutil.copy2(path, target)
    temp = dest.with_name("." + dest.name + ".staging")
    shutil.copytree(source, temp, copy_function=copy, dirs_exist_ok=True)
    if (temp/"size_complete.json").read_bytes() != (source/"size_complete.json").read_bytes():
        raise ValueError(f"Checkpoint changed while staging {source}")
    if temp.stat().st_dev != source.stat().st_dev:
        # Off the training thread. Commit cross-volume copies only after verifying the payload.
        import hashlib
        for item in source.rglob("*"):
            if not item.is_file():
                continue
            other = temp/item.relative_to(source)
            with item.open("rb") as left, other.open("rb") as right:
                def digest(stream):
                    value = hashlib.sha256()
                    for chunk in iter(lambda:stream.read(4*1024**2),b""):
                        value.update(chunk)
                    return value.digest()
                if digest(left) != digest(right):
                    raise OSError(f"Checkpoint copy differed at {item.name}")
                os.fsync(right.fileno())
    sync_dir(temp)
    temp.rename(dest)
    sync_dir(dest.parent)


def enable_job(job):
    job = Path(job)
    config = read(job.parent.parent/"checks"/POLICY)
    if config is None and job.parent == Path("/data2/chenyiteng/results/size-ranking-1207/training"):
        config = dict(jobs=SORTING_JOBS,reserve_gib=48)
    if not config or job.name not in config.get("jobs", []):
        return False
    FAST.mkdir(parents=True, exist_ok=True)
    with (FAST/"setup.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        logs = job.parent/"tensorboard"
        if not logs.exists():
            (FAST/"tensorboard").mkdir(exist_ok=True)
            logs.symlink_to(FAST/"tensorboard",target_is_directory=True)
        if logs.is_dir() and not logs.is_symlink():
            fast_logs = FAST/"tensorboard"
            fast_logs.mkdir(exist_ok=True)
            legacy_logs = logs.with_name(".pre-fast-tensorboard")
            # Existing event files are immutable after the handoff. New events write to Data.
            for event in logs.iterdir():
                if not (fast_logs/event.name).exists() and not (fast_logs/event.name).is_symlink():
                    (fast_logs/event.name).symlink_to(legacy_logs/event.name)
            if not legacy_logs.is_symlink():
                legacy_logs.symlink_to(fast_logs,target_is_directory=True)
            exchange(logs,legacy_logs)
        dest, legacy = FAST/job.name, job.with_name(".pre-fast-"+job.name)
        if job.is_symlink():
            if job.resolve()!=dest or not (dest/POLICY).is_file():
                raise ValueError(f"Unexpected steering job path {job}")
            return True
        if not job.is_dir() or (legacy.exists() and not legacy.is_symlink()):
            raise ValueError(f"Unexpected legacy working directory {job}")
        dest.mkdir(exist_ok=True)
        for name in ("checkpoints","launches"):
            (dest/name).mkdir(exist_ok=True)
        checkpoints={int(p.parent.name[12:]):p.parent for p in (job/"checkpoints").glob("global_step_*/size_complete.json")}
        latest=max(checkpoints,default=0)
        scores=read(job/"checkpoint-loss-history.json",{})
        scored=[s for s in checkpoints if str(s) in scores]
        best=min(scored,key=lambda s:(scores[str(s)],s),default=latest)
        for entry in job.iterdir():
            if entry.name in ("checkpoints","launches"):
                continue
            target=dest/entry.name
            if entry.is_file():
                shutil.copy2(entry,target)
            elif not target.is_symlink():
                target.symlink_to(legacy/entry.name,target_is_directory=True)
        for source in (job/"launches").glob("*"):
            target=dest/"launches"/source.name
            if not target.is_symlink():
                target.symlink_to(legacy/"launches"/source.name,target_is_directory=True)
        for step, source in checkpoints.items():
            target=dest/"checkpoints"/source.name
            if step in (latest,best):
                old_hot=FAST.parent/job.name/source.name
                if old_hot.is_dir() and read(old_hot/"size_complete.json")==read(source/"size_complete.json"):
                    source=old_hot
                if not target.is_dir():
                    copy_complete(source,target)
            elif not target.is_symlink():
                target.symlink_to(legacy/"checkpoints"/source.name,target_is_directory=True)
        for source in (job/"checkpoints").glob("global_step_*"):
            target=dest/"checkpoints"/source.name
            if not target.exists() and not target.is_symlink():
                target.symlink_to(legacy/"checkpoints"/source.name,target_is_directory=True)
        write_json(dest/POLICY,dict(job=job.name,cutover=latest,previous_best=best,
                   archive=str(job.parent.parent/"prompt-milestones"/job.name),reserve_gib=config["reserve_gib"],
                   archive_floor_gib=config.get("archive_floor_gib", ARCHIVE_FLOOR_GIB)))
        if not legacy.is_symlink():
            legacy.symlink_to(dest,target_is_directory=True)
        exchange(job,legacy)
        return True


def archive_prompt_milestone(source, dest, floor_gib):
    """Leave the committed milestone on fast storage when the archive volume is low."""
    parent = dest.parent
    while not parent.exists():
        parent = parent.parent
    fs = os.statvfs(parent)
    block = fs.f_frsize or fs.f_bsize
    # Round files up to filesystem blocks and allow one metadata block per entry.
    required = 2 * block
    for entry in source.rglob("*"):
        required += block
        if entry.is_file():
            required += ((entry.stat().st_size + block - 1) // block) * block
    if fs.f_bavail * block - required < floor_gib * 2**30:
        return False
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy_complete(source, dest)
    except OSError as error:
        # copytree may wrap a concurrent ENOSPC in shutil.Error without an errno.
        if (error.errno not in (errno.ENOSPC, errno.EDQUOT)
                and not (isinstance(error, shutil.Error) and shutil.disk_usage(parent).free < required + floor_gib * 2**30)):
            raise
        return False
    return True


def roll(job, cfg, scores):
    root=job/"checkpoints"
    complete={int(p.parent.name[12:]):p.parent for p in root.glob("global_step_*/size_complete.json")}
    if not complete:
        return {}
    latest=max(complete)
    best=min((s for s in complete if str(s) in scores),key=lambda s:(scores[str(s)],s),default=None)
    is_prompt=job.name.startswith("prompt-")
    for name,step in (("latest",latest),("best-loss",best)):
        if step is None:
            continue
        selected=complete[step]
        if selected.is_symlink() and selected.resolve().stat().st_dev!=root.stat().st_dev:
            # A previous best can become known after its final tensorboard events arrive.
            staged=root/("."+selected.name+".promote")
            copy_complete(selected,staged)
            exchange(staged,selected)
            staged.unlink()
        replace_link(job/name,selected)
        old_root=FAST.parent/job.name
        if not is_prompt and old_root.is_dir():
            replace_link(old_root/name,complete[step])
    deferred = []
    floor_gib = cfg.get("archive_floor_gib", ARCHIVE_FLOOR_GIB)
    for step,source in complete.items():
        if source.is_symlink() or step<=cfg["cutover"]:
            continue
        milestone=is_prompt and step%1000==0
        archival=Path(cfg["archive"])/source.name
        if milestone and not (archival/"size_complete.json").is_file():
            if not archive_prompt_milestone(source, archival, floor_gib):
                deferred.append(step)
                continue
        if step in (latest,best) or best is None or str(step) not in scores:
            continue
        meta=read(source/"size_complete.json",{})
        if meta.get("stage")!=job.name or meta.get("step")!=step or source.resolve().parent!=root.resolve():
            raise ValueError(f"Unexpected stored checkpoint {source}")
        retired=root/("."+source.name+".retiring")
        if milestone:
            link=root/("."+source.name+".published")
            link.symlink_to(archival,target_is_directory=True)
            exchange(source,link)
            link.rename(retired)
        else:
            source.rename(retired)
        shutil.rmtree(retired)
    # Any fast copies of the previous latest/best can now yield to new ones.
    # Their pre-cutover originals remain accessible through the old job directory.
    for step in {s for s,p in complete.items() if s<=cfg["cutover"] and not p.is_symlink()} - {latest,best,0}:
        source=complete.get(step)
        legacy=job.with_name(".pre-fast-"+job.name)/"checkpoints"/f"global_step_{step}"
        if source is not None and not source.is_symlink() and (legacy/"size_complete.json").is_file():
            link=root/("."+source.name+".legacy")
            link.symlink_to(legacy,target_is_directory=True)
            exchange(source,link)
            shutil.rmtree(link)
    state=dict(latest=latest,best=best,mean_loss=scores.get(str(best)),free_gib=round(shutil.disk_usage(job).free/2**30,1),
               archive_floor_gib=floor_gib, archive_deferred_steps=sorted(deferred))
    write_json(job/"fast-retention.json",state)
    return state


def follow(job, parent, target):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ops"))
    from size_checkpoint_storage import losses
    with (job/"fast-rotation.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        config=read(job/POLICY)
        seen=None
        while True:
            markers=list((job/"checkpoints").glob("global_step_*/size_complete.json"))
            step=max((int(m.parent.name[12:]) for m in markers),default=0)
            if step and step!=seen:
                scores=read(job/"checkpoint-loss-history.json",{})
                span=100 if job.name.startswith("prompt-") else 500
                values=losses(job,new_launches_only=step>config["cutover"])
                for marker in markers:
                    s=int(marker.parent.name[12:])
                    if str(s) not in scores and s>=span and all(i in values for i in range(s-span+1,s+1)):
                        scores[str(s)]=mean(values[i] for i in range(s-span+1,s+1))
                write_json(job/"checkpoint-loss-history.json",scores)
                roll(job,config,scores)
                if str(step) in scores:
                    seen=step
            if not Path(f"/proc/{parent}").exists() or (seen is not None and seen>=target):
                return
            time.sleep(10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",type=Path)
    p.add_argument("parent",type=int)
    p.add_argument("target",type=int)
    a=p.parse_args()
    follow(a.job,a.parent,a.target)
