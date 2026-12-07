"""Measure deployed checkpoint bytes and the elapsed time observed in this run."""
import json
from pathlib import Path
from statistics import median
import subprocess

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS
from size_runtime import OUT


def sizes(folder):
    return {str(p.relative_to(folder)):p.stat().st_size for p in folder.rglob("*") if p.is_file()}


def main():
    raw=OUT/"training/raw"
    clock={}
    for launch in sorted(raw.glob("launches/*/driver-identity.json")):
        pid=json.loads(launch.read_bytes())["pid"]
        for file in sorted((raw.parent/"tensorboard").glob(f"events.out.tfevents.*.{pid}.*")):
            log=EventAccumulator(str(file),size_guidance={SCALARS:0}).Reload()
            if "train/loss" in log.Tags()["scalars"]:
                clock.update({x.step+1:x.wall_time for x in log.Scalars("train/loss")})
    dirs=sorted((raw/"checkpoints").glob("global_step_*/size_complete.json"))
    full=[]
    for mark in dirs:
        folder=mark.parent
        iteration=int(folder.name.split("_")[-1])
        files=sizes(folder)
        # Directory creation to the post-barrier completion file, independent of log ordering.
        stat=subprocess.check_output(["stat","-c","%w",str(folder)],text=True).strip()
        created=float(subprocess.check_output(["date","-d",stat,"+%s.%N"],text=True)) if stat!="-" else None
        full.append(dict(step=iteration,files=files,bytes=sum(files.values()),
                         filesystem_write_seconds=(mark.stat().st_mtime-created if created else None),
                         adjacent_log_gap_s={str(j):round(clock[j]-clock[j-1],3) for j in (iteration,iteration+1)
                                             if j in clock and j-1 in clock}))
    previous=OUT/"accept-prompt-shard"
    small=[]
    for mark in sorted(previous.glob("*/size_complete.json")):
        files=sizes(mark.parent)
        small.append(dict(name=mark.parent.name,bytes=sum(files.values()),files=files))
    print(json.dumps(dict(regular_update_seconds=median(clock[j]-clock[j-1] for j in clock if j-1 in clock),
                          full=sorted(full,key=lambda r:r["step"]),prompt_cpu_fixture=small)))


if __name__=="__main__":
    main()
