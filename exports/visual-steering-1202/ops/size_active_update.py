"""Read the producing driver's updates and both retention receipts without opening a GPU context."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
from statistics import median
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS
from size_runtime import B,OUT

def main():
    job=OUT/"training/action-expert-raw"
    run=max(job.glob("launches/*/driver-identity.json"))
    ident=json.loads(run.read_bytes())
    log=next((job.parent/"tensorboard").glob(f"events.out.tfevents.*.{ident['pid']}.*"))
    events=EventAccumulator(str(log),size_guidance={SCALARS:0}).Reload()
    pts=events.Scalars("train/loss")
    resume=int(Path(ident["resume_dir"]).name.split("_")[-1])
    rows=[p for p in pts if p.step+1>resume]
    if not rows:raise ValueError("Waiting for a new optimization step")
    intervals=[b.wall_time-a.wall_time for a,b in zip(rows,rows[1:]) if b.step==a.step+1 and (b.step+1)%500 not in (0,1,2)]
    out=dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),resume=resume,first=rows[0].step+1,
             last=rows[-1].step+1,updates=len(rows),median_step_s=median(intervals[-200:]) if intervals else None,
             latest_loss=rows[-1].value,checkpoints=sorted(int(p.parent.name.split("_")[-1]) for p in job.glob("checkpoints/global_step_*/size_complete.json")),
             ranks=[json.loads((job/f"activation-policy-rank-{rank}.json").read_bytes()) for rank in (0,1)],
             gpu=subprocess.check_output(["nvidia-smi","-i","5,6","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"],text=True).splitlines(),
             plan=json.loads((B/"size-ranking-1207/sorting-plan.json").read_bytes()))
    (B/"results/size-production-activation.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["time"],out["resume"],out["last"],out["median_step_s"],out["gpu"])
if __name__=="__main__":
    main()
