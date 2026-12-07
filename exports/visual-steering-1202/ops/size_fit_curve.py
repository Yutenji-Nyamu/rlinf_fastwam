"""Read this training job's TensorBoard loss and the matching closed-loop checkpoint scores."""
import argparse
import json
from pathlib import Path
from statistics import mean

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS


def collect(folder):
    points={}
    for identity in sorted(folder.glob("launches/*/driver-identity.json")):
        pid=json.loads(identity.read_bytes())["pid"]
        for file in sorted((folder.parent/"tensorboard").glob(f"events.out.tfevents.*.{pid}.*")):
            events=EventAccumulator(str(file),size_guidance={SCALARS:0}).Reload()
            if "train/loss" not in events.Tags()["scalars"]:
                continue
            for e in events.Scalars("train/loss"):
                # RLinf logs the zero-based loop index after the optimizer update.
                points[e.step+1]=e.value
    by_window={}
    for step,value in sorted(points.items()):
        by_window.setdefault((step-1)//100,[]).append((step,value))
    path=folder/"selected.json"
    scores=json.loads(path.read_bytes())["candidates"] if path.exists() else []
    data=dict(updates_logged=len(points),last_update=max(points,default=0),
              windows=[dict(first=v[0][0],last=v[-1][0],n=len(v),mean_loss=mean(x[1] for x in v))
                       for v in by_window.values()],
              dev_success=[{k:s[k] for k in ("step","n","success")} for s in scores])
    if len(points)<=4:
        data["individual_losses"]=sorted(points.items())
    tmp=folder/"fit-curve.partial"
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(folder/"fit-curve.json")
    return data


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    args=cli.parse_args()
    result=collect(args.folder)
    print(json.dumps(result))
