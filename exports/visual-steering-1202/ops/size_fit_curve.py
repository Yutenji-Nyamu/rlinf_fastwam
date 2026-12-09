"""Read this training job's TensorBoard loss and the matching closed-loop checkpoint scores."""
import argparse
import json
from pathlib import Path
from statistics import mean

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS


def raw_sampling(folder, updates):
    """Reconstruct the actual deterministic draws, including overlaps and repeats."""
    from math import ceil
    from omegaconf import OmegaConf
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    from size_pools import PoolWindows

    recipe = json.loads((folder / "recipe.json").read_bytes())
    manifest = json.loads((folder / recipe["manifest"]).read_bytes())
    config = OmegaConf.load(max(folder.glob("launches/*/resolved.yaml")))
    batch = int(config.actor.global_batch_size)
    starts = sum(stop - start for row in manifest["raw"] for start, stop in row["spans"])
    nominal = starts / batch
    samples = PoolWindows(manifest, {}, int(config.actor.seed), 0, updates)
    seen = set()
    counts = []
    for step in sorted(s for s in {ceil(nominal), 2000, updates} if 0 < s <= updates):
        first = counts[-1]["step"] * batch if counts else 0
        for i in range(first, step * batch):
            _, row, frame, _ = samples.locate(i)
            seen.add(row["offset"] + frame)
        counts.append(dict(step=step, draws=step * batch, distinct_starts=len(seen)))
    return dict(episodes=len(manifest["raw"]), batch=batch, starts=starts,
                steps_per_nominal_pass=nominal, draws=counts)


def loss_selection(folder, windows):
    """Compare equal trailing windows at complete checkpoints of this training run."""
    by_end = {w["last"]: w for w in windows if w["n"] == 100}
    candidates = []
    sources = {}
    for pattern in ("evaluation-weights/global_step_*/inference-only.json",
                    "checkpoints/global_step_*/size_complete.json"):
        sources.update((int(p.parent.name.removeprefix("global_step_")),p.parent) for p in folder.glob(pattern))
    for step, checkpoint in sources.items():
        ends = list(range(step-400, step+1, 100))
        if all(end in by_end for end in ends):
            candidates.append(dict(step=step, checkpoint=str(checkpoint),
                                   mean_loss_500=mean(by_end[e]["mean_loss"] for e in ends)))
    return sorted(candidates, key=lambda x:x["step"])


def draw(folder, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if data.get("step_losses"):
        import numpy as np
        steps,values=np.array(data["step_losses"]).T
        width=min(50,len(values))
        trend=np.convolve(values, np.full(width,1/width), mode="valid")
        finish=int(steps[-1])
        fig,axes=plt.subplots(1,2,figsize=(10,3.65),constrained_layout=True)
        for ax,start,title in zip(axes,[int(steps[0]),max(int(steps[0]),finish-499)],
                                  ["All updates","Final 500 updates"]):
            keep=steps>=start
            smooth_steps=steps[width-1:]
            ax.plot(steps[keep],values[keep],lw=.65,color="#8397a6",alpha=.72,label="Each update")
            ax.plot(smooth_steps[smooth_steps>=start],trend[smooth_steps>=start],lw=1.9,
                    color="#006550",label=f"Trailing {width}-update mean")
            ax.set(xlabel="Optimizer update",ylabel="Training action loss",title=title)
            ax.grid(axis="y",alpha=.20)
            ax.legend(frameon=False,fontsize=8)
        fig.savefig(folder/"fit-curve.png",dpi=155)
        plt.close(fig)
        return

    short_run = "individual_losses" in data
    losses = data.get("individual_losses") or [(w["last"], w["mean_loss"]) for w in data["windows"]]
    if not losses:
        return
    scores = [] if "sampling" in data else data["dev_success"]
    fig, axes = plt.subplots(1, 2 if scores else 1, figsize=(8.6 if scores else 4.8, 3.4),
                             squeeze=False, constrained_layout=True)
    left = axes[0, 0]
    steps, values = zip(*losses)
    left.plot(steps, values, color="#14695f", marker="o", ms=4, label="100-update mean")
    left.set(xlabel="Optimizer update", ylabel="Action loss",
             title="Recorded training loss" if short_run else "Training loss (100-update means)")
    left.grid(axis="y", alpha=.2)
    if len(steps) <= 4:
        left.set_xticks(steps)
    if data.get("loss_checkpoints"):
        pts=data["loss_checkpoints"]
        left.plot([row["step"] for row in pts], [row["mean_loss_500"] for row in pts],
                  color="#a95734", marker="s", ls="--", label="500-update checkpoint mean")
        left.legend(frameon=False)
    if scores:
        right = axes[0, 1]
        steps = [r["step"] for r in scores]
        right.plot(steps, [r["success"] / r["n"] for r in scores], color="#6049a9", marker="o")
        right.set(xlabel="Optimizer update", ylabel="Native success rate", ylim=(-.08, 1.12),
                  title="Same held-out scenes at each checkpoint", xticks=steps)
        for r in scores:
            right.annotate(f"{r['success']}/{r['n']}", (r["step"], r["success"] / r["n"]),
                           xytext=(0, 7), textcoords="offset points", ha="center")
        right.grid(axis="y", alpha=.2)
    fig.savefig(folder / "fit-curve.png", dpi=135)
    plt.close(fig)


def loss_events(folder):
    for identity in sorted(folder.glob("launches/*/driver-identity.json")):
        pid=json.loads(identity.read_bytes())["pid"]
        for file in sorted((folder.parent/"tensorboard").glob(f"events.out.tfevents.*.{pid}.*")):
            events=EventAccumulator(str(file),size_guidance={SCALARS:0}).Reload()
            if "train/loss" not in events.Tags()["scalars"]:
                continue
            yield events.Scalars("train/loss")


def update_timing(runs):
    intervals = {}
    for run in runs:
        for earlier,later in zip(run,run[1:]):
            if later.step==earlier.step+1 and later.wall_time>=earlier.wall_time:
                intervals[later.step+1] = later.wall_time-earlier.wall_time
    if not intervals:
        return {}
    average = mean(intervals.values())
    return dict(timed_updates=len(intervals), mean_seconds=average, windows_per_second=32/average,
                five_thousand_hours=5000*average/3600)


def collect(folder):
    runs = list(loss_events(folder))
    # RLinf logs the zero-based loop index after the optimizer update.
    points = {e.step+1:e.value for run in runs for e in run}
    by_window={}
    for step,value in sorted(points.items()):
        by_window.setdefault((step-1)//100,[]).append((step,value))
    path=folder/"selected.json"
    if path.exists():
        scores=json.loads(path.read_bytes())["candidates"]
    else:
        branch="B" if "guide" in folder.name else "A"
        summaries=(folder.parent.parent/"evaluation96").glob(f"{folder.name}-step-*/dev/{branch}/summary.json")
        scores=[]
        for file in summaries:
            score=json.loads(file.read_bytes())
            step=int(file.parents[2].name.rsplit("-",1)[1])
            if Path(score["checkpoint"])==folder/"checkpoints"/f"global_step_{step}":
                scores.append(dict(step=step,n=score["n"],success=score["success"]))
        scores.sort(key=lambda row:row["step"])
    data=dict(updates_logged=len(points),last_update=max(points,default=0),timing=update_timing(runs),
              windows=[dict(first=v[0][0],last=v[-1][0],n=len(v),mean_loss=mean(x[1] for x in v))
                       for v in by_window.values()],
              dev_success=[{k:s[k] for k in ("step","n","success")} for s in scores])
    if len(points)>4:
        data["step_losses"]=sorted(points.items())
        data["loss_checkpoints"]=loss_selection(folder,data["windows"])
    if folder.name in ("raw","action-expert-raw") and points:
        data["sampling"]=raw_sampling(folder,max(points))
    if len(points)<=4:
        data["individual_losses"]=sorted(points.items())
    tmp=folder/"fit-curve.partial"
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(folder/"fit-curve.json")
    draw(folder,data)
    return data


if __name__=="__main__":
    from size_queue_handoff import retiring_parent
    if retiring_parent():
        raise SystemExit(75)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    args=cli.parse_args()
    result=collect(args.folder)
    print(json.dumps(result))
    request = args.folder/"postfit-input-request.json"
    if request.is_file() and (args.folder/"checkpoints/global_step_40000/size_complete.json").is_file():
        from size_postfit_probe import run_requested
        run_requested(args.folder, request)
