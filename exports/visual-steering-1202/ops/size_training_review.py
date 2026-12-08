"""Compare each run's individual optimizer losses and the corresponding native evaluations."""
from datetime import datetime
import json
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from size_runtime import OUT
from size_fit_curve import loss_events, update_timing


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def main():
    names = ["action-expert-raw", *(f"prompt-task-{n}" for n in (8, 16, 32)),
             "action-expert-guide", *(f"prompt-guide-{n}" for n in (8, 16, 32))]
    series, training = {}, {}
    for name in names:
        folder = OUT / "training" / name
        runs = list(loss_events(folder))
        logged = {event.step+1:event.value for run in runs for event in run}
        if not logged:
            training[name] = {"state": "no optimizer update logged"}
            continue
        steps = sorted(logged)
        if steps != list(range(1, steps[-1] + 1)):
            raise ValueError(f"Missing optimizer losses for {name}")
        windows = [mean(logged[i] for i in range(end-499, end+1)) for end in range(500,steps[-1]+1,500)]
        chosen = read(folder / "selected-by-loss.json")
        timing = update_timing(runs)
        training[name] = dict(steps=steps[-1], mean_per_500=windows, selected=chosen.get("step"), timing=timing,
                              completed_through=max((r["step"] for r in chosen.get("candidates",[])),default=0),
                              final_two_change_pct=100 * (windows[-1]/windows[-2] - 1) if len(windows)>1 else None)
        series[name] = np.array([logged[i] for i in steps])
    evalu = {}
    for folder in sorted((OUT / "evaluation96").glob("*/formal/[AB]")):
        rows = [read(p) for p in folder.glob("seed-*/result.json")]
        if rows:
            evalu[f"{folder.parents[1].name}/{folder.name}"] = dict(n=len(rows), success=sum(bool(r["native_success"]) for r in rows))
    data = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"), training=training, evaluations=evalu)
    (OUT/"training-review.json").write_text(json.dumps(data,indent=2))
    if not series:
        return
    fig, axes = plt.subplots(len(series), 2, figsize=(10, 2.05*len(series)+.6), squeeze=False, constrained_layout=True)
    for (name, values), pair in zip(series.items(),axes):
        steps = np.arange(1,len(values)+1)
        width = min(100,len(values))
        curve = np.convolve(values,np.ones(width)/width,mode="valid")
        for col,(ax,first) in enumerate(zip(pair,(1,max(1,len(values)-1999)))):
            at = steps>=first
            if col==0:
                ax.plot(steps[at],values[at],color="#bac6ce",lw=.45)
            keep = steps[width-1:]>=first
            ax.plot(steps[width-1:][keep],curve[keep],color="#096453",lw=1.5)
            if col==1:
                ends=np.arange(500,len(values)+1,500)
                means=[values[k-500:k].mean() for k in ends]
                mask=ends-249.5>=first
                ax.plot((ends-249.5)[mask],np.asarray(means)[mask],"o--",color="#a65a21",lw=1.2,ms=4)
            ax.ticklabel_format(axis="y",style="plain",useOffset=False)
            ax.grid(axis="y",alpha=.15)
        pair[0].set_ylabel(name.replace("action-expert-raw","Action expert").replace("prompt-task-","Prompt "))
    axes[0,0].set_title("All optimizer updates")
    axes[0,1].set_title("Last 2,000   |   100- and 500-update means")
    for ax in axes[-1]: ax.set_xlabel("Optimizer update")
    fig.suptitle("Size ranking   |   Action loss per update (grey) and 100-update mean (green)")
    fig.savefig(OUT/"training-review.png",dpi=140)
    plt.close(fig)
    print(json.dumps(data))


if __name__ == "__main__":
    main()
