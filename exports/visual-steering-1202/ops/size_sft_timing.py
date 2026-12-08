"""Account for actual optimizer-step wall time; optionally summarize sampled Python phases."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import mean, median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS


def load(path):
    return json.loads(path.read_bytes())


def events(folder):
    steps = {}
    tags_used = set()
    for identity in sorted(folder.glob("launches/*/driver-identity.json")):
        pid = load(identity)["pid"]
        for file in sorted((folder.parent/"tensorboard").glob(f"events.out.tfevents.*.{pid}.*")):
            logs = EventAccumulator(str(file), size_guidance={SCALARS: 0}).Reload()
            tags = logs.Tags()["scalars"]
            if "train/loss" not in tags:
                continue
            tags_used.update(tags)
            actor = {e.step:e.value for e in logs.Scalars("time/training")}
            runner = {e.step:e.value for e in logs.Scalars("time/step")}
            previous = None
            for e in logs.Scalars("train/loss"):
                if e.step in actor and e.step in runner:
                    elapsed = (e.wall_time-previous.wall_time if previous and e.step==previous.step+1 else None)
                    steps[e.step+1] = (actor[e.step],runner[e.step],elapsed,e.value)
                previous=e
    return steps, sorted(tags_used)


def summary(steps, interval):
    if not steps:
        return {}
    matched = {k:v for k,v in steps.items() if v[2] is not None}
    n = len(matched)
    actor = mean(v[0] for v in matched.values())
    ordinary = [v for k,v in matched.items() if k % interval]
    saves = [v for k,v in matched.items() if not k % interval]
    ordinary_runner = median(v[1]-v[0] for v in ordinary)
    delays = [v[1]-v[0]-ordinary_runner for v in saves]
    wall = mean(v[2] for v in matched.values())
    # The saved log timestamp is after the wait; per-launch wall time excludes restart gaps.
    overhead = sum(delays)/n
    last = max(steps)
    trend = [mean(steps[i][3] for i in range(k-499,k+1)) for k in range(500,last+1,500)
             if all(i in steps for i in range(k-499,k+1))]
    return dict(first=min(steps), last=last, timed=n, wall_s=wall, worker_s=actor,
                ordinary_median_s=median(v[2] for v in ordinary),ordinary_actor_median_s=median(v[0] for v in ordinary),
                save_events=len(saves),save_overhead_total_s=sum(delays),
                save_overhead_median_s=median(delays) if delays else None, save_amortized_s=overhead,
                other_s=wall-actor-overhead, windows_s=32/wall,
                nominal_pass_min=(23170/32)*wall/60, mean_loss_500=trend)


def sample_file(path):
    # py-spy --threads --idle --nonblocking --format raw. Other threads overlap the
    # owner thread in time. Keep separate counts for autograd's recomputation signal.
    phases, forward, recompute = Counter(), Counter(), Counter()
    main_count = 0
    for line in path.read_text().splitlines():
        stack, raw_count = line.rsplit(" ",1)
        count = int(raw_count)
        thread, _, stack = stack.partition(";")
        if "unpack_hook (torch/utils/checkpoint.py" in stack and "compute_layer_complete (gemma_pytorch.py" in stack:
            recompute["gemma_unpacked_recompute"] += count
        if ": MainThread" not in thread:
            continue
        main_count += count
        # These are the call sites from the deployed RLinf fsdp_sft_worker.py.
        entry = re.search(r"run_training \(rlinf/workers/sft/fsdp_sft_worker.py:(\d+)\)",stack)
        phase = {"150":"input", "162":"forward_and_loss", "167":"backward",
                 "170":"optimizer_and_clip"}.get(entry.group(1) if entry else "", "other")
        phases[phase] += count
        if phase == "forward_and_loss":
            if stack.endswith("get_train_model_output (rlinf/workers/sft/fsdp_vla_sft_worker.py:118)"):
                key = "loss_scalar_read"
            elif "compute_layer_complete (gemma_pytorch.py" in stack:
                key = "joint_gemma_layers"
            elif "embed_prefix (pi0_pytorch.py" in stack or "vision_model (" in stack:
                key = "image_text_embedding"
            else:
                key = "other_forward"
            forward[key] += count
    return dict(samples=main_count, phases=dict(phases), forward_detail=dict(forward),
                other_thread_observations=dict(recompute))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--sample",action="append",type=Path,default=[])
    args=p.parse_args()
    report={"time":datetime.now().astimezone().isoformat(timespec="seconds"),"jobs":{},
            "samples":{path.name:sample_file(path) for path in args.sample}}
    for name in ("action-expert-raw","prompt-task-8","prompt-task-16","prompt-task-32"):
        folder=args.root/"training"/name
        records,tags=events(folder)
        every=500 if name.startswith("action-expert") else 100
        snapshots=[load(p)["save_seconds"] for p in folder.glob("checkpoints/global_step_*/size_complete.json")
                   if "save_seconds" in load(p)]
        report["jobs"][name]={"all":summary(records,every),
                             "first_5k":summary({k:v for k,v in records.items() if k<=5000},every),
                             "after_5k":summary({k:v for k,v in records.items() if k>5000},every),
                             "retained_save_count":len(snapshots),
                             "retained_save_median_s":median(snapshots) if snapshots else None,"tags":tags}
    target=args.root/"size-sft-timing.json"
    temp=target.with_suffix(".partial")
    temp.write_text(json.dumps(report,indent=2))
    temp.replace(target)
    print({key:item["all"].get("last") for key,item in report["jobs"].items()},report["samples"])


if __name__ == "__main__":
    main()
