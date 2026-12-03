"""Read-only 256-trajectory Dojo learner and simulator report. Run with the RLinf venv."""
from collections import Counter
from pathlib import Path
import json
import math
import statistics
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

base = Path(json.loads((Path.home()/"deployment-20261127/bottle-score56/plan.json").read_bytes())["training_source"]).parent
GPUS = (5, 6)


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def lines(path):
    if not path.is_file():
        return []
    return [json.loads(row) for row in path.read_bytes().splitlines() if row.endswith(b"}")]


def learner(run):
    by_round = {}
    for path in sorted(run.rglob("events.out.tfevents*")):
        events = EventAccumulator(str(path), size_guidance={"scalars": 0})
        events.Reload()
        for tag in events.Tags()["scalars"]:
            for item in events.Scalars(tag):
                # EmbodiedRunner.run logs _step after incrementing global_step and checkpointing.
                values = by_round.setdefault(item.step + 1, {})
                if tag not in values or item.wall_time >= values[tag][0]:
                    value = float(item.value)
                    values[tag] = (item.wall_time, round(value, 6) if math.isfinite(value) else None)
    return by_round


def breakdown(w):
    ops = w["timed_operations"]
    return dict(startup=w["seconds_with_startup"] - w["reset_wall_s"] - w["rollout_seconds"],
                reset=w["reset_wall_s"], physics=ops["physics"], reward=ops["reward"],
                control=w["action_seconds"] - ops["physics"] - ops["reward"], render=ops["render"])


def episode_summary(rows):
    wins = sum(bool(r["success"]) for r in rows)
    counts = Counter(r["bottles"] for r in rows)
    return dict(n=len(rows), won=wins, actions=sum(r["actions"] for r in rows),
                mean_bottles=round(statistics.mean(r["bottles"] for r in rows), 3),
                bottles_hist=[counts[i] for i in range(5)], layouts=len({r["layout"] for r in rows}))


def main():
    plan = read(base / "plan.json")
    run = Path(plan["run"])
    active_since = 0
    stamps = {v["step"]: v["time"] for v in (read(p) for p in run.glob("*/checkpoints/global_step_*/dojo-complete.json"))}
    tb = learner(run)
    standard = {r["round"]: r for r in lines(base / "standard-evaluations.jsonl")}
    ev = lines(base / "evaluations.jsonl")
    initial = read(base / "initial-evaluation.json")
    if initial and not any(r["round"]==0 for r in ev):
        ev.insert(0, initial)
    values = {}
    waves = {}
    progress = {}
    for g in GPUS:
        root = base / f"native-g{g}"
        values[g] = {w["time"]: w["rows"] for w in lines(root / "completed-waves.jsonl")}
        waves[g] = [w for w in lines(root / "timing.jsonl")
                    if w.get("event") == "wave_complete" and w["time"] > active_since]
        p = read(root / "progress.json")
        progress[g] = {k: p[k] for k in ("time","mode","phase","processes") if k in p}
        if p.get("counts"):
            progress[g].update(width=len(p["counts"]), step=max(p["counts"]))
    evals = []
    initial_by_layout = {}
    for r in ev:
        rows = []
        limits = []
        for g in GPUS:
            # One 16-episode eval wave per GPU. Each completion precedes the official evaluation receipt.
            w = next((w for w in reversed(waves[g]) if w["mode"] == "eval" and w["time"] <= r["time"]), None)
            if w and r["time"]-w["time"] < 1800:
                rows.extend(values[g][w["time"]])
                limits.append((w["time"]-w["seconds_with_startup"],w["time"]))
        scores = standard.get(r["round"], {})
        item = dict(round=r["round"], time=r["time"], official25=scores.get("successes"))
        if len(rows)==32 and len({x["layout"] for x in rows})==32:
            item.update(episode_summary(rows))
            item["native_wall_s"] = round(max(e for _,e in limits)-min(b for b,_ in limits), 2)
            by_layout={x["layout"]:bool(x["success"]) for x in rows}
            if not r["round"]:
                initial_by_layout=by_layout
            elif initial_by_layout.keys()==by_layout.keys():
                item["paired_gain_loss"]=[sum(v and not initial_by_layout[k] for k,v in by_layout.items()),
                                          sum(not v and initial_by_layout[k] for k,v in by_layout.items())]
            if not r["round"] and item["official25"] is None:
                item["official25"] = sum(x["success"] for x in sorted(rows,key=lambda x:x["layout"])[:25])
        evals.append(item)
    end_points = {n:d["time/step"][0] for n,d in tb.items() if "time/step" in d}
    end_points.update(stamps)
    handoffs = {}
    slots=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
    for path in sorted(slots.glob('slot*/ready.json')):
        receipt=read(path)
        if receipt and receipt["step"] not in end_points:
            # The slot records this only after a complete checkpoint; its time bounds
            # the finished rollout batches when the marker has rolled off the fast disk.
            n=receipt['step']
            handoffs[n]=min(handoffs.get(n,receipt['time']),receipt['time'])
    end_points.update(handoffs)
    rounds = []
    skipped = []
    previous = active_since
    for n, end in sorted(end_points.items()):
        d = tb.get(n, {})
        # A recently resumed run may have collected partial batches before an interruption.
        # A complete update contributes 128 episodes on each GPU at either width.
        cutoff = previous
        if "time/step" in d and d["time/step"][1]:
            cutoff = max(cutoff, d["time/step"][0] - d["time/step"][1] - 5)
        eligible = [[w for w in waves[g] if w["mode"] == "train" and cutoff < w["time"] <= end + 1] for g in GPUS]
        width = sum(eligible[0][-1]["lanes_per_process"]) if eligible[0] else 0
        expected = 128 // width if width in (32, 64) else 0
        selected = [side[-expected:] if expected else [] for side in eligible]
        previous = end
        if not expected or any(len(side)!=expected or any(w["lanes_per_process"] != [width//4]*4 for w in side) for side in selected):
            skipped.append(n)
            continue
        rows = [r for g,side in zip(GPUS,selected) for w in side for r in values[g][w["time"]]]
        if len(rows)!=256 or ("env/success_once" in d and sum(x["success"] for x in rows)!=round(256*d["env/success_once"][1])):
            skipped.append(n)
            continue
        parts = Counter()
        wave_times = []
        for pair in zip(*selected):
            slow = max(pair, key=lambda w: w["time"])
            parts.update(breakdown(slow))
            wave_times.append([[round(w["time"]-w["seconds_with_startup"],2),round(w["time"],2),
                                sum(r["actions"] for r in values[g][w["time"]])]
                               for g,w in zip(GPUS,pair)])
        tags = {k:v for k,(_,v) in d.items() if k.startswith(("time/","train/","rollout/")) or k in ("env/success_once","eval/success_once")}
        anchor="handoff" if n in handoffs else ("checkpoint" if n in stamps else "tensorboard")
        rounds.append(dict(round=n,time=end,envs_per_card=width,anchor=anchor,
                           **episode_summary(rows), native_parts_s={k:round(v,2) for k,v in parts.items()},
                           native_sample_s=round(max(w[1] for w in wave_times[-1])-min(w[0] for w in wave_times[0]),2),
                           waves=wave_times,tb=tags))
    return dict(time=time.time(),checkpoints=stamps, progress=progress, eval=evals,rounds=rounds,
                skipped=skipped, tb_tags=sorted(set().union(*(x.keys() for x in tb.values()))))


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",",":"), allow_nan=False))
