"""Reusable, opt-in RPent + 182 simulator panel. No scheduler, SDK or asset lookup on import."""
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from direct import play, observe_rt2

HERE = Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/name) for name in ("native186","x185")]
from native48 import PANEL, check_bank, read, require


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    temp.replace(path)


def measured(task):
    from rtcase import state
    return state(task)[0]


def run_case(worker, index, bank, seed, out, ask, settings, *, observe=observe_rt2, read_ee=measured):
    """Fresh scene per trial. Only RGB, camera matrices, instruction and EE reach the planner."""
    t0 = monotonic()
    name = bank["task"]
    row = bank["by_seed"][str(seed)]
    path = Path(out)/name/str(seed)
    result = path/"result.json"
    identity = dict(task=name,seed=seed,bank=bank["sha256"],instruction=row["text"],settings=settings)
    if result.is_file():
        prior = read(result)
        require(all(prior.get(k)==v for k,v in identity.items()),"output belongs to another protocol")
        return prior
    path.mkdir(parents=True,exist_ok=True)
    poses = []
    files = []
    def capture(obs, event, action):
        tape = f"turn-{len(files)+1:03d}.npz"
        np.savez_compressed(path/tape,rgb=obs["rgb"],ee=np.asarray(obs["ee"]),
                            commands=action,measured=np.asarray(poses).reshape(-1,2,8))
        poses.clear()
        files.append(tape)
        event["file"] = tape
        event["cameras"] = obs["cameras"]
        save(path/"progress.json",dict(**identity,turns=len(files),last=event))
    previous = os.environ.get("SIM_TWIN_TASK")
    os.environ["SIM_TWIN_TASK"] = name
    try:
        ep = worker.scene(index,seed,row,bank)
        try:
            ep.task.actor_pose = True
            reset_s = monotonic()-t0
            stats = play(ep,row["text"],ask,observe,single=settings["single"],
                         max_turns=settings["max_turns"],capture=capture,
                         record_step=lambda t: poses.append(read_ee(t).copy()))
            stats.update(identity,limit=ep.limit,reset_s=reset_s,settle=200)
        finally:
            worker.close(ep)
    finally:
        if previous is None:
            os.environ.pop("SIM_TWIN_TASK",None)
        else:
            os.environ["SIM_TWIN_TASK"] = previous
    stats["episode_s"] = monotonic()-t0
    save(result,stats)
    return stats


def run_panel(worker, ask, out, *, model, effort, single, max_turns, cases=None,
              observe=observe_rt2, read_ee=measured):
    """Caller supplies a verified worker, planner and explicit budget. One mode per output root."""
    tasks = read(PANEL)["tasks"]
    selected = {(e["task"],c[0]) for e in tasks for c in e["cases"]}
    require(len(selected)==240 and [e["task"] for e in tasks]==list(worker.tasks), "panel mismatch")
    if cases is not None:
        require(set(cases) <= selected and len(cases)>0, "case outside the frozen 5 x 48")
        selected = set(cases)
    require(max_turns>0 and model and effort, "model, effort and budget required")
    settings = dict(protocol="186-EE-v1",model=model,effort=effort,single=single,max_turns=max_turns)
    rows = []
    started = monotonic()
    for index, entry in enumerate(tasks):
        name = entry["task"]
        seeds = [c[0] for c in entry["cases"] if (name,c[0]) in selected]
        if not seeds:
            continue
        path = worker.D/"tasks"/name/"bank.json"
        check_bank(entry,path)
        bank = read(path)
        for seed in seeds:
            r = run_case(worker,index,bank,seed,out,ask,settings,observe=observe,read_ee=read_ee)
            rows.append({k:v for k,v in r.items() if k!="events"})
    totals = {k:sum(row[k] for row in rows) for k in ("success","turns","targets","planner_s","episode_s")}
    totals["stable_success"] = sum(r["success"] and r["stable"] for r in rows)
    summary = dict(n=len(rows),settings=settings,totals=totals,run_s=monotonic()-started,cases=rows)
    save(Path(out)/("panel.json" if len(rows)==240 else "subset.json"),summary)
    return summary
