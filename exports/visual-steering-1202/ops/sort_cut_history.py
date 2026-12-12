"""Audit actual cut points and suppressed replans, without inventing an alternate rollout."""
import json
import hashlib
from collections import Counter
from statistics import median
from pathlib import Path
import numpy as np
from size_privileged_slots import ReversiblePlacementSlots


def read(p):
    return json.loads(p.read_bytes())


def noise(seed,call):
    tag = f"blocks_ranking_size:{seed}:{call}"
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8],"big")%(2**63-1)


def audit(folder, seed, *, deferred=False, replay=True):
    path = folder/f"seed-{seed}"
    log = [json.loads(x) for x in (path/"chunks.jsonl").read_bytes().splitlines()]
    initial, result = read(path/"initial.json"), read(path/"result.json")
    assert result["steps"] == log[-1]["end"] and result["calls"] == len(log)
    assert bool(initial.get("switch_at_chunk_end", False)) == deferred
    events = read(path/"slot-events.json")["events"]
    changes = [e for e in events if e["kind"]=="route"]
    active = "small"
    pending = changes.copy()
    pos = 0
    gaps = []
    boundaries = set()
    for i,chunk in enumerate(log):
        assert chunk["noise_seed"] == noise(seed,i+1)
        assert chunk["start"] == pos and 0 < chunk["end"]-pos <= 50
        while pending and pending[0]["step"] <= pos:
            active = pending.pop(0)["active"]
        assert chunk["route"] == (["subtask_"+active,"task"] if active else ["task"])
        pos = chunk["end"]
        boundaries.add(pos)
        if i+1 < len(log):
            gap = 50-(pos-chunk["start"])
            if gap:
                assert not deferred and any(e["step"] == pos for e in changes)
                gaps.append((pos,gap))
    if deferred:
        assert len(log) == (pos+49)//50
    else:
        assert all(e["step"] in boundaries for e in changes)
    detail = dict(seed=seed,success=result["native_success"],calls=len(log),
                  length=pos,short=gaps,events=len(changes),revoked=any(e["kind"]=="revoked" for e in events))
    if not replay:
        return detail
    # Hold recorded physical states fixed. This only verifies scheduling, not the score.
    router = ReversiblePlacementSlots(np.array(initial["xyz"]))
    last = dict(left_gripper=initial["initial_qpos"][6],right_gripper=initial["initial_qpos"][13])
    with np.load(path/"scorer.npz") as f:
        trace = f["step_xyz_tcp_grip_qpos"]
    assert len(trace)==pos
    for i,row in enumerate(trace,1):
        state = dict(left_tcp_pose=row[10:13], right_tcp_pose=row[13:16],left_gripper=row[16],right_gripper=row[17])
        router.update(i,row[1:10].reshape(3,3),last,state)
        last=state
    assert router.events == events, (path,router.events,events)
    detail["first_cut"] = gaps[0][0] if gaps else None
    detail["uncut_calls_on_old_states"]=(pos+49)//50
    return detail


def previous(folder,seeds):
    items = [audit(folder,seed) for seed in seeds]
    misses = [r for r in items if not r["success"]]
    tail = [gap for r in items for t,gap in r["short"]]
    return dict(total=len(items),success=len(items)-len(misses),calls=sum(x["calls"]for x in items),
        old_steps=sum(x["length"] for x in items),
        calls_fixed_states=sum(x["uncut_calls_on_old_states"] for x in items),
        affected=sum(bool(r["short"]) for r in items),
        failed_without_cut=[x["seed"] for x in misses if not x["short"]],
        failed_with_cut=sum(bool(x["short"]) for x in misses),
        effective_cuts=len(tail),remaining_median=median(tail),remaining_total=sum(tail),
        episodes=items)


if __name__=="__main__":
    import size_experiment_queue as q
    bank=read(q.instruction_file("base"+q.EXPANDED_PROTOCOL))
    report={}
    for key in ("final","best","early"):
        src=q.EVALUATION/("slot2-privileged-"+key+q.EXPANDED_PROTOCOL)/"formal/A"
        rec=previous(src,bank["seeds"])
        report[key]=rec
        print(key,{k:v for k,v in rec.items() if k!="episodes"},flush=True)
    q.save(q.B/"public/sort-cut-history-1212.json",report)
