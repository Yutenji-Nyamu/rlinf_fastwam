"""Rebuild phase/mark transitions from recorded poses. No new simulation or model calls."""
from collections import Counter
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"inference"))
from cabinet_slots import Drawer,advance_world,PULL_HAND_M,OPEN_TRAVEL_M

def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def review(folder,entry,requests=None):
    read=lambda n:json.loads((folder/n).read_bytes())
    init,result=read("initial.json"),read("result.json")
    chunks=lines(folder/"chunks.jsonl")
    arm=entry["episode_info"]["{a}"]
    variant=init.get("slot_scheduler","")
    router=Drawer(arm,variant=="cabinet-v1-slot3")
    origin=np.asarray(init["xyz"][1])
    offset=np.asarray(init["handle_relative"])
    with np.load(folder/"scorer.npz") as f:
        state=f["step_xyz_tcp_grip_qpos"]
    assert len(state)==result["steps"]==chunks[-1]["end"]
    starts={c["start"]:c for c in chunks}
    assert len(starts)==len(chunks)==result["calls"] and min(starts)==0
    route_counts=Counter()
    contact_failures=Counter()
    contacts=read("slot-events.json").get("contacts") if variant else None
    if contacts is not None:assert len(contacts)==len(state)
    for row in state:
        t=int(row[0])
        if t-1 in starts:
            call=starts[t-1]
            assert 1<=call["end"]-call["start"]<=50
            if variant:
                assert call["route"]==router.keys(),(init["seed"],t,call["route"],router.keys())
                if requests is not None:
                    assert requests[init["seed"],call["noise_seed"]]==call["route"]
                if router.marked:
                    pts=call["guidance"]["event_points"]
                    assert "Current instruction:" in call["instruction"]
                    if any(p.get("outside_image") for p in pts):contact_failures["cue_outside_image"]+=1
                route_counts[call["route"][0]]+=1
        tip,other,g,h=row[7:10],row[10:13],row[13],row[14]
        if arm=="right": tip,other,g,h=other,tip,h,g
        obj,dest=row[1:4],row[4:7]
        current=router.active
        # Offline anomaly diagnosis stays separate from the official success test.
        if current=="grasp" and g<=.5 and np.linalg.norm(tip-obj)>=.08:
            contact_failures["closed_away_from_object"]+=1
        if current=="open" and h<=.5 and np.linalg.norm(other-dest-offset)>=.075:
            contact_failures["closed_away_from_handle"]+=1
        if current=="open" and router.contact_y is not None and router.contact_y-other[1]>=PULL_HAND_M and origin[1]-dest[1]<OPEN_TRAVEL_M:
            contact_failures["pulled_without_drawer"]+=1
        change=advance_world(router,t,(obj,dest),origin,g,h,tip,other,offset,contacts[t-1] if contacts is not None else None)
        if variant and t<len(state):
            assert (t in starts)==(change or t-call["start"]==50),(init["seed"],t)
    if variant:assert router.events==read("slot-events.json")["events"]
    return dict(seed=init["seed"],success=result["native_success"],steps=len(state),route=dict(route_counts),
                phase=router.active,events=router.events,anomaly_steps=dict(contact_failures),
                drawer_cm=round(100*float(origin[1]-dest[1]),2))

def verify(root,bank):
    requests={(r["seed"],r["noise_seed"]):r.get("prompt_route") for f in root.glob("batches-g*.jsonl")
              for line in lines(f) for r in line["requests"]}
    cases=[review(root/f"seed-{s}",bank["by_seed"][str(s)],requests) for s in bank["seeds"]]
    waves=[json.loads(f.read_bytes())for f in sorted(root.glob("wave-*.json"))]
    dur=Counter()
    for wave in waves:dur[wave["card"]]+=wave["seconds"]
    planners=[json.loads(f.read_bytes())for f in root.glob("cpu-planner-*.json")]
    # Compare equal work too. A policy that times out more often executes more actions.
    actions=sum(c["steps"] for c in cases)
    seconds=max(dur.values(),default=0)
    report=dict(seeds=len(cases),won=sum(r["success"] for r in cases),
                actions=actions,actions_per_gpu_second=round(actions/sum(dur.values()),3) if sum(dur.values()) else None,
                paired_episodes_hour=round(len(cases)*3600/seconds,2) if seconds else None,
                planner_calls=sum(w["calls"] for w in planners),planner_fallbacks=sum(w["fallbacks"] for w in planners),
                matched_routes=sum(sum(c["route"].values())for c in cases),
                failed_at=Counter(c["phase"] for c in cases if not c["success"]),
                rejected_grips=Counter(k for c in cases for k in c["anomaly_steps"]),
                events=Counter(e["kind"]for c in cases for e in c["events"]),
                max_card_seconds=max(dur.values(),default=0),
                peak_mib=max((w["peak_mib"] for w in waves),default=0),
                wave_throughput_per_hour=[r["completed_per_hour"]for r in waves])
    (root/"drawer-phase-review.json").write_text(json.dumps(dict(summary=report,cases=cases),indent=2))
    return report
