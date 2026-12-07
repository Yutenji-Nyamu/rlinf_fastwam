"""Paired native results and attribution from independently saved simulator measurements."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"inference"))
from size_stage_monitor import ARMS, NAMES, SizeStageMonitor


def read(path):
    return json.loads(path.read_bytes())


def pixel(camera, xyz):
    view = np.asarray(camera["extrinsic_cv"])[:3] @ np.r_[xyz, 1.]
    uvz = np.asarray(camera["intrinsic_K"]) @ view
    return uvz[:2]/uvz[2] if uvz[2]>0 else None


def native_observation(initial, trace, t):
    if not t:
        return (np.asarray(initial["xyz"]), {a:initial.get("tcp",{}).get(a) for a in ARMS},
                dict(left=initial["initial_qpos"][6],right=initial["initial_qpos"][13]))
    row = trace[t-1]
    if row[0]!=t:
        raise ValueError(f"Misaligned scorer row at {t}")
    return row[1:10].reshape(3,3), dict(left=row[10:13],right=row[13:16]), dict(left=row[16],right=row[17])


def diagnose(scene):
    initial, result = read(scene/"initial.json"), read(scene/"result.json")
    trace = np.load(scene/"scorer.npz")["step_xyz_tcp_grip_qpos"]
    observer = SizeStageMonitor()
    camera = initial["camera"]
    events, oracle = [], []
    for s in (scene/"monitor.jsonl").read_text().splitlines():
        e = json.loads(s)
        t = e["step"]
        xyz, tcp, grip = native_observation(initial,trace,t)
        true_blocks = {n:dict(world_xyz=p.tolist(), uv=pixel(camera,p)) for n,p in zip(NAMES,xyz)}
        o = observer.observe(t,true_blocks,grip,tcp,e.get("command"),
                             terminal=t==result["steps"],closures=e.get("closures",[]))
        if o["trigger"]:
            oracle.append([t,o["reason"]])
        if e["monitor"]["trigger"]:
            events.append([t,e["monitor"]["reason"]])
    actions = read(scene/"interventions.json") if (scene/"interventions.json").exists() else []
    corrections = []
    for i, action in enumerate(actions):
        if not action["delivered"]:
            continue
        t = action["step"]
        end = actions[i+1]["step"] if i+1<len(actions) else len(trace)
        xyz,_,_ = native_observation(initial,trace,t)
        arm, obj = action["direct"]["arm"], action["direct"]["object"]
        source = next((p["uv"] for p in action["delivered"]["event_points"] if p["kind"]=="source"),None)
        centres = [pixel(camera,p) for p in xyz]
        distances = {n:round(float(np.linalg.norm(p-source)),1) for n,p in zip(NAMES,centres)
                     if p is not None and source is not None}
        # A nearest centre is a geometric diagnostic. RGB preserves occlusion and object boundaries for review.
        actual = None
        arm_slice, index = (slice(10,13),16) if arm=="left" else (slice(13,16),17)
        for row in trace[t:end]:
            current = row[1:10].reshape(3,3)
            distances3 = np.linalg.norm(current-row[arm_slice],axis=1)
            held = [n for n in range(3) if row[index]<=.5 and current[n,2]-xyz[n,2]>.025 and distances3[n]<.075]
            if len(held)==1:
                actual = NAMES[held[0]]
                break
        corrections.append(dict(step=t, arm=arm, commanded=obj, source_uv=source, centre_distances_px=distances,
                                observed_lift=actual))
    # Match each alarm to at most one same-cause oracle alarm. Report unmatched alarm windows explicitly.
    remaining = oracle.copy()
    matched = 0
    for step,reason in events:
        eligible = [v for v in remaining if v[1]==reason and abs(v[0]-step)<=75]
        if eligible:
            remaining.remove(min(eligible,key=lambda v:abs(v[0]-step)))
            matched+=1
    return dict(seed=result["seed"], visual_alarms=events, privileged_alarms=oracle, matched_within_75_steps=matched,
                unmatched_visual=len(events)-matched, unmatched_privileged=len(remaining), corrections=corrections)


def paired(formal, seeds):
    counts, totals = Counter(), Counter()
    rows = []
    for seed in seeds:
        a, b = [formal/c/f"seed-{seed}" for c in ("A","B")]
        ai,bi = read(a/"initial.json"),read(b/"initial.json")
        for k in ("goal","checkpoint","seed","horizon","limit","denoising_steps"):
            if ai[k]!=bi[k]:
                raise ValueError(f"Unpaired {k} for seed {seed}")
        for k in ("initial_qpos","xyz"):
            if not np.allclose(ai[k],bi[k],atol=1e-6,rtol=0):
                raise ValueError(f"Initial {k} differs for seed {seed}")
        for k in ("intrinsic_K","extrinsic_cv"):
            if not np.allclose(ai["camera"][k],bi["camera"][k],atol=1e-6,rtol=0):
                raise ValueError(f"Camera {k} differs for seed {seed}")
        with Image.open(a/"initial.png") as im_a, Image.open(b/"initial.png") as im_b:
            rgb_mae = float(np.abs(np.asarray(im_a,dtype=np.int16)-np.asarray(im_b,dtype=np.int16)).mean())
        ar,br = read(a/"result.json"),read(b/"result.json")
        if (ar["condition"], br["condition"]) != ("A", "B") or any(r["seed"] != seed for r in (ar, br)):
            raise ValueError(f"Results do not identify A/B and seed {seed}")
        outcome = {(True,True):"both",(False,False):"neither",(True,False):"A_only",(False,True):"B_only"}[
            ar["native_success"],br["native_success"]]
        counts[outcome]+=1
        row = diagnose(b)
        for k in ("matched_within_75_steps","unmatched_visual","unmatched_privileged"):
            totals[k]+=row[k]
        rows.append(dict(outcome=outcome,initial_head_rgb_mae=rgb_mae,A=ar,B=br,diagnosis=row))
    return dict(n=len(rows), paired_counts={k:counts[k] for k in ("both","A_only","B_only","neither")},
                difference=(counts["B_only"]-counts["A_only"])/len(rows), alarms=dict(totals),scenes=rows)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("seeds",type=Path)
    a=parser.parse_args()
    result=paired(a.root,read(a.seeds)["seeds"])
    tmp=a.root/"paired.partial"
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(a.root/"paired.json")
    from size_queue_handoff import yield_after_pair
    if yield_after_pair(a.root):
        # The waiting owner resumes from this committed pair, before any new GPU allocation.
        raise SystemExit(75)
