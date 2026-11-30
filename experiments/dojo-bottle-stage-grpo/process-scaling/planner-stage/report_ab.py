"""Summarize paired runs on CPU using the per-rank receipts, without combining GPU times."""
import json
import math
from pathlib import Path
import statistics as st
from ab_runner import read

def mean(xs):
    return round(st.mean(xs),5) if xs else None
def describe(xs):
    xs=sorted(xs)
    if not xs:return {}
    return dict(n=len(xs),mean=mean(xs),median=round(st.median(xs),6),max=round(xs[-1],6))
def view(root,g,v):
    d=root/f"g{g}-{v}"
    w=d/"worker"
    if not (w/"result.json").is_file():return None
    r=read(w/"result.json")
    shards=sorted(d.glob("worker-eval-p*"))
    switches=[read(s/"switches.json") for s in shards]
    active=read(w/"active-shards.json")
    start=read(w/"case.json")["start"]
    native=dict(start_s=active["time"]-start,build_s=max(s["build_seconds"] for s in switches),
        reset_s=r["reset_s"], act_s=r["act_s"], wall_s=r["wall_s"],
        common_s=sum(r["chunks"][1:4]),native_rollout_s=r["timing"].get("rollout_seconds"),
        operations=r["timing"].get("timed_operations",{}), extensions=switches[0]["extensions"],
        planner_counts=[s["planner_count"] for s in switches],
        planning_s=[round(sum(s["planner_seconds"]),3) for s in switches],
        scene_events=read(shards[0]/"scene-events.json") if (shards[0]/"scene-events.json").exists() else {})
    for name in ("stability-cost","gripper-reads"):
        f=shards[0]/(name+".json")
        if f.exists():native[name]=read(f)
    replay_slots=set(r["fixed"])
    native["replay_shards"]=[]
    for idx,s in enumerate(shards):
        if 8*idx not in replay_slots:continue
        times=json.loads((s/"timing.jsonl").read_text().splitlines()[-1])
        rows=r["rows"][8*idx:8*idx+8]
        native["replay_shards"].append(dict(index=idx,actions=sum(x["actions"] for x in rows),
             max_steps=max(x["actions"] for x in rows),action_s=times.get("action_seconds"),
             render_s=times.get("observation_seconds"),physics_and_control=times.get("timed_operations",{})))
    return d,r,native
def pose_delta(base,d,ref,rows):
    dpos=[]; angles=[]
    for q in (0,1,3,6,10):
        keys=[s["lane"] for s in rows if s["q"]==q]
        for p in range(4):
            idx=[k%8 for k in keys if k//8==p]
            a=base/f"worker-eval-p{p}"/f"poses-{q}.json"
            b=d/f"worker-eval-p{p}"/f"poses-{q}.json"
            if not idx or not a.is_file() or not b.is_file():continue
            la,lb=read(a),read(b)
            for i in idx:
                for x,y in zip(la[i][:4],lb[i][:4]):
                    dpos.append(1000*math.dist(x[:3],y[:3]))
                    norms=math.sqrt(sum(t*t for t in x[3:])*sum(t*t for t in y[3:]))
                    if norms:angles.append(math.degrees(2*math.acos(min(1,abs(sum(a*b for a,b in zip(x[3:],y[3:]))/norms)))))
    return dpos,angles
def collect(root):
    output={}
    for variant in ("base","repeat","planner-off","tree-off"):
        full=[];fixed=[];native={};observ=[];positions=[];orient=[];evidence={}
        for g in (5,6):
            base=view(root,g,"base")
            trial=view(root,g,variant)
            if not base or not trial:continue
            bd,br,bm=base
            d,r,m=trial
            native[str(g)]=m
            f=set(r["fixed"])
            if r["digests"]!=br["digests"]: raise RuntimeError("layout digest mismatch")
            for i,(b,x) in enumerate(zip(br["rows"],r["rows"])):
                assert x["layout"]==b["layout"] and r["layouts"][i]==br["layouts"][i]
                (fixed if i in f else full).append((b,x))
            observ.extend(r["diffs"])
            ds,ang=pose_delta(bd,d,br,r["diffs"])
            positions+=ds;orient+=ang
        if not native:continue
        def pairs(samples):
            if not samples:return {}
            return dict(n=len(samples),base_success=sum(bool(b["success"]) for b,x in samples),success=sum(bool(x["success"]) for b,x in samples),
                        gain=sum(not b["success"] and bool(x["success"]) for b,x in samples),
                        loss=sum(bool(b["success"]) and not x["success"] for b,x in samples),
                        identical_end=sum(x["actions"]==b["actions"] and x["success"]==b["success"] for b,x in samples),
                        identical_stages=sum(x==b for b,x in samples),
                        bottles=mean([r["bottles"] for b,r in samples if isinstance(r.get("bottles"),(int,float))]),
                        avg_actions=mean([x["actions"] for b,x in samples]))
        for tag,tests in (("first",[r for r in observ if r["q"]==0]),("all",observ)):
            evidence[tag]={k:describe([r[k] for r in tests]) for k in ("arm_deg","image_arm_deg","jaw","state")}
            evidence[tag]["rgb"]=[describe([r["rgb"][c] for r in tests]) for c in range(3)]
        output[variant]=dict(gpu=native,closed_loop=pairs(full),fixed_replay=pairs(fixed),direct=evidence,
                             bottle_mm=describe(positions),bottle_deg=describe(orient))
    return output

