"""Recompute production and reset comparisons from the lightweight receipts."""
import json
import sys
from pathlib import Path
from statistics import mean,median

def read(path):
    return json.loads(path.read_bytes())
def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8")
def round58(timing,start,end):
    waves=[w["waves"] for w in timing["tail"].values()]
    epochs=[[w for w in card if start<w["time"]<end] for card in waves]
    if [len(x) for x in epochs]!=[2,2]:
        raise ValueError("Expected two complete 32-lane waves on each card")
    critical=[max(pair,key=lambda w:w["time"]) for pair in zip(*epochs)]
    def boot(w):return w["seconds_with_startup"]-w["reset_wall_s"]-w["rollout_seconds"]
    parts=dict(physics=sum(w["timed_operations"]["physics"] for w in critical),
               solver_and_fetch=sum(w["timed_operations"]["physics_step"] for w in critical),
               boot=sum(boot(w) for w in critical),reset=sum(w["reset_wall_s"] for w in critical),
               control=sum(w["action_seconds"]-w["timed_operations"]["physics"]-w["timed_operations"]["reward"] for w in critical),
               judge=sum(w["timed_operations"]["reward"] for w in critical),
               render=sum(w["timed_operations"]["render"] for w in critical))
    eps=[v for card in timing["tail"].values() for v in card["episodes"] if v["mode"]=="train" and start<v["time"]<end]
    assert len(eps)==4 and sum(v["n"] for v in eps)==128
    return dict(epoch=58,s=end-start,clock="between completed checkpoint markers",success=sum(v["success"] for v in eps),actions=sum(v["steps"] for v in eps),
                parts_s=parts,boot_s_by_gpu=[[boot(w) for w in route] for route in epochs],checkpoint_times=[start,end],
                critical_waves=[{k:v for k,v in w.items() if k!="timed_operations"}|{"operations":w["timed_operations"]} for w in critical])

def resumed_training(timing, study, completed):
    """Keep the experimental interruption out of the normal training clock."""
    released = study.get("released")
    if not released or 59 not in completed:
        return None
    start, end = released["time"], completed[59]
    after = {
        gpu: [r for r in log["episodes"] if r["mode"] == "train" and start < r["time"] < end]
        for gpu, log in timing["tail"].items()
    }
    if any(len(waves) != 2 for waves in after.values()):
        return None
    episodes = sum(r["n"] for waves in after.values() for r in waves)
    assert episodes == 128
    waves_by_card = [[w for w in log["waves"] if start < w["time"] < end] for log in timing["tail"].values()]
    assert all(len(waves) == 2 for waves in waves_by_card)
    critical = [max(pair, key=lambda w: w["time"]) for pair in zip(*waves_by_card)]
    boot = [w["seconds_with_startup"] - w["reset_wall_s"] - w["rollout_seconds"] for w in critical]
    first = min(w["time"] - w["seconds_with_startup"] for waves in waves_by_card for w in waves)
    return dict(checkpoint_before=58, checkpoint_after=59, released_at=start,
                completed_at=end, episodes=episodes,
                successes=sum(r["success"] for waves in after.values() for r in waves),
                native_waves=after, waves_boot_seconds=boot,
                first_sim_start_to_checkpoint_seconds=end-first, recent_independent_eval=timing["eval"])

def compile_results(here):
    out=here/"public"
    out.mkdir(exist_ok=True)
    t=read(here/"timing.json")
    markers={r["step"]:r["time"] for r in t["checkpoint"]}
    start=markers.get(57,read(here/"arm.json")["formal_time"])
    if 58 in markers:end=markers[58]
    elif (out/"round58.json").exists():end=read(out/"round58.json")["checkpoint_times"][1]
    else:raise ValueError("Missing complete checkpoint 58 marker")
    if not (out/"round58.json").exists():save(out/"round58.json",round58(t,start,end))
    historic=[r for r in t["rounds"] if r["epoch"]>=49]
    save(out/"rounds.json",dict(ordinary_and_eval=historic,eval=t["eval"],reset_history=t["reset_counts"],past_native=t.get("past_native",[])))
    m=read(here/"measure.json")
    recovery = resumed_training(t, m["status"], markers)
    if recovery:
        save(out/"recovery.json", recovery)
    if not m["results"]:
        return dict(round58=read(out/"round58.json"),waiting=True)
    res=m["results"]
    compact={}
    for mode,r in res.items():
        cfg={}
        for g,a in r["gpu"].items():
            shards=[v for k,v in m["reset"].items() if k.startswith("g"+g+"-"+mode+"/")]
            slow=max(shards,key=lambda row:row["wall_s"])
            cfg[g]=dict(whole_reset_s=a["reset_s"],start_s=a["start_s"],parts_s=slow["seconds"],
                        calls=slow["calls"],read_pairs=[s["read_pair"] for s in shards if "read_pair" in s],
                        unstable=sum(len(s["unstable"]) for s in shards))
        compact[mode]=dict(per_gpu=cfg,closed=r["closed_loop"],fixed=r["fixed_replay"],direct=r["direct"],bottle_mm=r["bottle_mm"],bottle_deg=r["bottle_deg"])
    save(out/"comparison.json",compact)
    if m.get("pose_by_query"):save(out/"pose-by-query.json",m["pose_by_query"])
    save(out/"reset-parts.json",m["reset"])
    save(out/"paired-episodes.json",m["episodes"])
    if m.get("gripper"):save(out/"gripper-shadow.json",m["gripper"])
    admission=dict(rejections=m.get("rejections",{}),completed={k:v["done"] for k,v in m["status"]["cases"].items()},
                   layouts={k:dict(requested=v.get("requested"),actual=v.get("actual")) for k,v in m.get("audits",{}).items()})
    save(out/"admission.json",admission)
    return compact

if __name__=="__main__":
    here=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    if (here/"timing.json").is_file():outcome=compile_results(here)
    else:
        outcome=read(here/"comparison.json")
        episodes=read(here/"paired-episodes.json")
        for variant,r in outcome.items():
            fixed=[];closed=[]
            for gpu in ("5","6"):
                v=episodes.get("g"+gpu+"-"+variant)
                if not v:continue
                base=episodes["g"+gpu+"-base"]
                assert v["layouts"]==base["layouts"]
                for i,(before,after) in enumerate(zip(base["rows"],v["rows"])):
                    (fixed if i in v["fixed"] else closed).append((before,after))
            assert sum(x==y for x,y in fixed)==r["fixed"]["identical_stages"]
            assert sum(y["success"] for _,y in closed)==r["closed"]["success"]
    print(json.dumps({k:(v["closed"] if "closed" in v else v) for k,v in outcome.items() if isinstance(v,dict)},ensure_ascii=False)[:2300])
