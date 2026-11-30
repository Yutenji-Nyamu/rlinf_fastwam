"""Reduce matched reset timings and rollouts; parallel workers contribute wall time once."""
import json
from pathlib import Path
from statistics import mean, median
import sys

def read(path):
    return json.loads(path.read_bytes())

def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8")

def describe(values):
    return dict(n=len(values),median=median(values),mean=mean(values),max=max(values))

def cycle(timing, start, end):
    waves = {g:[w for w in per["waves"] if start < w["time"] < end] for g,per in timing["tail"].items()}
    episodes = {g:[e for e in per["episodes"] if e["mode"]=="train" and start < e["time"] < end] for g,per in timing["tail"].items()}
    if any(len(w)!=2 for w in waves.values()) or any(len(e)!=2 for e in episodes.values()):
        return None
    critical=[max(pair,key=lambda w:w["time"]) for pair in zip(*waves.values())]
    ops=[w["timed_operations"] for w in critical]
    first = min(w["time"]-w["seconds_with_startup"] for ws in waves.values() for w in ws)
    return dict(wall_from_first_sim_s=end-first, first_sim=first, marker=end, 
                reset_s=sum(w["reset_wall_s"] for w in critical),physics_s=sum(o["physics"] for o in ops),
                control_s=sum(w["action_seconds"]-o["physics"]-o["reward"] for w,o in zip(critical,ops)),
                judge_s=sum(o["reward"] for o in ops),render_s=sum(o["render"] for o in ops),
                boot_s=sum(w["seconds_with_startup"]-w["reset_wall_s"]-w["rollout_seconds"] for w in critical),
                successes=sum(e["success"] for es in episodes.values() for e in es),
                episodes=sum(e["n"] for es in episodes.values() for e in es),
                actions=sum(e["steps"] for es in episodes.values() for e in es),
                per_gpu_waves={g:[dict(ended=w["time"],started=w["time"]-w["seconds_with_startup"],
                                       reset_s=w["reset_wall_s"],action_s=w["action_seconds"],timed_operations=w["timed_operations"]) for w in ws] for g,ws in waves.items()})

def report(root):
    out=root/"public"
    out.mkdir(exist_ok=True)
    m=read(root/"measure.json")
    modes=("repeat","fast10")
    if not all(all((f"g{g}-{mode}" in m["episodes"]) for g in (5,6)) for mode in modes):
        return {"cases":m["status"]["cases"],"errors":m["status"]["errors"]}
    pairs={}
    for mode in modes:
        groups=[v for k,v in m["shards"].items() if "-"+mode+"/" in k]
        if len(groups)!=8:
            raise ValueError(f"Missing native timings for {mode}")
        expected = 40 if mode=="repeat" else 10
        assert all(v["gate_steps"]==300 and v["camera_steps"]==200 and len(v["warmup_captures"])==expected and
                   v["warmup_reads"]==expected and len(v["policy_first_capture_s"])>=1 for v in groups)
        per_card=m["results"][mode]["gpu"]
        pairs[mode]=dict(resets={g:v["reset_s"] for g,v in per_card.items()},
                         t300_s=describe([v["stability_s"] for v in groups]),
                         last100_s=describe([v["last100_s"] for v in groups]),
                         strict_additional_s=describe([v["extra_strict_s"] for v in groups]),
                         sync_s=describe([sum(t for _,t in v["warmup_captures"]) for v in groups]),
                         warmup_read_s=describe([v["warmup_read_s"] for v in groups]),
                         first_fresh_s=describe([sum(v["policy_first_capture_s"]) for v in groups]),
                         shards=len(groups),camera_snapshots=expected,
                         final_fresh_count=[len(v["policy_first_capture_s"]) for v in groups],
                         first_vs_archive=m["results"][mode]["direct"]["first"],
                         fixed_vs_archive=m["results"][mode]["fixed_replay"],closed_vs_archive=m["results"][mode]["closed_loop"],
                         fixed_bottle_mm_vs_archive=m["results"][mode]["bottle_mm"])
    paired={}
    for kind in ("fixed","closed"):
        rows=[]
        for gpu in (5,6):
            slow=m["episodes"][f"g{gpu}-repeat"];fast=m["episodes"][f"g{gpu}-fast10"]
            assert slow["layouts"]==fast["layouts"] and slow["fixed"]==fast["fixed"]
            for i,(a,b) in enumerate(zip(slow["rows"],fast["rows"])):
                if (i in slow["fixed"]) == (kind=="fixed"):
                    rows.append([a,b])
        paired[kind]=dict(n=len(rows),original=sum(a["success"] for a,b in rows),fast=sum(b["success"] for a,b in rows),
                          original_bottles=mean(a["bottles"] for a,b in rows),fast_bottles=mean(b["bottles"] for a,b in rows),
                          identical_all_stages=sum(a==b for a,b in rows),
                          gained=sum(b["success"] and not a["success"] for a,b in rows),lost=sum(a["success"] and not b["success"] for a,b in rows))
    current=list(m["fresh_pair"].values())
    assert len(current)==2
    inputs=dict(arms_deg=describe([x for v in current for x in v["arm_deg"]]),jaws=describe([x for v in current for x in v["jaw"]]),
                state_max=max(v["state_max"] for v in current),rgb_mae=[describe([x for v in current for x in v["rgb"][i]]) for i in range(3)])
    for mode in modes:
        camera_stds=[s for k,row in m["cameras"].items() if k.endswith(mode) for triplet in row["std"] for s in triplet]
        pairs[mode]["first_views"]=len(camera_stds)
        pairs[mode]["min_image_std"]=min(camera_stds)
    output=dict(variants=pairs,current_pair=paired,first_inputs=inputs,study_step=m["status"]["ready"]["step"])
    save(out/"comparison.json",output)
    save(out/"shard-timings.json",m["shards"]);save(out/"paired-episodes.json",m["episodes"])
    save(out/"first-cameras.json",dict(all_lanes=m["cameras"],current_pair=m["fresh_pair"]))
    save(out/"physics-profile.json",m["physics"])
    return output

if __name__=="__main__":
    here=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    if (here/"measure.json").is_file():
        results=report(here)
    else:
        # Recheck the headline counts using only the published paired episodes.
        results=read(here/"comparison.json")
        ep=read(here/"paired-episodes.json")
        for kind,stats in results["current_pair"].items():
            pairs=[]
            for gpu in (5,6):
                b=ep[f"g{gpu}-repeat"];v=ep[f"g{gpu}-fast10"]
                pairs.extend((x,y) for i,(x,y) in enumerate(zip(b["rows"],v["rows"])) if (i in b["fixed"])==(kind=="fixed"))
            assert sum(x["success"] for x,y in pairs)==stats["original"]
            assert sum(y["success"] for x,y in pairs)==stats["fast"] and sum(x==y for x,y in pairs)==stats["identical_all_stages"]
        if (here/"rounds.json").exists():
            production=read(here/"rounds.json")
            for rounding in (production["baseline"],production["fast"]):
                card_waves=list(rounding["per_gpu_waves"].values())
                assert list(map(len,card_waves))==[2,2] and rounding["episodes"]==128
                critical=[max(pair,key=lambda w:w["ended"]) for pair in zip(*card_waves)]
                assert abs(sum(w["reset_s"] for w in critical)-rounding["reset_s"])<1e-6
                assert abs(rounding["marker"]-min(w["started"] for ws in card_waves for w in ws)-rounding["wall_from_first_sim_s"])<1e-6
    print(json.dumps(results.get("current_pair",results), ensure_ascii=False)[:1500])
