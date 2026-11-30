"""Reconstruct actual stages and wall time from completed SZ1 rollout and learner receipts."""
import argparse
from collections import Counter
from math import comb
from pathlib import Path
import json
import random
import statistics as st

def read(p): return json.loads(p.read_bytes())
def mean(xs): return float(f"{st.mean(xs):.7g}") if xs else None
def median(xs): return round(st.median(xs),4) if xs else None

def funnel(rows):
    at=[sum(x["bottles"]>=i for x in rows) for i in range(1,5)]
    success=sum(x["success"] for x in rows)
    threes=[x for x in rows if x["bottles"]>=3]
    return dict(n=len(rows),success=success,bottles=mean(x["bottles"] for x in rows),at=at,
                failed_after_three=at[2]-success,four_no_home=at[3]-success,
                remaining_failed_median=median([700-x["first_bottle_steps"][2] for x in threes if not x["success"]]),
                time_after_third=[dict(range=[lo,hi],n=len(items),won=sum(x["success"] for x in items)) for lo,hi in ((0,99),(100,249),(250,700))
                    for items in [[x for x in threes if lo<=700-x["first_bottle_steps"][2]<=hi]]])

def group_stats(group):
    assert len(group)==8 and len({r["layout"] for r in group})==1
    stages=Counter();eligible=[];won=[];active=[]
    per=[Counter(min(3,sum(0<t<=start for t in x["first_bottle_steps"][:3])) for start in range(0,x["actions"],50)) for x in group]
    for k in range(4):
        indices=[i for i,counts in enumerate(per) if counts[k]]
        w=sum((group[i]["bottles"]>=k+1) if k<3 else group[i]["success"] for i in indices)
        count=sum(counts[k] for counts in per)
        stages[k]=count
        eligible.append(len(indices));won.append(int(w));active.append(count if 0<w<len(indices) else 0)
    return dict(layout=group[0]["layout"],win=sum(r["success"] for r in group),eligible=eligible,won=won,
                chunks=[stages[i] for i in range(4)],active=active,mixed=[int(0<w<n) for w,n in zip(won,eligible)])

def paired(base,now):
    a={x["layout"]:x["success"] for x in base};b={x["layout"]:x["success"] for x in now};assert a.keys()==b.keys()
    deltas=[int(b[i])-int(a[i]) for i in sorted(a)]
    up,down=deltas.count(1),deltas.count(-1);n=up+down
    p=min(1,2*sum(comb(n,k) for k in range(min(up,down)+1))/2**n)
    rng=random.Random(2468); boot=sorted(sum(rng.choices(deltas,k=len(deltas)))/len(deltas) for _ in range(7000))
    return dict(gain=up,loss=down,mcnemar_exact=round(p,4),paired_boot95=[boot[175],boot[-176]])

def moments(tb,tags,keys):return {tag:mean([tb[tag][str(i)][0] for i in keys if str(i) in tb.get(tag,{})]) for tag in tags}

def run(src,hist):
    d=read(src);cards=list(d["cards"].values());tb=d["tb"]; out={"checkpoint":d["checkpoint"],"eval":[],"rounds":[]}
    eval_rows={}
    for e in d["evals"]:
        rows=[]
        for c in cards:
            ww=[w for w in c["waves"] if w["mode"]=="eval" and 0<=e["time"]-w["time"]<420]
            assert len(ww)==1
            rows+=ww[0]["rows"]
        assert len({x["layout"] for x in rows})==32 and len(rows)==32
        info=funnel(rows); expected=e.get("successes",round(32*e["metrics"].get("eval/success_once",0)))
        assert info["success"]==expected
        eval_rows[e["round"]]=rows
        out["eval"].append(dict(round=e["round"],**info,standard25=sum(x["success"] for x in sorted(rows,key=lambda x:x["layout"])[:25]),paired=paired(eval_rows[0],rows)))
    per_round={}; group_rounds={}; cost={}
    for k,(wall,end) in sorted(tb["time/step"].items(),key=lambda x:int(x[0])):
        if k not in tb["env/success_once"]:continue
        round_id=int(k)+1
        waves=[[w for w in c["waves"] if w["mode"]=="train" and end-wall-2<=w["time"]<=end+2] for c in cards]
        if any(len(v)!=2 for v in waves):continue
        groups=[];rows=[]
        for pair in zip(*waves):
            for w in pair:
                for i in range(0,32,8):groups.append(group_stats(w["rows"][i:i+8]))
                rows.extend(w["rows"])
        assert len(rows)==128 and sum(t["success"] for t in rows)==round(tb["env/success_once"][k][0]*128)
        group_rounds[round_id]=groups;per_round[round_id]=rows
        parts=Counter(); durations=[[t for t in c["times"] if t["mode"]=="train" and end-wall-2<=t["time"]<=end+2] for c in cards]
        if all(len(ds)==2 for ds in durations):
            for pair in zip(*durations):
                w=max(pair,key=lambda z:z["time"])
                o=w["timed_operations"]
                parts.update(dict(physics=o.get("physics_step",o["physics"]), reset=w["reset_wall_s"],boot=w["seconds_with_startup"]-w["rollout_seconds"]-w["reset_wall_s"],
                                judge=o["reward"],state_io=o["physics"]-o.get("physics_step",o["physics"]),control=w["action_seconds"]-o["physics"]-o["reward"],render=o.get("render",0)))
            for label,tag in (("update","time/actor_training"),("inference","time/rollout/predict")):parts[label]=tb[tag][k][0]
            cost[round_id]=dict(parts)
        out["rounds"].append(dict(round=round_id,**funnel(rows),mixed=[sum(g["mixed"][i] for g in groups) for i in range(4)],
               layouts=len({g["layout"] for g in groups}),all_chunks=sum(sum(g["chunks"]) for g in groups),active_chunks=sum(sum(g["active"]) for g in groups),
               sample_s=tb["time/generate_rollouts"][k][0],wall_s=wall))
    nums=list(per_round);last=[n for n in nums if n>=63 and not str(n-1) in tb["time/env/evaluate"]]
    out["current_cost"]={"rounds":last,"parts_s":{k:mean([cost[n][k] for n in last if n in cost]) for k in cost[last[-1]]},
        "mean_wall_s":mean([tb["time/step"][str(n-1)][0] for n in last]),"sample_s":mean([tb["time/generate_rollouts"][str(n-1)][0] for n in last])}
    out["train_scalar"]=[{"round":int(k)+1,"won":round(v[0]*128)} for k,v in sorted(tb["env/success_once"].items(),key=lambda x:int(x[0]))]
    out["missing_success_rounds"]=[i for i in range(1,d["checkpoint"][-1]["step"]+1) if i not in nums]
    out["periods"]={}
    for name,ns in (("early",nums[:10]),("late",nums[-10:]),("all",nums)):
        gs=sum((group_rounds[n] for n in ns),[]); rows=sum((per_round[n] for n in ns),[])
        total_chunks=[sum(g["chunks"][k] for g in gs) for k in range(4)]
        signal_chunks=[sum(g["active"][k] for g in gs) for k in range(4)]
        rnd_mixed=[sum(g["mixed"][3] for g in group_rounds[n]) for n in ns]
        half_diffs=[abs(sum(g["win"] for g in group_rounds[n][:8])-sum(g["win"] for g in group_rounds[n][8:]))/64 for n in ns]
        out["periods"][name]=dict(rounds=ns, **funnel(rows),groups=len(gs),distinct_train_layouts=len({g["layout"] for g in gs}),
            mixed=[sum(g["mixed"][k] for g in gs) for k in range(4)],signal_chunks=signal_chunks,chunks=total_chunks,
            final_groups_per_round=[min(rnd_mixed),median(rnd_mixed),max(rnd_mixed)],avg_abs_wave_rate_gap=mean(half_diffs),
            optim=moments(tb,("train/actor/approx_kl","train/actor/clip_fraction","train/actor/grad_norm","train/actor/ratio_abs","train/actor/lr"),[n-1 for n in ns]))
    a=read(hist/"bottles-review-1127/diagnosis.json")
    b=read(hist/"dojo-diagnosis-1129/quality.json")
    rt=read(hist.parent/"dojo-grpo-diagnosis-1124/evidence.json")
    out["history"]={"terminal":{str(k):v for k,v in a["old"]["by_round"].items()},"terminal_frozen_repeats":a["old"]["original_wins"],
           "quarter":{k:[v["won"],v["avg"]] for k,v in a["evals"].items()},
           "official_whole":{k:[v["won"],v["bottles"]] for k,v in b["eval"].items()}}
    for label in ("rt128","rt256"):
        z=rt["metrics"][label]; contract=json.loads(rt["files"][label+"/runtime/contract.json"])
        config=rt["files"][label+"/runtime/resolved.yaml"]
        task=next(line.split(":",1)[1].strip() for line in config.splitlines() if line.strip().startswith("task_name:"))
        out["history"][label]={"task":task, "eval":{str(int(k)+1):round(v[0]*32) for k,v in z["eval/success_once"].items()},
            "optim10_60":moments(z,("train/actor/approx_kl","train/actor/clip_fraction","train/actor/grad_norm","train/actor/lr"),list(range(9,60)))}
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("history",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();data=run(args.source,args.history);args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Measured",len(data["rounds"]),"complete rounds and",len(data["eval"]),"evaluations.")
