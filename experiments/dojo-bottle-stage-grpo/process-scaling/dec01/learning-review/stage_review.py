"""Diagnose a Dojo run from native per-episode logs, using completed-round wave receipts."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


FORMAL = Path.home() / "deployment-20261130/bottle-stage256-56"
GPUS = (5, 6)


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines() if row.endswith(b"}")] if path.is_file() else []


def distribution(rows):
    reached = [sum(r["bottles"] >= i for r in rows) for i in range(1,5)]
    success = sum(r["success"] for r in rows)
    remaining = [(700-r["first_bottle_steps"][2],r["success"]) for r in rows if r["bottles"]>=3]
    return dict(n=len(rows), reached=reached, success=success, mean_bottles=round(sum(reached)/len(rows),3),
                median_step_at_milestone=[median(steps) if steps else None for steps in
                    ([r["first_bottle_steps"][k] for r in rows if r["first_bottle_steps"][k]>0] for k in range(4))],
                finish_by_remaining_after_third=[[sum(ok for t,ok in remaining if lo<=t<=hi),
                    sum(lo<=t<=hi for t,_ in remaining)] for lo,hi in ((0,99),(100,249),(250,700))])


def reached(row):
    # Distinguish a fourth bottle from the official final return-to-home requirement.
    return row["bottles"] + int(row["success"])


def compare(original, current):
    if set(original)!=set(current) or len(original)!=32:
        raise ValueError("Independent evaluation layouts differ")
    wins=[]; losses=[]
    for layout,a in original.items():
        b=current[layout]
        if a["success"]!=b["success"]:
            (wins if b["success"] else losses).append([layout,a["bottles"],b["bottles"]])
    m=len(wins)+len(losses)
    third_deltas=[current[i]["first_bottle_steps"][2]-row["first_bottle_steps"][2] for i,row in original.items()
                  if row["bottles"]>=3 and current[i]["bottles"]>=3]
    return dict(gains=sorted(wins),losses=sorted(losses),
                third_step_delta_in_both=dict(layouts=len(third_deltas),median=median(third_deltas) if third_deltas else None,
                                              earlier=sum(d<0 for d in third_deltas),same=third_deltas.count(0),
                                              later=sum(d>0 for d in third_deltas)),
                changes_by_milestone=[[sum(reached(a)<k<=reached(current[i]) for i,a in original.items()),
                                       sum(reached(current[i])<k<=reached(a) for i,a in original.items())]
                                      for k in range(1,6)],
                mcnemar_exact=round(min(1.0,2*sum(math.comb(m,j) for j in range(min(len(wins),len(losses))+1))/2**m),4))


def stage_signal(group, totals):
    # Matches stage_advantages: a whole 50-step chunk learns the stage at its start.
    counts=[Counter(min(3,sum(0<t<=start for t in r["first_bottle_steps"][:3])) for start in range(0,r["actions"],50)) for r in group]
    for stage, out in enumerate(totals):
        eligible=[(r,c[stage]) for r,c in zip(group,counts) if c[stage]]
        all_eight_won=all(r["bottles"]>=stage+1 if stage<3 else r["success"] for r in group)
        win=[c for r,c in eligible if r["bottles"]>=stage+1] if stage<3 else [c for r,c in eligible if r["success"]]
        all_chunks=sum(c for _,c in eligible)
        out["valid_chunks"]+=all_chunks
        out["all_eight_stage_passed_no_signal"]+=int(all_eight_won)
        out["all_eight_stage_eligible_all_passed"]+=int(all_eight_won and len(eligible)==8)
        if not 0<len(win)<len(eligible):
            continue
        out["mixed_groups"]+=1
        out["eligible_episodes"]+=len(eligible)
        out["successful_episodes"]+=len(win)
        out["positive_chunks"]+=sum(win)
        out["negative_chunks"]+=all_chunks-sum(win)


def training_window(data):
    rows=[]; groups=[]; batch_patterns=[]
    signals=[Counter() for _ in range(4)]
    third_arrival_gaps={"mixed_among_third_reachers":[],"all_eight_reached_third":[],"all_eight_entered_final_chunk":[]}
    rank_checks = []
    for round_id, waves, _ in data:
        for wave in waves:
            pattern=[]
            for ix in range(0,len(wave),8):
                group=wave[ix:ix+8]
                if len(group)!=8 or len({r["layout"] for r in group})!=1:
                    raise ValueError(f"Round {round_id} splits a layout group")
                stage_signal(group,signals)
                passed=[r for r in group if r["bottles"]>=3]
                if len(passed)>=2:
                    entry=[r["first_bottle_steps"][2] for r in passed]
                    success=[int(r["success"]) for r in passed]
                    def final_rate_at(t):
                        return mean(s for step,s in zip(entry,success) if step==t)
                    rank_checks.append((final_rate_at(min(entry)),mean(success),final_rate_at(max(entry))))
                winners=[r["first_bottle_steps"][2] for r in passed if r["success"]]
                losers=[r["first_bottle_steps"][2] for r in passed if not r["success"]]
                if winners and losers:
                    # Positive gap means successful siblings reached the third bottle earlier.
                    gap=median(losers)-median(winners)
                    third_arrival_gaps["mixed_among_third_reachers"].append(gap)
                    if len(passed)==8:
                        third_arrival_gaps["all_eight_reached_third"].append(gap)
                        if all(50*((r["first_bottle_steps"][2]+49)//50)<r["actions"] for r in passed):
                            third_arrival_gaps["all_eight_entered_final_chunk"].append(gap)
                pattern.append(group[0]["layout"])
                groups.append(group[0]["layout"])
            batch_patterns.append(tuple(pattern))
            rows.extend(wave)
    tags={key:round(mean(vals),8) for key in ("train/actor/approx_kl","train/actor/clip_fraction","train/actor/grad_norm",
                                                "train/actor/lr") for vals in [[x[2][key] for x in data if x[2].get(key) is not None]] if vals}
    exposure=Counter(groups)
    gap_stats={key:dict(groups=len(v),median_steps=median(v) if v else None,
                       winners_earlier=sum(q>0 for q in v),tied=v.count(0),winners_later=sum(q<0 for q in v))
               for key,v in third_arrival_gaps.items()}
    return dict(first=data[0][0],last=data[-1][0],rounds=[x[0] for x in data],**distribution(rows),
                groups=len(groups),distinct_source_numbers=len(exposure),waves=len(batch_patterns),
                source_number_visits=dict(sorted(exposure.items())),min_source_number=min(exposure),max_source_number=max(exposure),
                stage_signal=signals,third_arrival_pair=gap_stats,learner_means=tags,
                third_time_as_predictor=dict(groups=len(rank_checks),
                    earliest_rate=mean(r[0] for r in rank_checks),uniform_rate=mean(r[1] for r in rank_checks),
                    latest_rate=mean(r[2] for r in rank_checks)) if rank_checks else None)


def pool_report(formal):
    cfg=json.loads((formal/"native-g5.json").read_bytes())
    base=Path(cfg["layout_root"])
    by_mode={"train":[],"eval":[]}
    seen=set()
    for seed in (1,0,2):
        for path in sorted((base/str(seed)).glob(cfg["task"]+"_*.json")):
            if not path.stem.split("_")[-1].isdigit():
                continue
            digest=hashlib.sha256(json.dumps(json.loads(path.read_bytes()),sort_keys=True).encode()).digest()
            if digest not in seen:
                by_mode["eval" if seed==1 else "train"].append(seed)
                seen.add(digest)
    return dict(sizes={k:len(s) for k,s in by_mode.items()},
                training_layouts_per_seed=Counter(by_mode["train"]),
                configured_invalid={m:len(s) for m,s in cfg.get("invalid_layouts",{}).items()})


def run(anchors, formal=FORMAL):
    cards={g:lines(formal/f"native-g{g}/completed-waves.jsonl") for g in GPUS}
    by_time={g:{round(w["time"],2):w for w in waves if w["mode"]=="train"} for g,waves in cards.items()}
    plan=json.loads((formal/"plan.json").read_bytes())
    marks=Path(plan["run"]).glob("*/checkpoints/global_step_*/dojo-complete.json")
    checked=max((int(p.parent.name.split("_")[-1]) for p in marks),default=0)
    sequential={}
    for g,log in by_time.items():
        sequence=[]; partial=[]; count=0
        for stamp,wave in sorted(log.items()):
            partial.append(stamp);count+=len(wave["rows"])
            if count>=128:
                if count!=128: break
                sequence.append(partial);partial=[];count=0
        sequential[g]=sequence
    matches=all(r["round"]<=len(sequential[g]) and
                [round(pair[side],2) for pair in r["times"]]==sequential[g][r["round"]-1]
                for r in anchors for side,g in enumerate(GPUS))
    assured={r["round"]:r for r in anchors}
    found=[]
    if matches and anchors:
        for n in range(1,min(len(sequential[5]),len(sequential[6]),checked)+1):
            if n in assured: continue
            left,right=sequential[5][n-1],sequential[6][n-1]
            if len(left)!=len(right):
                continue
            times=list(zip(left,right))
            won=sum(row["success"] for pair in times for g,stamp in zip(GPUS,pair) for row in by_time[g][stamp]["rows"])
            assured[n]=dict(round=n,won=won,tb={},times=times)
            found.append(n)
    rounds=[]
    for _,r in sorted(assured.items()):
        waves=[by_time[g][round(ts,2)]["rows"] for pair in r["times"] for ts,g in zip(pair,GPUS)]
        if sum(map(len,waves))!=256 or sum(x["success"] for w in waves for x in w)!=r["won"]:
            raise ValueError(f"Wave membership mismatch in round {r['round']}")
        rounds.append((r["round"],waves,r["tb"]))
    receipts={r["round"]:r for r in lines(formal/"evaluations.jsonl")}
    first=formal/"initial-evaluation.json"
    if first.is_file() and 0 not in receipts: receipts[0]=json.loads(first.read_bytes())
    evals=[]; original={}
    for n,rec in sorted(receipts.items()):
        rows=[]
        for g in GPUS:
            wave=next((w for w in reversed(cards[g]) if w["mode"]=="eval" and 0<=rec["time"]-w["time"]<1800),None)
            if wave: rows.extend(wave["rows"])
        if len(rows)!=32: continue
        current={r["layout"]:r for r in rows}
        if n==0: original=current
        if not original:continue
        evals.append(dict(round=n,**distribution(rows),paired=compare(original,current)))
    windows={}
    if rounds:
        windows["all"]=training_window(rounds)
        blocks=sorted({(r[0]-1)//10 for r in rounds})
        for b in blocks:
            part=[r for r in rounds if (r[0]-1)//10==b]
            windows[str(10*b+1)+"_to_"+str(10*b+10)]=training_window(part)
    full_layouts=sorted({r["layout"] for waves in cards.values() for wave in waves if wave["mode"]=="train" for r in wave["rows"]})
    return dict(eval=evals,training=windows,round_assignment=dict(checkpoint=checked,aligned_anchors=len(anchors),
                sequence_matches_each_existing_wave=matches,recovered=found,full_rollouts_per_gpu={g:len(s) for g,s in sequential.items()}),
                pool=pool_report(formal),all_native_train_source_numbers=full_layouts,
                source_number_note="Both training seeds reuse these file numbers; individual layout coverage requires matching the source seed.",
                native_train_source_numbers_per_gpu={g:sorted({r["layout"] for w in waves if w["mode"]=="train" for r in w["rows"]}) for g,waves in cards.items()})


if __name__=="__main__":
    import sys
    src=json.loads(Path(sys.argv[1]).read_bytes())
    anchors=[dict(round=r["round"], won=r["won"], tb=r["tb"], times=[[s[1] for s in p] for p in r["waves"]]) for r in src["rounds"]]
    print(json.dumps(run(anchors),allow_nan=False))
