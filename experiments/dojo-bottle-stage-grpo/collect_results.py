"""Read the small, shareable metrics from one Dojo experiment."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import mean

def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}
def rows(path):
    if not path.is_file():
        return []
    result = []
    for line in path.read_bytes().splitlines():
        try:
            result.append(json.loads(line))
        except ValueError:
            continue
    return result

def episode_summary(episodes):
    n = len(episodes)
    if n == 0:
        return {}
    reached3 = sum(x["bottles"] >= 3 for x in episodes)
    wins = sum(x["success"] for x in episodes)
    return dict(episodes=n, wins=wins, three_bottles=reached3, finish_given_three=wins/reached3 if reached3 else None,
                mean_bottles=mean(x["bottles"] for x in episodes), active_actions=sum(x["actions"] for x in episodes))

def collect(directory, dispatcher):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    plan = read(directory/"plan.json")
    run = Path(plan["run"])/"bottles-stage-grpo"
    scalar = defaultdict(dict)
    for f in sorted(Path(plan["run"]).rglob("events.out.tfevents*"), key=lambda f:f.stat().st_mtime):
        ea = EventAccumulator(str(f),size_guidance={"scalars":0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            if tag in ("env/success_once","eval/success_once","time/step","time/generate_rollouts",
                       "time/actor_training","time/sync_weights","time/cal_adv_and_returns","time/rollout/predict",
                       "actor/grad_norm","actor/approx_kl","actor/clip_fraction","actor/lr","actor/policy_loss_abs"):
                for e in ea.Scalars(tag):
                    scalar[tag][e.step] = e.value
    cp = []
    for f in run.glob("checkpoints/global_step_*/dojo-complete.json"):
        step = read(f)["step"]
        sizes = [(f.parent/f"actor/local_shard_checkpoint/checkpoint_rank_{i}.pt").stat().st_size for i in (0,1)]
        cp.append({"step":step,"complete":all(sizes),"shard_bytes":sizes})
    evals=defaultdict(list)
    trials=[]
    paired=[]
    by_gpu={}
    for g in (5,6):
        root = directory/f"native-g{g}"
        histories = rows(root/"completed-waves.jsonl")
        timings = [v for v in rows(root/"timing.jsonl") if v.get("event")=="wave_complete"]
        p=read(root/"geometry-baseline.json")
        if p:
            paired.append({"card":g,**p})
        waves=[]
        for w,t in zip(histories,timings):
            assert w["mode"]==t["mode"]
            mode = w["mode"]
            info = episode_summary(w["rows"])
            detail = t.get("bottle_geometry",{})
            waves.append({"mode":mode,"time":w["time"],"geometry":detail.get("mode"),**info})
            if "trial_wave" in detail:
                trials.append({"card":g,**detail,**info,"wall_reset_actions_observations_s":
                               sum(t[k] for k in ("reset_seconds","action_seconds","observation_seconds")),
                               "reset_s":t["reset_seconds"],"parts_s":t["timed_operations"]})
            if mode=="eval":
                evals[g].append(w)
        by_gpu[str(g)]=waves
    together = []
    previous = 0
    for evaluation in rows(directory/"evaluations.jsonl"):
        end = evaluation["time"]
        batches = [[w for w in evals[g] if previous < w["time"] <= end] for g in (5,6)]
        previous = end
        if not all(batches):
            raise ValueError("Missing completed native evaluation wave")
        selected = [row for waves in batches for row in waves[-1]["rows"]]
        item = episode_summary(selected)
        recorded = evaluation.get("successes")
        if recorded is None:
            recorded = round(evaluation["metrics"]["eval/success_once"] * item["episodes"])
        if len({r["layout"] for r in selected}) != 32 or item["wins"] != recorded:
            raise ValueError("Native fixed-layout success disagrees with evaluation")
        together.append(dict(round=evaluation["round"], **item))
    base=read(directory/"initial-evaluation.json")
    publication = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),task=plan["task"],
        cards=plan["gpus"],from_original=True,target=plan["rounds"],trajectories_per_round=128,group_size=8,
        cpu=read(directory/"cpu-validation.json"),synthetic_geometry=read(directory/"geometry-cpu.json"),
        original_geometry_forced=(directory/"geometry-use-original").exists(),initial={k:base[k] for k in ("round","episodes","successes","seconds") if k in base},
        completed_checkpoints=cp,scalars=scalar,evals=together,paired_geometry=paired,crossover=trials,waves=by_gpu)
    weights = read(directory / "weights-confirmed.json")
    if weights:
        publication["sampled_weights"] = weights
    log=dispatcher/"formal-driver.log"
    if log.exists():
        with log.open("rb") as trace:
            stage_lines=[s.decode(errors="replace") for s in trace if b"BOTTLE_STAGE mixed_groups=" in s]
        publication["actor_mixed_by_local_group"] = [list(map(int,m.split(", "))) for s in stage_lines for m in re.findall(r"BOTTLE_STAGE mixed_groups=\[([\d, ]+)\]",s)]
    if len(paired) == 2:
        sa=sum(x["measured_original_seconds"] for x in paired)
        sb=sum(x["measured_reuse_seconds"] for x in paired)
        publication["paired_summary"] = dict(pairs=sum(x["pairs"] for x in paired),positive=sum(x["positive"] for x in paired),
            mismatches=sum(x["mismatches"] for x in paired),original_s=sa,reuse_s=sb,reduction_fraction=1-sb/sa)
    if len(trials) == 4:
        perf={}
        for kind in ("original","reuse"):
            group=[x for x in trials if x["mode"]==kind]
            calls=sum(x["predicate_calls"] for x in group)
            perf[kind]={"predicate_seconds":sum(x["predicate_seconds"] for x in group),"calls":calls,
                        "mean_us":sum(x["predicate_seconds"] for x in group)/calls*1e6,
                        "mean_s_per_wave":mean(x["wall_reset_actions_observations_s"] for x in group),
                        "mean_active_actions":mean(x["active_actions"] for x in group),
                        "mean_parts_s":{k:mean(x["parts_s"].get(k,0) for x in group) for k in group[0]["parts_s"]}}
        publication["crossover_summary"]=perf
    return publication

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("dispatcher",type=Path)
    args=parser.parse_args()
    print(json.dumps(collect(args.directory,args.dispatcher),indent=2,allow_nan=False))
