"""Read the new run's initial evaluation, first optimizer update and actual checkpoint."""
import json
from pathlib import Path
from statistics import mean, median
import sys


def main():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    deploy = Path(sys.argv[1])
    plan = json.loads((deploy/"plan.json").read_bytes())
    run = Path(plan["run"])
    proof = json.loads((deploy/"prepared.json").read_bytes())
    out = {"from_step":0, "from_base_model":Path(proof["original_model"]).name,
           "advantage_mode":proof["training_advantage"], "fresh_optimizer":proof["resume"] is None}
    files = sorted(run.glob("*/checkpoints/global_step_1/dojo-complete.json"))
    if files:
        ck = json.loads(files[0].read_bytes())
        out["complete_checkpoint"] = ck["step"]
        out["actor_ranks"] = len(list((files[0].parent/"actor/local_shard_checkpoint").glob("checkpoint_rank_*.pt")))
    baseline = deploy/"initial-evaluation.json"
    if baseline.is_file():
        vals=json.loads(baseline.read_bytes())
        out["initial_eval"] = {k:v for k,v in vals.items() if isinstance(v,(int,float)) and k not in ("time","wall_time")}
        out["initial_eval_metrics"] = {k:v for k,v in vals.get("metrics",{}).items() if isinstance(v,(int,float))}
        episodes = []
        for card in (5, 6):
            path = deploy / f"native-g{card}" / "completed-waves.jsonl"
            with path.open() as stream:
                waves = [w for w in map(json.loads,stream)
                         if w["mode"]=="eval" and w["time"]<=vals["time"]]
            episodes.extend(max(waves,key=lambda w:w["time"])["rows"])
        assert len(episodes)==len({e["layout"] for e in episodes})==vals["episodes"]
        assert sum(bool(e["success"]) for e in episodes)==vals["successes"]
        third = [e for e in episodes if e["bottles"]>=3]
        out["initial_stage_metrics"] = dict(mean_bottles=mean(e["bottles"] for e in episodes),
            reached_third=len(third), finished_after_third=sum(e["success"] for e in third),
            third_action_median=median(e["first_bottle_steps"][2] for e in third) if third else None)
    taglist = ("train/actor/lr","train/actor/grad_norm","train/actor/approx_kl",
               "train/actor/clip_fraction","time/actor_training","time/cal_adv_and_returns","time/step")
    results = {}
    for path in sorted(run.rglob("events.out.tfevents*"),key=lambda p:p.stat().st_mtime):
        events = EventAccumulator(str(path),size_guidance={"scalars":0})
        events.Reload()
        for tag in set(taglist).intersection(events.Tags()["scalars"]):
            obs = events.Scalars(tag)
            if obs:
                step = min(e.step for e in obs)
                measure = next(e.value for e in obs if e.step == step)
                results[tag] = {"log_step":int(step),"value":float(measure)}
    out["first_logged_update"]=results
    print(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    main()
