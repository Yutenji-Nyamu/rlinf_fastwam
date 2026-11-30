"""Rebuild training curves and wall-clock timings from an existing SZ1 readback."""
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean


def load_curves(run):
    scalars = run["scalars"]
    cards = list(run["gpus"].values())
    training = {int(i) + 1: round(128 * v[0]) for i, v in scalars["env/success_once"].items()}
    episode_rows = {}
    for epoch in range(1, max(training) + 1):
        key = str(epoch - 1)
        if key in scalars["time/step"]:
            duration, end = scalars["time/step"][key]
            start = end - duration
        elif epoch == 10:
            # The evaluation hook wrote its scalar but skipped the regular epoch log.
            start = scalars["time/step"]["8"][1]
            end = scalars["eval/success_once"]["9"][1]
        else:
            continue
        batches = [[b for b in c["episodes"] if b["mode"] == "train" and start-1 < b["time"] <= end+1] for c in cards]
        if any(len(bs) != 2 or any(b["n"] != 32 for b in bs) for bs in batches):
            continue
        rows = [b for bs in batches for b in bs]
        success = sum(b["success"] for b in rows)
        if epoch in training:
            assert success == training[epoch], (epoch, success, training[epoch])
        else:
            training[epoch] = success
        episode_rows[epoch] = sum(b["bottles"] for b in rows) / 128
    assert 10 in episode_rows
    evaluation = []
    for key, (rate, logged_time) in sorted(scalars["eval/success_once"].items(), key=lambda kv: int(kv[0])):
        epoch = 0 if key == "0" else int(key) + 1
        at = run["initial"]["time"] if epoch == 0 else logged_time
        halves = [min((b for b in card["episodes"] if b["mode"] == "eval"), key=lambda b:abs(b["time"]-at)) for card in cards]
        successes = round(rate * 32)
        assert all(b["n"] == 16 and abs(b["time"] - at) < 150 for b in halves), (epoch, at, halves)
        assert sum(b["success"] for b in halves) == successes
        lanes = []
        for c, h in zip(cards, halves):
            row = next(r for r in c["lanes"] if r["mode"] == "eval" and abs(r["time"] - h["time"]) < 1)
            lanes.extend(zip(row["layouts"], row["successes"]))
        outcomes = dict(lanes)
        assert len(outcomes) == 32
        if epoch == 0:
            base_outcomes = outcomes
        assert outcomes.keys() == base_outcomes.keys()
        evaluation.append(dict(epoch=epoch, successes=successes, n=32, bottles=sum(b["bottles"] for b in halves)/32,
                               gained=sum(s and not base_outcomes[l] for l,s in outcomes.items()),
                               lost=sum(not s and base_outcomes[l] for l,s in outcomes.items()),
                               eval_processes_per_card=2 if epoch >= 40 else 1))
    return [dict(epoch=e, successes=s, n=128, bottles=episode_rows.get(e)) for e,s in sorted(training.items())], evaluation


def ordinary_rounds(run, first, last):
    scalars = run["scalars"]
    cards = list(run["gpus"].values())
    records = []
    for epoch in range(first, last + 1):
        key = str(epoch - 1)
        duration, end = scalars["time/step"][key]
        if key in scalars["time/env/evaluate"]:
            continue
        waves = [[w for w in card["waves"] if w["mode"] == "train" and end-duration-2 <= w["time"] <= end+2] for card in cards]
        assert [len(ws) for ws in waves] == [2,2]
        parts = Counter()
        for pair in zip(*waves):
            w = max(pair, key=lambda w: w["time"])
            op = w["timed_operations"]
            control = w["action_seconds"] - op["physics"] - op["reward"]
            boot = w["seconds_with_startup"] - w["rollout_seconds"] - w["reset_wall_s"]
            parts.update(dict(physics_step=op["physics_step"], physics_write=op["physics_write"],
                              physics_update=op["physics_update"],
                              physics_other=op["physics"]-sum(op[k] for k in ("physics_step","physics_write","physics_update")),
                              boot=boot, reset=w["reset_wall_s"], interpolation=op["interpolation"],
                              control_other=control-op["interpolation"], judging=op["reward"], render=op["render"]))
        for target, source in (("policy","time/rollout/predict"),("update","time/actor_training"),
                               ("sync_weights","time/sync_weights")):
            parts[target] = scalars[source][key][0]
        parts["remaining"] = duration - sum(parts.values())
        assert all(value >= 0 for value in parts.values())
        attempts=[r for card in cards for shard in card["parts"] for r in shard
                  if r["event"]=="reset_attempt" and end-duration <= r["time"] <= end]
        records.append(dict(epoch=epoch, total_s=duration, sampling_s=scalars["time/generate_rollouts"][key][0],
                            reset_attempts=len(attempts), invalid_resets=sum(bool(r["invalid"]) for r in attempts),
                            parts_s={k:round(v,3) for k,v in parts.items()}))
    return records


def source_data(run):
    """Keep the receipts consumed by this review, without deployment information."""
    s = run["scalars"]
    keys = ("env/success_once","eval/success_once","time/step","time/env/evaluate",
            "time/rollout/predict","time/actor_training","time/sync_weights","time/generate_rollouts")
    duration,end = s["time/step"]["40"]
    first,last = end-duration-2,s["time/step"]["47"][1]+2
    slim = {k:run[k] for k in ("time","installed_reset_sequence","checkpoint_write_spans","stage_ui_startup") if k in run}
    slim.update(runner={"max_steps":run["runner"]["max_steps"]},initial={"time":run["initial"]["time"]},
                scalars={k:s[k] for k in keys},gpus={})
    for gpu,card in run["gpus"].items():
        waves = [{k:w[k] for k in ("mode","time","timed_operations","action_seconds","reset_wall_s","seconds_with_startup","rollout_seconds")}
                 for w in card["waves"] if w["mode"]=="train" and first<=w["time"]<=last]
        parts = [[{k:r[k] for k in ("event","time","invalid")} for r in shard
                  if r["event"]=="reset_attempt" and first<=r["time"]<=last] for shard in card["parts"]]
        lanes = [{k:l[k] for k in ("mode","time","layouts","successes")} for l in card["lanes"] if l["mode"]=="eval"]
        slim["gpus"][gpu] = dict(waves=waves,parts=parts,episodes=card["episodes"],lanes=lanes,
                                 startup_log_sample=card.get("startup_log_sample",[]))
    return slim


def main():
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--export-input",type=Path)
    args = parser.parse_args()
    run = json.loads(args.snapshot.read_bytes())
    train, evaluation = load_curves(run)
    # Eight complete ordinary rounds after the CP40 restart and evaluation.
    rounds = ordinary_rounds(run, 41, 48)
    parts = {k:round(mean(r["parts_s"][k] for r in rounds),2) for k in rounds[0]["parts_s"]}
    localtime = datetime.fromtimestamp(run["time"],timezone(timedelta(hours=8)))
    result = dict(asof=localtime.isoformat(timespec="minutes"), task="put_bottles_into_dustbin", algorithm="pi0.5 stage GRPO",
                  target_epochs=run["runner"]["max_steps"], train=train, evaluation=evaluation, ordinary_rounds=rounds,
                  mean_total_s=round(mean(r["total_s"] for r in rounds),2),
                  mean_sampling_s=round(mean(r["sampling_s"] for r in rounds),2), mean_parts_s=parts,
                  eval40_s=round(run["scalars"]["time/env/evaluate"]["39"][0],2),
                  observed_checkpoint_dir_creation_to_complete_s=run.get("checkpoint_write_spans",[]),
                  worker_stage_ui_extension_log=run.get("stage_ui_startup",[]),
                  worker_startup_log=run["gpus"]["5"].get("startup_log_sample",[]),
                  installed_reset_sequence=run.get("installed_reset_sequence",{}),
                  round10_source="4 complete training batches (32 episodes each), 15 + 19 + 2 + 1 successes",
                  recent10_percent=round(100*mean(r["successes"]/128 for r in train[-10:]),2),
                  first10_percent=round(100*mean(r["successes"]/128 for r in train[:10]),2))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if args.export_input:
        args.export_input.write_text(json.dumps(source_data(run),ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("ordinary_rounds","train")}))
    print("latest training",train[-1])


if __name__ == "__main__":
    main()
