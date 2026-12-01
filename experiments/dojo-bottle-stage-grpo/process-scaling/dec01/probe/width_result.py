"""Summarize the adjacent 32/64-lane ordinary updates from their completed receipts."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def summarize(observation, training):
    decision = observation["decision"]
    rows = {r["round"]:r for r in training["rounds"]}
    result = dict(decision=decision["decision"], reason=decision.get("reason"),
                  simulated_episodes=256, policy_forward_batch=32, shards_per_gpu=4)
    for key, record_key in (("control","baseline"),("trial","wide")):
        if record_key not in observation:
            continue
        record = observation[record_key]
        step = record["step"]
        row = rows.get(step, {})
        result[key] = dict(round=step, width=32 if key=="control" else 64, successful=record["successes"],
                           wall_s=record["wall_s"], rollout_s=record["train_waves_wall_s"],
                           native_wave_s=record["waves_s"], actions=row.get("actions"),
                           max_gpu_gib=record.get("sampled_peak_gib",{}), native_s=row.get("native_parts_s",{}))
        if "peak_mib" in record:
            result[key]["max_gpu_gib"]={g:v/1024 for g,v in record["peak_mib"].items()}
            result[key]["free_gpu_gib"]={g:v/1024 for g,v in record["headroom_mib"].items()}
    if "trial" in result:
        a,b=result["control"],result["trial"]
        result["time_saved_s"]=a["wall_s"]-b["wall_s"]
        result["shorter_pct"]=100*(1-b["wall_s"]/a["wall_s"])
        result["episodes_per_hour"]=[3600*256/r["wall_s"] for r in (a,b)]
        if all(r["actions"] for r in (a,b)):
            result["executed_actions_per_rollout_second"]=[r["actions"]/r["rollout_s"] for r in (a,b)]
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("observation","training","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--control-row",type=Path,help="Earlier observer row if the rolling checkpoint has rotated.")
    args=parser.parse_args()
    observation,training=read(args.observation),read(args.training)
    if args.control_row:
        saved=read(args.control_row)
        if saved["round"]!=observation["baseline"]["step"]:
            raise ValueError("Earlier row belongs to a different checkpoint")
        if saved["round"] not in {row["round"] for row in training["rounds"]}:
            training["rounds"].append(saved)
    args.output.write_text(json.dumps(summarize(observation,training),indent=2)+"\n",encoding="utf-8")
