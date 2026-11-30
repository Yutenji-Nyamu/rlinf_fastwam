"""Summarize the matched CPU control fast path, preserving per-GPU timings."""
import argparse
import json
from pathlib import Path
from statistics import median

def summarize(data):
    names=("control-off","control-on")
    per_gpu={}
    for gpu,metrics in data["cards"].items():
        times=[data["cases"][name]["gpu"][gpu] for name in names]
        per_gpu[gpu]=dict(wall_s=[t["wall_s"] for t in times],
                          action_s=[t["act_s"] for t in times],
                          control_s_by_fixed_worker=metrics["control_s_by_fixed_worker"],
                          fixed_identical=metrics["fixed_identical"],fixed_n=metrics["fixed_n"],
                          max_target_delta=metrics["max_abs_target_diff"],targets=metrics["replay_target_values"],
                          max_pose_mm=metrics["pose_mm"]["max"],max_pose_deg=metrics["pose_deg"]["max"],
                          closed_success=[metrics["closed_off"],metrics["closed_on"]],
                          first_action_rms_deg_median=median(metrics["images"]["arm_deg"]))
    critical=[max(v["wall_s"][i] for v in per_gpu.values()) for i in range(2)]
    return dict(order=["original","control-state reuse"],gpu=per_gpu,critical_wall_s=critical,
                critical_relative_time_saved=1-critical[1]/critical[0],
                closed_success=[data["cases"][name]["closed_loop"]["success"] for name in names])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(summarize(json.loads(args.receipts.read_bytes())),indent=2)+"\n",encoding="utf-8")
