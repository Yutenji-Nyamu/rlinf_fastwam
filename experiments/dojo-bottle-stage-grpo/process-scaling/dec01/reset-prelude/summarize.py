"""Summarize the two matched camera tests, keeping the same-setting repeat as a reference."""
import json
from pathlib import Path
from statistics import mean, median
import sys


def summarize(cards):
    result={"cards":{},"policy":{}}
    for gpu,row in cards.items():
        times=row["timings"]
        result["cards"][gpu]={k:round(mean(times[a][k] for a in ("base","repeat"))-times["three"][k],3)
                              for k in ("reset_s","static_s")}
    for arm in ("repeat","three"):
        paired=[p for row in cards.values() for p in row["comparisons"][arm]["paired"]]
        actions=[p for row in cards.values() for p in row["comparisons"][arm]["same_noise_policy"]
                 if p["comparison"]=="same_state"]
        result["policy"][arm]=dict(
            all_fixed_action_outcomes_match=all(all(p["exact"].values()) for p in paired),
            max_joint_difference=max(max(p["state_max_abs"].values()) for p in paired),
            max_position_mm=max(max(p["poses_max_mm"],p["poses_after_max_mm"]) for p in paired),
            median_camera_difference=round(median(x for p in paired for cam in p["camera_mae"].values() for x in cam),3),
            median_arm_rms_degrees=round(median(r["arm_rms_degrees"] for r in actions),3),
            max_arm_rms_degrees=round(max(r["arm_rms_degrees"] for r in actions),3),
            median_absolute_jaw_difference=round(median(r["jaw_mae"] for r in actions),5))
    result["observations"]=cards
    return result


if __name__=="__main__":
    result=summarize(json.loads(Path(sys.argv[1]).read_bytes())["comparison"])
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
