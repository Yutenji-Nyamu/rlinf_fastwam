"""Summarize end-to-end time and direct simulator behavior, separately by GPU."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(payload):
    report={}
    for gpu,record in payload.items():
        if "wall_s" not in record or "layouts_comparison" not in record:
            continue
        layouts=record["layouts"]
        # Fresh and retained runs both start a brand-new process on this layout.
        first=layouts[0]
        per_layout={row["layout"]:row for row in record["layouts_comparison"]}
        modes=record["by_layout"]
        fresh, reuse=(record["wall_s"][key] for key in ("fresh","reuse"))
        groups={}
        for label,ids in (("first_fresh_in_both",[first]),("following_scenes",layouts[1:])):
            rows=[per_layout[n] for n in ids]
            actions=[r for r in record["policy"] or [] if r["layout"] in ids and r["comparison"]=="same_state"]
            cameras=["head","wrists_0","wrists_1"]
            groups[label]=dict(layouts=ids, matched_reward_and_end=all(all(r["matching_outcomes"].values()) for r in rows),
                largest_joint_state_difference=max(max(r["max_abs_state_delta"].values()) for r in rows),
                mean_pixel_delta_start=[round(mean(r["mean_abs_pixel_delta"][key] for r in rows),3) for key in cameras],
                fixed_state_action_rms_deg_range=([min(a["arm_rms_degrees"] for a in actions),max(a["arm_rms_degrees"] for a in actions)]
                                                  if actions else None))
        report[gpu]=dict(wall_s=record["wall_s"],saved_s=fresh-reuse,saved_fraction=1-reuse/fresh,
                         native_rss_max_gib={k:max(r["process_max_rss_gib"] for r in v) for k,v in modes.items()},
                         gpu_used_after_waves_gib={k:[r["gpu_used_after_step_gib"] for r in v] for k,v in modes.items()},
                         comparisons=groups)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    print(json.dumps(summarize(json.loads(parser.parse_args().results.read_bytes())),indent=2))
