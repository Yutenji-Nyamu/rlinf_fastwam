"""Replay the registerable guard on native first-close observations and blinded image labels."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from size_grasp_guard import monitor


def judge(source, closes, width=320):
    ctx = dict(memory={}, issued_guidance={"event_points":[source]},
               per_step=[{"grasp_closures":[{"arm":a,"uv":uv,"head_width":width} for a,uv in closes.items()]}])
    event = monitor(ctx)
    return bool(event and event["trigger"])


def summarise(rows):
    counts = Counter()
    for r in rows:
        if r["wrong"] is None:
            counts["unresolved"] += 1
        elif r["wrong"]:
            counts["true_alarm" if r["alarm"] else "missed"] += 1
        else:
            counts["false_alarm" if r["alarm"] else "correct_silent"] += 1
    return dict(counts)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("natural","expert","review","output"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    review = json.loads(args.review.read_text())
    rows = []
    for trial in json.loads(args.natural.read_text()):
        seed = trial["seed"]
        event = trial["event"]
        if not event or not event["same_command"] or len(trial["sources"]) != 1:
            raise ValueError(f"Missing first-event evidence in {seed}")
        source = trial["sources"][0]
        click = review["natural_moved_centres"][str(seed)]
        wrong = None
        matched = None
        if click is not None:
            centres = [click] + review["natural_other_centres"][str(seed)]
            distance = np.linalg.norm(np.asarray(centres) * 4/3 - source["uv"], axis=1)
            if distance.min() > 15 or np.diff(np.sort(distance))[0] < 8:
                raise ValueError(f"Ambiguous issued disc in {seed}")
            wrong = int(np.argmin(distance)) != 0
            # Control for the same RGBs and actions, changing only the queried disc.
            matched = judge({**source, "uv":(np.asarray(click)*4/3).tolist()},event["close_uv"])
        rows.append(dict(domain="natural", case=seed, step=event["action"], boundary=event["boundary"],
                         original_source=source["uv"], close_uv=event["close_uv"], original_arm=source["arm"],
                         moved_uv=None if click is None else (np.asarray(click)*4/3).round(1).tolist(),
                         wrong=wrong, alarm=judge(source,event["close_uv"]), same_motion_control_alarm=matched))
    for trial in json.loads(args.expert.read_text()):
        ep = trial["episode"]
        uv = (np.asarray(review["expert_source_centres"][str(ep)]) * 4/3).tolist()
        source = dict(arm=trial["arm"], kind="source", uv=uv)
        closes = {trial["arm"]:trial["close_uv"]}
        rows.append(dict(domain="official", case=ep, step=trial["action"], boundary=trial["boundary"],
                         original_source=uv, close_uv=closes, original_arm=trial["arm"],
                         wrong=False, alarm=judge(source,closes)))
    result = dict(task="blocks_ranking_size", check="first single-target gripper closure", fraction_of_head_width=.09,
                  by_domain={d:summarise([r for r in rows if r["domain"]==d]) for d in ("natural","official")},
                  same_motion_controls=dict(tested=sum(r.get("same_motion_control_alarm") is not None for r in rows),
                                            alarms=sum(r.get("same_motion_control_alarm") is True for r in rows)),
                  parity={str(k):summarise([r for r in rows if r["case"]%2==k]) for k in (0,1)},
                  rows=rows)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["by_domain"]),json.dumps(result["parity"]))


if __name__ == "__main__":
    main()
