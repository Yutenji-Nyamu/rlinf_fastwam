"""Measure a delivered correction from the actual next H50 and until the next intervention."""
import argparse
import json
from pathlib import Path

import numpy as np


def measure(scene):
    rows = np.load(scene / "scorer.npz", allow_pickle=False)["step_xyz_tcp_grip_qpos"]
    decisions = json.loads((scene / "interventions.json").read_bytes())
    chunks = [json.loads(line) for line in (scene / "chunks.jsonl").read_bytes().splitlines()]
    answers = []
    for i, decision in enumerate(decisions):
        if not decision["delivered"] or decision["step"] < 1:
            continue
        start = decision["step"]
        first = next(c for c in chunks if c["start"] == start)
        stop = decisions[i+1]["step"] if i+1 < len(decisions) else len(rows)
        actor = ("large","middle","small").index(decision["direct"]["object"])
        side = int(decision["direct"]["arm"] == "right")
        answer = dict(step=start, arm=decision["direct"]["arm"], block=decision["direct"]["object"])
        for label, end in (("first_chunk",first["end"]),("before_next_callback",stop)):
            window = rows[start-1:end]
            xyz = window[:,1+3*actor:4+3*actor]
            tcp = window[:,10+3*side:13+3*side]
            grip = window[:,16+side]
            other = window[:,13-3*side:16-3*side]
            distance = np.linalg.norm(tcp-xyz,axis=1)
            answer[label] = dict(actions=end-start, start_cm=round(float(distance[0])*100,2),
                closest_cm=round(float(distance.min())*100,2),
                hand_travel_from_start_cm=round(float(np.linalg.norm(tcp-tcp[0],axis=1).max())*100,2),
                other_hand_travel_from_start_cm=round(float(np.linalg.norm(other-other[0],axis=1).max())*100,2),
                open_start_min_max=np.round([grip[0],grip.min(),grip.max()],3).tolist(),
                new_closures=int(np.count_nonzero((grip[:-1]>.5)&(grip[1:]<=.5))),
                max_block_lift_cm=round(float((xyz[:,2]-xyz[0,2]).max())*100,2))
        answers.append(answer)
    return answers


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes",nargs="+",type=Path)
    args=parser.parse_args()
    print(json.dumps({s.name:measure(s) for s in args.scenes},indent=2))
