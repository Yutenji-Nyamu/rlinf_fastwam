"""Compare a complete, paired 192-scene slot-2 run with the frozen slot-1 baseline."""
import json
from collections import Counter
from pathlib import Path

import numpy as np


def review(reference, routed):
    def read(p):
        return json.loads(p.read_bytes())
    def seeds(p):
        return {int(f.parent.name[5:]) for f in p.glob("seed-*/result.json")}

    panel = seeds(reference)
    assert len(panel) == 192 and panel == seeds(routed)
    pairs, endings, revoked, totals = (Counter() for _ in range(4))
    near = []
    for s in sorted(panel):
        path = routed / f"seed-{s}"
        a = read(reference/f"seed-{s}/result.json")
        b = read(path/"result.json")
        assert a["seed"] == b["seed"] == s and a["goal"] == b["goal"]
        assert not a["interventions"] and not b["interventions"]
        left, right = a["native_success"], b["native_success"]
        kind = ("both" if right else "only_slot1") if left else ("only_routed" if right else "neither")
        pairs[kind] += 1
        events = read(path/"slot-events.json")["events"]
        if any(e["kind"]=="revoked" for e in events):
            revoked[kind] += 1
        for label,result in (("slot1",a),("routed",b)):
            totals[label+"_steps"] += result["steps"]
            totals[label+"_calls"] += result["calls"]
        if right:
            continue
        chunks = [json.loads(l) for l in (path/"chunks.jsonl").read_bytes().splitlines()]
        last = chunks[-1]
        endings[last["route"][0]] += 1
        if len(last["finished"]) != 3:
            continue
        with np.load(path/"scorer.npz") as arr:
            row = arr["step_xyz_tcp_grip_qpos"][-1]
        assert int(row[0]) == b["steps"]
        xyz = row[1:10].reshape(3,3)
        dx = np.diff(xyz[:,0])
        dy = np.abs(np.diff(xyz[:,1]))
        near.append(dict(seed=s,slot1_success=left,dx_mm=np.round(dx*1000,3).tolist(),
                         abs_dy_mm=np.round(dy*1000,3).tolist(),
                         x_spacing_ok=bool(np.all((dx>0)&(dx<.13))),y_spacing_ok=bool(np.all(dy<.03)),
                         grippers=np.round(row[16:18],4).tolist()))
    return dict(n=len(panel),paired=dict(pairs),totals=dict(totals),revoked_episodes=dict(revoked),
                failure_last_route=dict(endings),failed_after_all_subgoals=near)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    for name in ("reference","routed","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    result=review(args.reference,args.routed)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
