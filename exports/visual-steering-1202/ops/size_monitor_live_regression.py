"""Re-evaluate the exact public readings of a completed live harness run."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from size_stage_monitor import SizeStageMonitor


def compare(case):
    observer = SizeStageMonitor()
    observations = [json.loads(line) for line in (case/"monitor.jsonl").read_text().splitlines()]
    # Only measured hand/gripper columns are exposed to the visual observer.
    scores = np.load(case/"scorer.npz")["step_xyz_tcp_grip_qpos"]
    contract = json.loads((case/"result.json").read_text())
    alerts = []
    for item in observations:
        t = item["step"]
        if t:
            row = scores[t - 1]
            assert row[0] == t
            hands = {"left":row[10:13], "right":row[13:16]}
            grippers = {"left":row[16], "right":row[17]}
        else:
            # These streams log precise initial QPOS, and TCP starting just after action 1.
            initial = json.loads((case/"initial.json").read_text())
            hands = {"left":None,"right":None}
            grippers = dict(left=initial["initial_qpos"][6], right=initial["initial_qpos"][13])
        actual = observer.observe(t, item["blocks"], grippers, hands, command=item["command"],
                                  terminal=t == contract["steps"])
        if actual["trigger"]:
            alerts.append([t,actual["reason"]])
    return dict(seed=contract["seed"],actual_result=contract["native_success"],
                actual_interventions=contract["interventions"], observed_steps=len(observations),
                replay_with_revised_monitor=alerts)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",nargs="+",type=Path)
    args=parser.parse_args()
    print(json.dumps([compare(c) for c in args.cases]))
