"""Summarize paired intervention evidence and the actual physical stages of selected teacher reruns."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from size_recovery_moves import confirmed_moves, read
from size_runtime import OUT


def witness(case, item):
    source = read(case / "transfer-entry.json")
    receipt = read(case / "feedback.json") if (case / "feedback.json").is_file() else {}
    record = dict(seed=item["seed"], branch=Path(source["source"]).parent.name,
                  original_prefix=item["entry"]["prefix"], tested_entry=source["entry"],
                  status=receipt.get("status", "running"))
    trials = []
    for folder in sorted(case.glob("attempt-*")):
        review = folder / "case-review.json"
        if review.is_file():
            review = read(review)
            stage = review.get("stage") or {}
            trials.append(dict(prefix=read(folder/"entry.json")["prefix"], stage=stage.get("stage"),
                               block=stage.get("block"), reason=review.get("reason","")[:320]))
    record["unsuccessful_attempts"] = trials
    if record["status"] != "recovered":
        return record
    admitted = receipt["pools"]["recovery"]
    directory = Path(admitted["root"]).parents[1]
    replay, success = read(directory/"replay.json"), read(directory/"native-success.json")
    stages = confirmed_moves(admitted)
    rows = [json.loads(s) for s in (directory/"native_steps/teacher/steps.jsonl").read_bytes().splitlines()]
    if not success["native_success"] or not rows[-1]["episode_status"]["eval_success"]:
        raise ValueError("Missing native endpoint")
    record.update(accepted_prefix=replay["prefix"], max_replay_drift_mm=round(replay["max_block_drift_m"]*1000,3),
                  actions=len(rows), supervised=sum(b-a for a,b in admitted["spans"]), stages=stages["stages"],
                  failed_lifts=stages["failed_lifts"], counts=dict(Counter(r["stage"] for r in rows)))
    # The recorder stores object poses before an action and gripper values on both sides.
    # This gives heights immediately before terminal success, without inferring a table contact.
    initial=np.asarray(success["initial"]["xyz"])
    record["boundary"] = []
    for row in (rows[0], rows[-1]):
        with np.load(directory/"native_steps/teacher"/row["arrays"],allow_pickle=False) as f:
            scene=json.loads(f["scene_points_json"].tobytes())
            xyz=np.asarray([scene[f"block{i}"]["pose_wxyz"][:3] for i in (1,2,3)])
            record["boundary"].append(dict(step=row["before_action_count"],
                heights_above_reset_mm=np.round((xyz[:,2]-initial[:,2])*1000,2).tolist(),
                before_grip=np.round([float(f[a+"_gripper"]) for a in ("left","right")],4).tolist(),
                after_grip=np.round([float(f["after_"+a+"_gripper"]) for a in ("left","right")],4).tolist()))
    return record


if __name__ == "__main__":
    root = OUT / "feedback"
    items = read(root / "base/inputs.json")["items"]
    rows = [witness(root/"cases"/i["scene"], i) for i in items
            if (root/"cases"/i["scene"]/"transfer-entry.json").is_file()]
    out = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"), cases=rows,
               pool_counts=read(root/"base/progress.json")["pool_counts"])
    (OUT/"size-recovery-transfer.json").write_text(json.dumps(out,indent=2))
    for row in rows:
        print(row["branch"],row["seed"],row["status"],row.get("actions"),row.get("accepted_prefix"),
              row.get("boundary",[])[-1:],flush=True)
