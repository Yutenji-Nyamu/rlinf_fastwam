"""Inventory actual recovery work by failed policy trajectory, including named physical trials."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import numpy as np

from size_runtime import OUT


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def attempt(folder):
    replay = read(folder / "replay.json")
    review = read(folder / "case-review.json")
    success = read(folder / "native-success.json")
    status = (review.get("stage") or {})
    steps = review.get("actual_steps")
    if success:
        steps = success.get("executed_actions",sum(b - a for a, b in success["spans"]))
    spans = []
    trace = folder / "native_steps/teacher/steps.jsonl"
    last_row={}
    if trace.is_file():
        with trace.open() as stream:
            for line in stream:
                row=json.loads(line)
                last_row=row
                state=[row.get(k) for k in ("arm","block","stage")]
                if spans and spans[-1]["state"]==state:
                    spans[-1]["count"]+=1
                else:
                    spans.append(dict(state=state,count=1))
    geometry={}
    block=status.get("block")
    if block in ("large","middle","small") and last_row.get("arrays"):
        arrays=trace.parent/last_row["arrays"]
        if arrays.is_file():
            with np.load(arrays,allow_pickle=False) as z:
                if "scene_points_json" in z:
                    scene=json.loads(z["scene_points_json"].tobytes())
                    index=("large","middle","small").index(block)
                    obj=scene.get(f"block{index+1}")
                    if obj and status.get("arm") in ("left","right"):
                        pos=np.array(obj["pose_wxyz"][:3]); w,x,y,zz=obj["pose_wxyz"][3:]
                        local_up=[2*(x*zz-w*y),2*(y*zz+w*x),1-2*(x*x+y*y)]
                        tcp=z[status["arm"]+"_tcp_pose"][:3]
                        other=[np.linalg.norm(pos[:2]-np.array(scene[f"block{j+1}"]["pose_wxyz"][:2]))
                               for j in range(3) if j!=index]
                        geometry=dict(frame_before=int(last_row["before_action_count"]),block_xyz=pos.tolist(),
                                      local_up=local_up,nearest_other_xy_m=min(other),hand_to_block_m=float(np.linalg.norm(tcp-pos)),
                                      hand_open=float(z[status["arm"]+"_gripper"]))
    entry=read(folder/"entry.json")
    failed_lifts=folder/"failed-lifts.jsonl"
    return dict(label=folder.parent.name if folder.parent.parent.name.startswith("teacher-comparison") else folder.name,
                prefix=entry.get("prefix", replay.get("prefix")),entry_reason=entry.get("reason"),
                original_prefix=entry.get("original_prefix"),
                failed_lifts=[json.loads(line) for line in failed_lifts.read_bytes().splitlines()] if failed_lifts.is_file() else [],
                replay_verified=bool(replay and replay["max_block_drift_m"] <= .015 and replay["max_qpos_error"] <= .025),
                stage=status.get("stage"), arm=status.get("arm"), block=status.get("block"),
                reason=review.get("reason", "")[:200], native_success=bool(success), actions=steps,
                supervised_actions=sum(b-a for a,b in success["spans"]) if success else None,
                physical_verdict=bool(success or review), proposal=(folder / "agent-review.json").is_file(),
                executed_stages=spans,last_recorded_geometry=geometry)


def inventory():
    root = OUT / "feedback"
    by_src = defaultdict(list)
    for folder in (OUT / "teacher-comparison-1208").glob("*/*"):
        replay = read(folder / "replay.json")
        if replay:
            by_src[replay["source"]].append(folder)
    result = {}
    for path in sorted(root.glob("*/inputs.json")):
        entries = [i for i in read(path)["items"] if not i["success"]]
        totals, stages = Counter(), Counter()
        cases = []
        for item in entries:
            case = root / "cases" / item["scene"]
            candidates = [p for p in case.glob("attempt-*") if p.is_dir()]
            for src in item["origins"]:
                candidates.extend(by_src[src])
            attempts = [attempt(p) for p in sorted({f.resolve() for f in candidates})]
            receipt = read(case / "feedback.json")
            admitted = receipt.get("status") == "recovered"
            physical = any(a["physical_verdict"] for a in attempts)
            verdict = ("admitted" if admitted else "native_success_pending_pack" if any(a["native_success"] for a in attempts)
                       else "teacher_tried" if physical else "started_without_verdict" if attempts else "unstarted")
            totals[verdict] += 1
            for a in attempts:
                if a["physical_verdict"] and not a["native_success"]:
                    stages[a["stage"] or "no stage"] += 1
            cases.append(dict(scene=item["scene"], seed=item["seed"], branches=[Path(p).parent.name for p in item["origins"]],
                              original_entry=item["entry"], status=verdict, queue_status=receipt.get("status"), attempts=attempts))
        result[path.parent.name] = dict(failed_trajectories=len(entries), by_status=dict(totals),
                                        failed_attempts_by_stage=dict(stages), cases=cases)
    return dict(time=datetime.now().astimezone().isoformat(timespec="seconds"), rounds=result)


if __name__ == "__main__":
    target = OUT / "recovery-audit.json"
    report = inventory()
    target.with_suffix(".partial").write_text(json.dumps(report, indent=2))
    target.with_suffix(".partial").replace(target)
    for label, info in report["rounds"].items():
        print(label, info["by_status"], info["failed_attempts_by_stage"])
