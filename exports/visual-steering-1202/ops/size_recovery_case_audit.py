"""Read the executed stages of size-ranking recoveries without replaying any physics."""
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from size_runtime import OUT


def read(path):
    return json.loads(path.read_bytes())


def geometry(path, stage):
    arm=stage.get("arm")
    with np.load(path,allow_pickle=False) as data:
        scene=json.loads(data["scene_points_json"].tobytes())
        positions=np.array([scene[f"block{i}"]["pose_wxyz"][:3] for i in (1,2,3)])
        tcp=np.ravel(data[arm+"_tcp_pose"])[:3]
        return dict(xyz=positions.round(4).tolist(),tcp=tcp.round(4).tolist(),
                    grip=round(float(np.ravel(data[arm+"_gripper"])[0]),3))


def stages(attempt):
    base=attempt/"native_steps"/"teacher"
    trace=base/"steps.jsonl"
    if not trace.exists():
        return []
    lines=[json.loads(line) for line in trace.read_bytes().splitlines() if line]
    names=("large","middle","small")
    result=[]
    for (stage,arm,name),group in groupby(lines,key=lambda r:(r["stage"],r["arm"],r["block"])):
        frames=list(group)
        begin,end=frames[0],frames[-1]
        first=geometry(base/begin["arrays"],begin)
        last=geometry(base/end["arrays"],end)
        i=names.index(name)
        delta=np.array(last["xyz"])-first["xyz"]
        result.append(dict(stage=stage,arm=arm,block=name,n=len(frames),first=first,last=last,
            block_dz_cm=round(float(delta[i,2]*100),1),
            largest_other_displacement_cm=round(float(max(np.linalg.norm(delta[j])*100 for j in range(3) if j!=i)),1)))
    return result


def main():
    out=[]
    meta=read(OUT/"feedback/base/inputs.json")
    for item in meta["items"]:
        if item["success"]:
            continue
        case=OUT/"feedback/cases"/item["scene"]
        summary=read(case/"outcome.json") if (case/"outcome.json").is_file() else {}
        if not summary:
            continue
        row=dict(seed=item["seed"],branch=Path(item["origins"][0]).parent.name,scene=item["scene"],
                 prefix=item["entry"]["prefix"],status=summary["status"],attempts=[])
        for attempt in sorted(case.glob("attempt-*")):
            replay=attempt/"replay.json"
            if not replay.is_file():
                continue
            review=read(attempt/"case-review.json") if (attempt/"case-review.json").is_file() else {}
            observed=read(replay)
            groups=stages(attempt)
            actual=review.get("actual_steps",sum(g["n"] for g in groups))
            a=dict(attempt=attempt.name,native_success=(attempt/"native-success.json").is_file(),
                   replay_drift_mm=round(1000*observed["max_block_drift_m"],2),replayed_q_error=observed["max_qpos_error"],
                   teacher_steps=actual,reason=review.get("reason"),failed_stage=review.get("stage"),stages=groups,
                   review=review,agent_plan=read(attempt/"case-plan.json") if (attempt/"case-plan.json").exists() else None)
            if review:
                a["wrong_x_order"]=(np.diff(np.asarray(review["intervention_xyz"])[:,0])<=0).tolist()
            row["attempts"].append(a)
        out.append(row)
    dest=OUT/"recovery-case-audit.json"
    dest.write_text(json.dumps(out,indent=2))
    for r in out:
        a=r["attempts"][-1] if r["attempts"] else None
        if a:
            print(r["branch"],r["seed"],r["status"],len(r["attempts"]),a["teacher_steps"],
                  str(a["reason"])[:70],[(s["stage"],s["block"],s["block_dz_cm"]) for s in a["stages"][-4:]])


if __name__=="__main__":
    main()
