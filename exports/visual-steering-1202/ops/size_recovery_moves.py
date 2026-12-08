"""Reconstruct executed object operations and inspect the actual intervention state for remaining cases."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def confirmed_moves(entry):
    trial = Path(entry["root"]).parents[1]
    witness = read(trial/"native-success.json")
    rows = [json.loads(line) for line in (trial/"native_steps/teacher/steps.jsonl").read_bytes().splitlines()]
    if not witness["native_success"] or not rows[-1]["episode_status"]["eval_success"]:
        raise ValueError(f"No successful native endpoint in {trial}")
    groups = []
    for key, run in groupby(rows, key=lambda r:(r["arm"],r["block"],r["stage"],r["instruction"])):
        seq = list(run)
        if key[2] in ("grasp_actor","place_actor"):
            groups.append(dict(arm=key[0],block=key[1],stage=key[2],temporary="temporary" in key[3],
                               start=seq[0]["before_action_count"],end=seq[-1]["before_action_count"]+1))
    single_grasp={}
    if all(r["stage"]=="grasp_actor" and (r["arm"],r["block"])==(rows[0]["arm"],rows[0]["block"]) for r in rows):
        arm,block=rows[0]["arm"],rows[0]["block"]
        name="block"+str(("large","middle","small").index(block)+1)
        openings,heights=[],[]
        for r in rows:
            with np.load(trial/"native_steps/teacher"/r["arrays"],allow_pickle=False) as f:
                openings.extend((float(f[arm+"_gripper"]),float(f["after_"+arm+"_gripper"])))
                heights.append(json.loads(f["scene_points_json"].tobytes())[name]["pose_wxyz"][2])
        single_grasp=dict(arm=arm,block=block,minimum_open=min(openings),
                          height_range_mm=round(1000*(max(heights)-min(heights)),2))
    return dict(prefix=witness["prefix"],actions=len(rows),stages=groups,single_grasp=single_grasp,
                failed_lifts=[json.loads(s) for s in (trial/"failed-lifts.jsonl").read_bytes().splitlines()]
                if (trial/"failed-lifts.jsonl").exists() else [])


def inspect_entry(source, step):
    """Describe geometry only. Simulator contact is deliberately not inferred from TCP proximity."""
    init = np.asarray(read(source/"initial.json")["xyz"])
    with np.load(source/"scorer.npz",allow_pickle=False) as f:
        trace = f["step_xyz_tcp_grip_qpos"]
    if step < 5:
        return {}
    xyz = trace[step-5:step,1:10].reshape(5,3,3)
    if trace[step-1,0] != step:
        raise ValueError(f"Frame mismatch in {source}")
    tcp = trace[step-1,10:16].reshape(2,3)
    grippers = trace[step-1,16:18]
    blocks = ("large","middle","small")
    stacked = []
    for upper in range(3):
        for lower in range(3):
            if upper == lower:
                continue
            separation=np.linalg.norm(xyz[:,upper,:2]-xyz[:,lower,:2],axis=1)
            rise=xyz[:,upper,2]-init[upper,2]
            near_closed_hand=(np.linalg.norm(tcp-xyz[-1,upper],axis=1)<.065) & (grippers<.65)
            if (separation.max()<.030 and rise.min()>.025 and
                    (xyz[:,upper,2]-xyz[:,lower,2]).min()>.025 and
                    np.abs(xyz[:,lower,2]-init[lower,2]).max()<.016 and
                    np.linalg.norm(xyz[-1]-xyz[0],axis=1)[upper]<.003 and not near_closed_hand.any()):
                stacked.append(dict(upper=blocks[upper],lower=blocks[lower],
                                    xy_mm=round(1000*float(separation[-1]),1),rise_mm=round(1000*float(rise[-1]),1)))
    return dict(step=step,stack_candidates=stacked)


def terminal_tests(source):
    with np.load(source/"scorer.npz",allow_pickle=False) as f:
        row=f["step_xyz_tcp_grip_qpos"][-1]
    xy=row[1:10].reshape(3,3)[:,:2]
    dx,dy=np.diff(xy,axis=0).T
    tests={"order":bool(np.all(dx>0)), "gap":bool(np.all(np.abs(dx)<.13)),
           "row":bool(np.all(np.abs(dy)<.03)), "grip":bool(np.all(row[16:18]>.8))}
    return [key for key,passed in tests.items() if not passed]


def release_evidence(source):
    with np.load(source/"scorer.npz",allow_pickle=False) as f:
        rows=f["step_xyz_tcp_grip_qpos"][-25:]
    xyz=rows[:,1:10].reshape(-1,3,3)
    initial=np.asarray(read(source/"initial.json")["xyz"])
    dx,dy=np.diff(xyz[:,:,:2],axis=1).transpose(2,0,1)
    return dict(last_step=int(rows[-1,0]),steps_observed=len(rows),
                row_ok_every_step=bool(np.all((dx>0)&(dx<.13)&(abs(dy)<.03))),
                height_above_reset_mm=np.round(1000*(xyz[-1,:,2]-initial[:,2]),1).tolist(),
                max_drift_mm=np.round(1000*np.linalg.norm(xyz-xyz[0],axis=2).max(axis=0),1).tolist(),
                grip_latest=rows[-1,16:18].tolist())


def held_release_entry(source, entry):
    """Prefer the recorded final hold only when row geometry is already correct."""
    if entry.get("reason") == "held_at_policy_endpoint" or terminal_tests(source) != ["grip"]:
        return entry
    evidence = release_evidence(source)
    if max(evidence["height_above_reset_mm"]) < 25 or min(evidence["grip_latest"]) >= .65:
        return entry
    step = evidence["last_step"]
    return dict(prefix=step, observed_step=step, reason="held_at_policy_endpoint",
                original_monitor_prefix=entry["prefix"], monitor_entry=entry)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("round",type=Path)
    a.add_argument("output",type=Path)
    args=a.parse_args()
    done, waiting = [], []
    index=read(args.round/"inputs.json")
    agreement=Counter()
    for item in index["items"]:
        outcomes={}
        for path in item["origins"]:
            issues=terminal_tests(Path(path))
            agreement["matched" if (not issues)==item["success"] else "unmatched"]+=1
            outcomes[path]=issues
        if item["success"]:
            continue
        case=args.round.parent/"cases"/item["scene"]/"feedback.json"
        feedback=read(case) if case.is_file() else {}
        source=Path(item["origins"][0])
        base=dict(scene=item["scene"],seed=item["seed"],branch=source.parent.name,
                  endpoint_issues=outcomes[str(source)])
        if feedback.get("status")=="recovered":
            done.append({**base,**confirmed_moves(feedback["pools"]["recovery"])})
        else:
            plan=item["entry"]
            if base["endpoint_issues"]==["grip"]:
                base["release_evidence"]=release_evidence(source)
            waiting.append({**base,"reason":plan["reason"],**inspect_entry(source,plan["prefix"])})
    staged=[r["seed"] for r in done if any(s["temporary"] and s["stage"]=="place_actor" for s in r["stages"])]
    repeat=[r["seed"] for r in done if any(v>1 for v in Counter(s["block"] for s in r["stages"]
                                                            if s["stage"]=="grasp_actor").values())]
    regrasp=[r["seed"] for r in done if any(s["stage"]=="grasp_actor" and p["stage"]=="place_actor"
             and s["block"]==p["block"] and s["start"]>=p["end"] for s in r["stages"] for p in r["stages"])]
    report=dict(admitted=done,pending=waiting,endpoint_native_agreement=dict(agreement),
                temporary_placement_seeds=staged,repeated_grasp_stage_seeds=repeat,
                grasp_after_placement_seeds=regrasp)
    args.output.write_text(json.dumps(report,indent=2))
    print("temporary",staged,"repeated grasp stages",repeat,"grasp after placement",regrasp)
    print("pending geometry",[(r["branch"],r["seed"],r["step"],r["stack_candidates"]) for r in waiting if r.get("stack_candidates")])
    print("original endpoint agreement",dict(agreement))


if __name__=="__main__":
    main()
