"""Summarize the completed native frozen-policy crossover and zero-action control."""
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def compare(rows, first, second):
    pairs=[(rows[first][idx],rows[second][idx]) for idx in sorted(rows[first])]
    return dict(gain=sum(not a["success"] and b["success"] for a,b in pairs),
                loss=sum(a["success"] and not b["success"] for a,b in pairs),
                same_steps=sum(a["actions"]==b["actions"] for a,b in pairs),
                median_change_in_actions=median(b["actions"]-a["actions"] for a,b in pairs))


def first_observation(root,gpu,arm):
    path=root/f"g{gpu}-{arm}"/"worker/query-inputs-and-actions.npz"
    with np.load(path,allow_pickle=False) as data:
        return {key:data["0-"+key] for key in ("main_images","wrist_images","states","actions","noise")}


def inputs(first,second):
    image={}
    for key in ("main_images","wrist_images"):
        delta=np.abs(first[key].astype(np.int16)-second[key].astype(np.int16))
        image[key]=[float(delta[:,i].mean()) for i in range(2)] if key=="wrist_images" else float(delta.mean())
    arms=[0,1,2,3,4,5,7,8,9,10,11,12]
    err=first["actions"][:,:,arms]-second["actions"][:,:,arms]
    return dict(image_mae=image,arm_rms_deg=float(np.rad2deg(np.sqrt(np.mean(err**2)))),
                same_noise=bool(np.array_equal(first["noise"],second["noise"])),
                robot_state_mae=float(np.abs(first["states"]-second["states"]).mean()))


def main():
    root=Path.home()/"deployment-20261201/dojo-pose-policy56"
    finished=json.loads((root/"comparison.json").read_text())
    rows={}; out={"arms":{},"first_query":{}}
    for arm in ("base","repeat","end"):
        copies=[json.loads((root/f"g{g}-{arm}/worker/result.json").read_text()) for g in (5,6)]
        rows[arm]={r["layout"]:r for half in copies for r in half["rows"]}
        episodes=list(rows[arm].values())
        timings=finished["arms"][arm]["gpu_times"]
        out["arms"][arm]=dict(success=sum(r["success"] for r in episodes),n=len(episodes),
            bottles=mean(r["bottles"] for r in episodes),
            reached=[sum(r["bottles"]>=i for r in episodes) for i in range(1,5)],
            total_active_actions=sum(r["actions"] for r in episodes),
            timings={g:{k:v[k] for k in ("wall_s","reset_s","act_s")} for g,v in timings.items()},
            physics={g:{k:v["physics"][k] for k in ("actions","physics_steps","pose_writes","physics_s")} for g,v in timings.items()})
    out["paired"]={name:compare(rows,a,b) for name,a,b in (("original_repeat","base","repeat"),
                       ("candidate_vs_original","base","end"),("candidate_vs_repeat","repeat","end"))}
    for g in (5,6):
        a,r,b=(first_observation(root,g,l) for l in ("base","repeat","end"))
        out["first_query"][g]=dict(original_repeat=inputs(a,r),candidate=inputs(a,b))
    print(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    main()

