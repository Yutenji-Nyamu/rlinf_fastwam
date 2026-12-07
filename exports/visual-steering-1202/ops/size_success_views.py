"""Build raw and guided LeRobot views of the same successful, fully observed rollout."""
from io import BytesIO
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image

from size_dev_recovery import ARMS, NAMES, raw_root, read, save, source_data


def replay_images(scene, destination):
    """Recover dense observations from older chunk-only recordings, verifying every executed action."""
    import os
    from robots.robotwin.env_server import make_env
    initial,rows,actions=source_data(scene,expected_success=True)
    seed=initial["seed"]
    env=make_env(initial["task"],"demo_clean",seed,os.environ["ROBOTWIN_ASSETS_PATH"],initial["limit"])
    destination.parent.mkdir(parents=True,exist_ok=True)
    pending=destination.with_suffix(".partial.zip")
    try:
        env.reset(env_idx=[0],env_seeds=[seed])
        sub=env._sub_env(0)
        task=sub.task
        if env._episode_status(sub)["actual_seed"]!=seed:
            raise ValueError("Exact replay seed unavailable")
        env.set_task_language(initial["goal"])
        block_poses=lambda:np.asarray([getattr(task,f"block{i}").get_pose().p for i in (1,2,3)])
        initial_drift=float(np.abs(block_poses()-initial["xyz"]).max())
        worst_xyz,worst_q=initial_drift,0.
        chunk_frames={json.loads(line)["start"] for line in (scene/"chunks.jsonl").read_bytes().splitlines()}
        max_rgb_mae=0.
        with zipfile.ZipFile(pending,"w",allowZip64=True) as stream:
            for t,action in enumerate(actions):
                obs=task.get_obs()["observation"]
                if t in chunk_frames:
                    with np.load(scene/f"input-{t:04}.npz",allow_pickle=False) as data:
                        mae=float(np.abs(data["head"].astype(np.int16)-obs["head_camera"]["rgb"]).mean())
                    max_rgb_mae=max(max_rgb_mae,mae)
                for name,camera in (("head","head_camera"),("left_wrist","left_camera"),("right_wrist","right_camera")):
                    with stream.open(f"{t}/{name}.png","w") as image:
                        Image.fromarray(obs[camera]["rgb"]).save(image,format="PNG",compress_level=1)
                task.take_action(action.astype(np.float64),action_type="qpos")
                worst_xyz=max(worst_xyz,float(np.abs(block_poses()-rows[t,1:10].reshape(3,3)).max()))
                worst_q=max(worst_q,float(np.abs(np.asarray(env._robot_state(sub)["qpos_target14"])-rows[t,18:]).max()))
                if bool(task.eval_success)!=(t==len(actions)-1) or worst_xyz>.002 or worst_q>.002 or max_rgb_mae>1:
                    raise ValueError(f"Replay diverged at {t}: xyz={worst_xyz}, qpos={worst_q}, image={max_rgb_mae}")
        pending.replace(destination)
        save(destination.with_suffix(".replay.json"),dict(frames=len(actions),native_success=True,
             max_xyz_drift_m=worst_xyz,max_qpos_error=worst_q,max_chunk_head_rgb_mae=max_rgb_mae))
    finally:
        env.offload(clear_cache=True)
        pending.unlink(missing_ok=True)


def point(camera, xyz):
    v = np.asarray(camera["extrinsic_cv"])[:3] @ np.r_[xyz,1.]
    p = np.asarray(camera["intrinsic_K"]) @ v
    return (p[:2]/p[2]).tolist() if p[2]>0 else None


def grasp_intervals(initial, rows):
    """Label only a closed hand accompanied by the unique object it actually carried."""
    xyz=np.concatenate(([initial["xyz"]],rows[:,1:10].reshape(-1,3,3)))
    intervals=[]
    for a,arm in enumerate(ARMS):
        tcp=np.vstack((initial["tcp"][arm],rows[:,10+3*a:13+3*a]))
        grip=np.r_[initial["initial_qpos"][6+7*a],rows[:,16+a]]
        closed=grip<=.5
        starts=np.flatnonzero(~closed[:-1] & closed[1:])+1
        releases=np.flatnonzero(closed[:-1] & ~closed[1:])+1
        previous=0
        for close in starts:
            ends=releases[releases>close]
            if not ends.size:
                break
            release=int(ends[0])
            sample=xyz[close:release]
            offset=xyz[max(0,close-1)]
            moved=(sample[:,:,2]-offset[:,2]>.025) | (np.linalg.norm(sample-offset,axis=2)>.045)
            near=np.linalg.norm(sample-tcp[close:release,None,:],axis=2)<.075
            observed=np.flatnonzero(np.count_nonzero(near & moved,axis=0)>=3)
            if len(observed)==1:
                obj=int(observed[0])
                # Find the final uninterrupted approach near the object's pre-grasp location.
                start=max(previous,int(close)-100)
                outside=np.flatnonzero(np.linalg.norm(tcp[start:close]-offset[obj],axis=1)>.17)
                if outside.size:
                    start+=int(outside[-1])+1
                start=min(start,int(close)-1)
                settled=xyz[min(len(rows),release+5),obj]
                final=np.linalg.norm(settled[:2]-xyz[-1,obj,:2])<.025 and abs(settled[2]-xyz[-1,obj,2])<.025
                destination=("left","middle","right")[obj]+" position of the row" if final else "indicated intermediate position"
                source=point(initial["camera"],offset[obj])
                target=point(initial["camera"],settled)
                if source is not None and target is not None:
                    intervals.append(dict(arm=arm,block=NAMES[obj],start=start,close=int(close),release=release,
                                          source=source,target=target,destination=destination))
            previous=release
    return intervals


def guidance_at(t,intervals):
    points, phrases=[],[]
    for g in intervals:
        if not g["start"]<=t<g["release"]:
            continue
        arm,block=g["arm"],g["block"]
        if t<g["close"]:
            points.append(dict(kind="source",arm=arm,uv=g["source"]))
            phrases.append(f"Grasp the {block} block with the {arm} gripper.")
        else:
            phrases.append(f"Move the {block} block with the {arm} gripper to the {g['destination']} and release it.")
        points.append(dict(kind="target",arm=arm,uv=g["target"]))
    return dict(schema="gr00t2-points-v1",event_points=points,frame_id=t), " ".join(phrases)


def build(source, case, identity, archive=None):
    from recovery_to_lerobot import convert
    from visual_guidance import render_guidance
    receipt=case/"accepted-views.json"
    if receipt.exists():
        return read(receipt)
    initial,rows,actions=source_data(source,expected_success=True)
    n=len(rows)
    intervals=grasp_intervals(initial,rows)
    stage=case/f"views-{time.time_ns()}"
    stage.mkdir(parents=True)
    save(stage/"grasp-labels.json",intervals)
    record={}
    with zipfile.ZipFile(archive or source/"observations.zip") as images:
        if len(images.namelist())!=3*n:
            raise ValueError("Success is missing pre-action images")
        for key in ("raw","marked"):
            export=stage/f"{key}-export"
            export.mkdir()
            spans=[]
            last_label=None
            with (export/"samples.jsonl").open("w",encoding="utf8") as stream:
                for t in range(n):
                    guide,detail=guidance_at(t,intervals) if key=="marked" else (None,"")
                    state=initial["initial_qpos"] if t==0 else rows[t-1,18:].tolist()
                    text=initial["goal"]+("\nCurrent instruction: "+detail if detail else "")
                    if detail:
                        if detail==last_label:
                            spans[-1][1]=t+1
                        else:
                            spans.append([t,t+1])
                    last_label=detail
                    row={"frame_index":t,"observation.state":state,"action":actions[t].tolist(),"phase":"policy",
                         "training_text":text,"guidance":guide,"episode_status_after_action":{"eval_success":t==n-1}}
                    stream.write(json.dumps(row,allow_nan=False)+"\n")
            def load_image(row,column):
                name={"high":"head","left_wrist":"left_wrist","right_wrist":"right_wrist"}[column.split("cam_")[-1]]
                with Image.open(BytesIO(images.read(f"{row['frame_index']}/{name}.png"))) as im:
                    rgb=np.asarray(im.convert("RGB"))
                if name=="head" and row["guidance"] and row["guidance"]["event_points"]:
                    return render_guidance(rgb,row["guidance"])
                return rgb
            save(export/"episode.json",dict(task_name=initial["task"],seed=initial["seed"],native_success=True,
                                          frames=n,supervision="policy_success",origin=str(source)))
            dest=stage/key
            if key=="marked" and not spans:
                continue
            convert(export,raw_root(),dest,supervision="policy_success",load_rgb=load_image)
            record[key]=dict(root=str(dest),scene=identity,offset=0,spans=spans if key=="marked" else [[0,n]],
                             origin=str(source),seed=initial["seed"])
    save(receipt,record)
    return record


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("replay","pack"))
    parser.add_argument("scene",type=Path)
    parser.add_argument("case",type=Path)
    parser.add_argument("identity")
    args=parser.parse_args()
    archive=args.scene/"observations.zip"
    if not archive.is_file():
        archive=args.case/"observations.zip"
    if args.operation=="replay":
        replay_images(args.scene,archive)
    else:
        build(args.scene,args.case,args.identity,archive)
