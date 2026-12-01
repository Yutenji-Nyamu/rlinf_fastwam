"""Compare contact outcomes and the native task/solver poses exposed before each reward."""
import json
from pathlib import Path

import numpy as np


def angle(a,b):
    a=np.asarray(a,dtype=np.float64)
    b=np.asarray(b,dtype=np.float64)
    den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    if np.any(den<1e-12) or not np.all(np.isfinite(den)):
        raise ValueError("Invalid pose quaternion")
    return np.degrees(2*np.arccos(np.clip(abs(np.sum(a*b,axis=-1))/den,0,1)))


def summary(values):
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite pose")
    return dict(max=float(np.max(values)),p99=float(np.percentile(values,99)))


def local_rotation(q):
    # Remove fixed parent-frame orientation by computing inverse(q[0]) * q[t].
    w, v = q[0,...,:1], -q[0,...,1:]
    t, u = q[...,:1], q[...,1:]
    return np.concatenate((w*t-(v*u).sum(axis=-1,keepdims=True),w*u+t*v+np.cross(v,u)),axis=-1)


def compare(root,gpu):
    paths=[root/f"g{gpu}-{label}"/"worker" for label in ("base","end")]
    a,b=[json.loads((p/"physx-result.json").read_bytes()) for p in paths]
    if a["layouts"]!=b["layouts"] or a["chunks"]!=b["chunks"] or a["width"]!=b["width"]:
        raise ValueError("Fixed-action comparison must use the same layouts, chunk count and width")
    if a["readouts"]["reset"]["aggregate_capacity"]!=b["readouts"]["reset"]["aggregate_capacity"]:
        raise ValueError("The two native arms used different PhysX memory capacities")
    stats={}
    for item,arm in zip((a,b),("base","end")):
        if item["actual_physics_steps"]!=item["actual_actions"]*10 or item["writeback_steps"]!=item["actual_actions"]*(10 if arm=="base" else 1):
            raise ValueError(f"Unexpected physical update count for {arm}")
        stats[arm]={k:item[k] for k in ("reset_s","step_s","actual_actions","actual_physics_steps","physics_step_s",
                                        "writeback_steps","pose_sample_s","first_step_flags")}
    exact = {}
    camera = {}
    joint_errors=[]
    with np.load(paths[0]/"physx-trace.npz") as x,np.load(paths[1]/"physx-trace.npz") as y:
        if set(x.files)!=set(y.files):
            raise ValueError("Mismatched trace arrays")
        pose_mm, pose_deg = [], []
        for name in x.files:
            a0,b0=x[name],y[name]
            if a0.shape != b0.shape:
                raise ValueError(f"Mismatched trace array dimensions for {name}")
            if name.endswith("_poses"):
                pose_mm.append(np.linalg.norm(a0[...,:3]-b0[...,:3],axis=-1)*1000)
                pose_deg.append(angle(a0[...,3:],b0[...,3:]))
            elif name.endswith("_states"):
                joint_errors.append(np.max(np.abs(a0-b0)))
            elif name.endswith("images"):
                delta=np.abs(a0.astype(np.int16)-b0.astype(np.int16))
                camera[name]=[round(float(delta[:,i].mean()),5) for i in range(delta.shape[1])] if name.endswith("wrist_images") else round(float(delta.mean()),5)
            else:
                key=name.split("_",1)[1]
                exact[key]=exact.get(key,True) and bool(np.array_equal(a0,b0))
    traces=[]
    for arm,p in zip(("base","end"),paths):
        with np.load(p/"pose-boundaries.npz") as f:
            task,phys=f["task"],f["physx"]
            usd,indices=f["usd_world"],f["usd_indices"]
        if len(task)!=stats[arm]["actual_actions"]+1 or task.shape!=phys.shape:
            raise ValueError("Missing task/solver boundary")
        phys_q=phys[...,[6,3,4,5]] # native tensor API gives xyzw; task gives wxyz.
        if usd.shape != phys[:,indices,:].shape:
            raise ValueError("Missing direct scene and solver comparison at an action boundary")
        world,world_q=phys[:,indices,:3],phys_q[:,indices]
        dist=np.linalg.norm(usd[...,:3]-world,axis=-1)*1000
        rot=angle(usd[...,3:],world_q)
        stats[arm]["usd_solver_world"]=dict(
            bodies=json.loads((p/"physx-result.json").read_bytes())["usd_labels"],
            n_positions=int(dist.size),absolute_mm=summary(dist),absolute_deg=summary(rot),
            initial_max_mm=float(dist[0].max()),initial_max_deg=float(rot[0].max()),
            displacement_mm=summary(np.linalg.norm((usd[...,:3]-usd[:1,...,:3])-(world-world[:1]),axis=-1)*1000),
            relative_rotation_deg=summary(angle(local_rotation(usd[...,3:]),local_rotation(world_q))),
            worst_position_action=int(np.unravel_index(np.argmax(dist),dist.shape)[0]),
            worst_rotation_action=int(np.unravel_index(np.argmax(rot),rot.shape)[0]))
        diff=(task[...,:3]-task[:1,...,:3]) - (phys[...,:3]-phys[:1,...,:3])
        stats[arm]["task_solver_displacement_mm"]=summary(np.linalg.norm(diff,axis=-1)*1000)
        stats[arm]["task_solver_rotation_deg"]=summary(angle(local_rotation(task[...,3:]),local_rotation(phys_q)))
        traces.append((task,phys_q,phys[...,:3]))
    common=min(len(rec[0]) for rec in traces)
    stats["matching"] = dict(exact=exact,query_camera_mae=camera, common_actions=common-1,
        max_joint_error=float(max(joint_errors)), all_lanes_pose_mm=summary(np.stack(pose_mm)),
        all_lanes_pose_deg=summary(np.stack(pose_deg)))
    for key,idx in (("task",0),("solver",2)):
        x,y=[rec[idx][:common,...,:3] for rec in traces]
        stats["matching"][key+"_action_end_mm"]=summary(np.linalg.norm(x-y,axis=-1)*1000)
    stats["matching"]["solver_action_end_degrees"]=summary(angle(*[rec[1][:common] for rec in traces]))
    with np.load(paths[0]/"position-targets.npz") as x,np.load(paths[1]/"position-targets.npz") as y:
        matched=sorted(set(x.files)&set(y.files))
        if not matched:
            raise ValueError("Missing sampled joint control targets")
        stats["matching"]["sampled_control_targets"]=dict(arrays=len(matched),
            same_samples=set(x.files)==set(y.files),max_abs=max(float(np.max(np.abs(x[k]-y[k]))) for k in matched))
    return stats


if __name__=="__main__":
    import sys
    box,gpu=Path(sys.argv[2]),int(sys.argv[3])
    (box/"matching.json").write_text(json.dumps(compare(box,gpu)))
