"""Probe official single-arm place paths from a recorded held cube, without loading any renderers."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

from size_runtime import AP, B, environment


def run(folder):
    import numpy as np
    import sapien.core as sapien
    import transforms3d as t3d
    import yaml
    from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
    from robotwin.assets import load_curobo_config
    from robotwin.envs._base_task import Base_Task
    from robotwin.envs.robot.robot import Robot
    from robotwin.envs.robot.planner import CuroboPlanner
    from robotwin.envs.utils import ArmTag
    from size_dev_recovery import read, save
    from size_dev_teacher import NAMES, temporary_slots

    review=read(folder/"case-review.json")
    phase=review["stage"]
    i,arm=NAMES.index(phase["block"]),phase["arm"]
    path=max((folder/"native_steps/teacher").glob("step-*.npz"))
    with np.load(path,allow_pickle=False) as z:
        actor=json.loads(z["scene_points_json"].tobytes())[f"block{i+1}"]
        wrist=z[f"{arm}_eef_pose"].tolist()
        joints=z["arm_qpos_real12"].reshape(2,6)[0 if arm=="left" else 1].copy()
    pose=sapien.Pose(actor["pose_wxyz"][:3],actor["pose_wxyz"][3:])
    # RoboTwin create_box defines its bottom functional frame as Rx(pi).
    bottom=sapien.Pose(actor["points"]["functional:0"],t3d.quaternions.qmult(pose.q,[0,1,0,0]))
    cube=SimpleNamespace(get_pose=lambda:pose,get_functional_point=lambda _idx,_kind:bottom)
    robot=Robot.__new__(Robot)
    embodiment=Path(os.environ["ROBOTWIN_ASSETS_PATH"])/"assets/embodiments/aloha-agilex"
    config=yaml.safe_load((embodiment/"config.yml").read_text())
    setattr(robot,arm+"_gripper_bias",config["gripper_bias"])
    setattr(robot,arm+"_inv_delta_matrix",np.linalg.inv(config["delta_matrix"]))
    setattr(robot,"get_"+arm+"_ee_pose",lambda:wrist)
    base=config["robot_pose"][0]
    planner=CuroboPlanner.__new__(CuroboPlanner)
    planner.robot_origion_pose=sapien.Pose(base[:3],base[3:])
    planner.active_joints_name=config["arm_joints_name"][0 if arm=="left" else 1]
    planner.all_joints=planner.active_joints_name
    description=load_curobo_config(str(embodiment),arm)
    planner.frame_bias=description["planner"]["frame_bias"]
    world={"cuboid":{"table":{"dims":[.7,2,.04],"pose":[base[1],0,.74-base[2],1,0,0,0]}}}
    planner.motion_gen=MotionGen(MotionGenConfig.load_from_robot_config(
        description,world,interpolation_dt=1/250,num_trajopt_seeds=1))
    task=Base_Task.__new__(Base_Task)
    task.plan_success=True
    task.robot=robot
    def plan(target,start):
        native=robot._trans_from_end_link_to_gripper(target,arm_tag=arm)
        return planner.plan_path(np.asarray(start,dtype=np.float32),native,arms_tag=arm)
    baseline=plan(wrist,joints)
    targets=np.column_stack((review["target_xyz"],np.tile([0.,1.,0.,0.],(3,1))))
    xyz=np.array(review["current_xyz"])
    original=np.array(review["initial_xyz"])
    candidates=list(temporary_slots(i,xyz,original,targets,arm))
    original_slot=np.r_[phase["target_xyz"],[0.,1.,0.,0.]]
    points=[original_slot]+[s for s in candidates if np.linalg.norm(s[:2]-original_slot[:2])>.015]
    rows=[]
    for slot in points:
        for orientation in ("align","free"):
            goals=[task.get_place_pose(cube,ArmTag(arm),slot.tolist(),constrain=orientation,
                   functional_point_id=0,pre_dis=offset) for offset in (.09,.02)]
            first=plan(goals[0],joints)
            follow=(plan(goals[1],first["position"][-1]) if str(first["status"])=="Success" else None)
            rows.append(dict(slot=slot[:3].tolist(),orientation=orientation,
                        pre=goals[0],release=goals[1],pre_status=str(first["status"]),
                        release_status=str(follow["status"]) if follow else None))
    report=dict(arm=arm,block=phase["block"],source_frame=path.name,current_wrist=wrist,current_joints=joints.tolist(),
                current_pose_status=str(baseline["status"]),queries=rows)
    save(folder/"recorded-placement-probe.json",report)
    print(json.dumps([dict(slot=r["slot"][:2],orientation=r["orientation"],pre=r["pre_status"],
                     drop=r["release_status"]) for r in rows]),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--gpu",type=int,choices=(5,6),required=True)
    cli.add_argument("--worker",action="store_true")
    args=cli.parse_args()
    if not args.worker:
        os.chdir(B/"rpent")
        os.execve(AP,[AP,"-uB",str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],environment(args.gpu))
    run(args.folder)
