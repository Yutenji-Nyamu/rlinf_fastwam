"""Offline geometry/API test on a real failed teacher. No credentials, inference, planner or robot."""
import argparse
import inspect
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import numpy as np
from size_dev_teacher import NAMES, next_placement


def check(folder):
    from robotwin.envs._base_task import Base_Task
    from robots.robotwin.expert_stages import native_stage
    case=json.loads((folder/"case-review.json").read_bytes())
    replay=json.loads((folder/"replay.json").read_bytes())
    xyz=np.array(case["intervention_xyz"])
    original=np.array(case["initial_xyz"])
    middle=np.asarray(case["middle_slot_at_intervention"])
    # The policy replay retained the exact active goal (middle) and the anchored small block.
    # Large-minus-middle x comes from the native sampler's ranges [-.1,-.09] and [.01,.02].
    candidates=[]
    for delta in (-.12,-.11,-.10):
        targets=np.tile(np.r_[middle,[0.,1.,0.,0.]],(3,1))
        targets[0,0]+=delta
        targets[2,0]=xyz[2,0]
        coords=xyz.copy()
        sequence=[]
        while len(sequence)<4:
            movement=next_placement(coords,original,targets,[2,1,0])
            if movement is None:break
            idx,pose,temporary=movement
            sequence.append({"block":NAMES[idx],"target":"temporary" if temporary else "final","xy":pose[:2].tolist()})
            coords[idx,:2]=pose[:2]
        assert [(p["block"],p["target"]) for p in sequence]==[("middle","temporary"),("large","final"),("middle","final")]
        candidates.append(sequence)

    # Exercise the installed official action constructor through the real native_stage adapter.
    # The callback ends before IK. This authenticates argument routing; plans require the simulator.
    class PlanningBoundary(Exception): pass
    actor=SimpleNamespace(get_pose=lambda:None)
    task=SimpleNamespace(plan_success=True,block2=actor)
    received={}
    def on_plan(obj,arm_tag,pre_dis,target_dis,contact_point_id):
        assert obj is actor and str(arm_tag)=="left" and contact_point_id==[0]
        received.update(arm=str(arm_tag),contact_point_id=contact_point_id,pre_grasp_m=pre_dis)
        raise PlanningBoundary
    task.choose_grasp_pose=on_plan
    task.grasp_actor=MethodType(Base_Task.grasp_actor,task)
    try:native_stage(task,"left","grasp_actor",actor="block2",options={"pre_grasp_dis":.09,"contact_point_id":[0]})
    except PlanningBoundary:pass
    assert received
    pose=[*candidates[1][0]["xy"],middle[2],0,1,0,0]
    inspect.signature(Base_Task.place_actor).bind(task,actor,arm_tag="left",target_pose=pose,
               functional_point_id=0,pre_dis=.09,dis=.02,constrain="align")
    return dict(seed=370002,original_native_success=False,original_executed_actions=1200,trigger_step=675,
         intervention_step=625,max_replay_block_drift_m=replay["max_block_drift_m"],
         max_replay_qpos_error=replay["max_qpos_error"],first_teacher_executed_actions=case["actual_steps"],
         first_teacher_result="CuRobo failed on constrained approach to middle block with left arm",
         observation_step=case["image_step"],observed_case="large and middle occupy each other's destinations",
         desk_review="stage middle away, place large, then place middle; one possible contact ID 0",
         server_case_model={"model":"gpt-6.1-terra","effort":"medium","timeout_seconds":95,"reply":None,
                            "retry":"not executed after automatic approval rejection"},
         geometry={"x_coordinates_at_intervention":xyz[:,0].tolist(),"sampled_large_goal_x_bounds":[middle[0]-.12,middle[0]-.10],
                   "geometry_only_sequence_at_midpoint":candidates[1],"same_order_at_both_bounds":True},
         official_grasp_input_verified=received,official_place_signature_verified=True,
         revised_robot_motion_executed=False,admitted_to_training=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path)
    args=p.parse_args()
    print(json.dumps(check(args.case),indent=2))
