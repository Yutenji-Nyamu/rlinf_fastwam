"""Exercise the prospective RPent bridge on recorded actions and sensors without simulating physics."""
import argparse
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def recorded_input(policy):
    keys = ["left_gripper","right_gripper","left_tcp_pose","right_tcp_pose","qpos_target14"]
    states, actions = [], []
    for i in range(100):
        with np.load(policy / "native_steps" / "policy" / f"step-{i:06d}.npz") as z:
            if i == 0:
                k,e = z["head_intrinsic_cv"],z["head_extrinsic_cv"]
                height,width = z["head"].shape[:2]
                states.append({key:z[key] for key in keys})
            states.append({key:z["after_"+key] for key in keys})
            actions.append(z["action14"])
    camera = SimpleNamespace(get_intrinsic_matrix=lambda:k,get_extrinsic_matrix=lambda:e,
                             get_model_matrix=lambda:np.eye(4),get_width=lambda:width,get_height=lambda:height)
    return states,np.asarray(actions),camera


def run_case(native, guided, source, data, code):
    states,actions,camera=data
    task=SimpleNamespace(take_action_cnt=0)
    def replay(action, *, action_type):
        assert action_type=="qpos" and np.array_equal(action,actions[task.take_action_cnt])
        task.take_action_cnt += 1
    task.take_action=replay
    sub=SimpleNamespace(task=task,lock=nullcontext())
    def status(*unused):
        return {"eval_success":False,"take_action_cnt":task.take_action_cnt,"step_lim":1200}
    facade=SimpleNamespace(_sub_env=lambda idx:sub,_episode_status=status,_get_camera=lambda sub,name:camera,
                           _robot_state=lambda sub:states[task.take_action_cnt],record_metrics=False,
                           venv=SimpleNamespace(get_obs=lambda:None),_extract_obs_image=lambda obs:None)
    env=SimpleNamespace(last_info={"robot_state":states[0]},terminated=False,truncated=False)
    def act(**kwargs):
        start=task.take_action_cnt
        *_,info=native.chunk_step(facade,actions[start:start+50])
        env.last_info=info[0]
        return SimpleNamespace(data={"executed_steps":len(info[0]["per_step"])})
    tools=guided(SimpleNamespace(status=status,env=env,pi05_act=act))
    tools.register_monitor(code=code,name="check-first-close")
    result=tools.run_monitored_policy(instruction="pick the block at the disc",guidance={"event_points":[source]},
                                      max_chunks=2).data
    return {k:result[k] for k in ("trigger","monitor_decision","monitor_checks","executed_steps")}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("rpent","inference","policy","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    sys.path.insert(0,str(args.rpent))
    os.environ["RPENT_VISUAL_STAGE_TOOLS"]="1"
    os.environ.pop("RPENT_RECOVERY_RECORD_DIR",None)
    data=recorded_input(args.policy)
    code=(args.inference/"size_grasp_guard.py").read_text()
    original=json.loads((args.policy/"chunk-000.json").read_text())["request"]["guidance"]["event_points"][0]
    assert original["kind"]=="source"
    # The independently reviewed centre of the block actually first carried in seed 100062.
    actual={"arm":"right","kind":"source","uv":[203*4/3,90*4/3]}
    with tempfile.TemporaryDirectory() as work:
        dest=Path(work)/"robots/robotwin"
        dest.mkdir(parents=True)
        for name in ("agent_tools.py","rlinf_env.py"):
            shutil.copyfile(args.rpent/"robots/robotwin"/name,dest/name)
        subprocess.run(["git","apply",str(args.inference/"size_grasp_feedback.patch")],cwd=work,check=True)
        native=module("size_review_native",dest/"rlinf_env.py").RoboTwinAgentEnv
        guided=module("size_review_stage",dest/"agent_tools.py").GuidedStageTools
        result={}
        for name,click,enabled in (("issued",original,True),("matched_replay_control",actual,True),
                                   ("callback_disabled",original,False)):
            os.environ["RPENT_GRASP_LOCATION_FEEDBACK"]="1" if enabled else "0"
            result[name]=run_case(native,guided,click,data,code)
    assert result["issued"]["trigger"]=="monitor"
    assert all(result[k]["trigger"]=="run_budget" for k in ("matched_replay_control","callback_disabled"))
    assert all(r["executed_steps"]==100 and r["monitor_checks"]==2 for r in result.values())
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
