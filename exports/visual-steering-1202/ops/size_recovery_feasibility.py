"""Compare official grasp planning from the real and reset arm joints at the same cube pose."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import os

import numpy as np
from size_dev_recovery import NAMES, read, save, source_data
from size_runtime import OUT


def reachable(task, cube, side, qpos):
    from robotwin.envs.utils import ArmTag
    robot=task.robot
    tag=ArmTag(side)
    choose=side+"_plan_multi_path"
    current=getattr(robot,choose)
    info=Counter()
    def query(poses,*args,**kwargs):
        if qpos is not None:
            kwargs["last_qpos"]=qpos
        result=current(poses,*args,**kwargs)
        info["candidate_poses"]+=len(result["status"])
        info["planned_poses"]+=sum(str(s)=="Success" for s in result["status"])
        return result
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(robot,choose,query))
        planner=getattr(robot,side+"_planner",None)
        engine=getattr(planner,"motion_gen_batch",None)
        if engine is not None:
            native=engine.plan_batch
            def record(start,goal,config):
                try:
                    result=native(start,goal,config)
                except Exception as exc:
                    info["exception_"+type(exc).__name__+": "+str(exc)[:145]]+=1
                    raise
                info[str(getattr(result,"status",None))]+=1
                return result
            hooks.enter_context(patch.object(engine,"plan_batch",record))
        before,goal=task.choose_grasp_pose(cube,tag,pre_dis=.09)
    return dict(has_pose=before is not None and goal is not None,counts=dict(info))


def run(seed,name):
    from robots.robotwin.env_server import make_env
    items=read(OUT/"feedback/base/inputs.json")["items"]
    item=next(i for i in items if i["seed"]==seed and not i["success"] and Path(i["origins"][0]).parent.name=="A")
    initial,rows,actions=source_data(Path(item["origins"][0]))
    env=make_env("blocks_ranking_size","demo_clean",seed,os.environ["ROBOTWIN_ASSETS_PATH"],4000)
    try:
        env.reset(env_idx=[0],env_seeds=[seed])
        sub=env._sub_env(0)
        task=sub.task
        cube=getattr(task,"block"+str(NAMES.index(name)+1))
        arms=("left","right")
        home={s:getattr(task.robot,s+"_entity").get_qpos().copy() for s in arms}
        entry=item["entry"]["prefix"]
        records=[]
        previous=0
        for step in sorted({0,max(0,entry-100),entry}):
            for a in actions[previous:step]:
                task.take_action(a.astype(np.float64),action_type="qpos")
            previous=step
            position=cube.get_pose().p
            reference=np.asarray(initial["xyz"])[NAMES.index(name)] if not step else rows[step-1,1:10].reshape(3,3)[NAMES.index(name)]
            result=dict(step=step,xyz=position.tolist(),cube_drift_mm=float(1000*np.linalg.norm(position-reference)),arms={})
            if result["cube_drift_mm"]>15:
                raise ValueError("Replay geometry differs from the recorded policy episode")
            for side in arms:
                task.plan_success=True
                test=reachable(task,cube,side,None)
                result["arms"][side]=dict(current=test,home=reachable(task,cube,side,home[side]) if step else test)
            records.append(result)
        return dict(seed=seed,block=name,records=records)
    finally:
        env.offload(clear_cache=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases",nargs="+")
    for spec in p.parse_args().cases:
        number,name=spec.split(":")
        target=OUT/"teacher-comparison-1208"/f"feasibility-{number}.json"
        if not target.is_file():
            save(target,run(int(number),name))
