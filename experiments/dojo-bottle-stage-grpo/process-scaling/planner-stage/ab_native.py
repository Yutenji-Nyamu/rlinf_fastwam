"""Measure two switches on isolated benchmark workers."""
import json
import os
from pathlib import Path
import time

def build(factory, config, app, cfg, kwargs):
    import omni.kit.app
    from omegaconf import OmegaConf
    from env.robot_manager.robot_manager import RobotManager
    variant = os.environ["DOJO_AB_VARIANT"]
    flags = config.robot.robots
    if variant == "planner-off":
        for arm in flags:
            OmegaConf.update(arm, "need_planner", False, force_add=True)
    manager = omni.kit.app.get_app().get_extension_manager()
    extensions = {name:bool(manager.is_extension_enabled(name)) for name in
                  ("omni.kit.window.stage","omni.kit.widget.stage","omni.usd","omni.physx","isaacsim.sensors.camera")}
    timers = []
    original = RobotManager._setup_planner
    def timed(self,*args,**kw):
        start = time.perf_counter()
        try:
            return original(self,*args,**kw)
        finally:
            timers.append(time.perf_counter()-start)
    RobotManager._setup_planner = timed
    start=time.perf_counter()
    try:
        env = factory(config, app, **kwargs)
    finally:
        RobotManager._setup_planner=original
    path=Path(cfg["output"])
    path.mkdir(exist_ok=True,parents=True)
    planners=getattr(env.robot_manager, "planner", {})
    report=dict(variant=variant, extensions=extensions, built=time.time(), build_seconds=time.perf_counter()-start,
                planner_seconds=timers, planner_count=len(planners), settings=[x.get("need_planner",True) for x in flags])
    (path/"switches.json").write_text(json.dumps(report))
    return env

def instrument(loop):
    """Use the current rigid-shape cache in every arm of the comparison."""
    import cProfile
    import pstats
    import numpy as np
    from bottle_geometry import reuse_bottom, static_box_reader
    from utils.transformer import calc_polygon
    if loop.output.name.endswith("p0"):
        layout = loop.env.scene_manager.layout_manager
        check = layout.check_layout_stability
        pose = layout.get_instance_pose
        def count_stability(*args, **kwargs):
            calls = 0
            spent = 0.
            def one_pose(*a, **kw):
                nonlocal calls,spent
                tick=time.perf_counter()
                val=pose(*a,**kw)
                calls+=1
                spent+=time.perf_counter()-tick
                return val
            layout.get_instance_pose=one_pose
            tick=time.perf_counter()
            try:
                return check(*args, **kwargs)
            finally:
                layout.get_instance_pose=pose
                (loop.output/"stability-cost.json").write_text(json.dumps(dict(reads=calls,read_s=spent,check_s=time.perf_counter()-tick)))
        layout.check_layout_stability=count_stability
        manager=loop.env.robot_manager
        controls=manager.control_manager
        pop=controls.pop
        def count_pop(*a, **kw):
            get=manager.get_end_effector_real_val
            first={}
            count=0
            delta=0.
            def get_value(robot,env_idx_list=None):
                nonlocal count,delta
                result=get(robot,env_idx_list)
                for idx in env_idx_list or []:
                    key=(id(robot),idx)
                    val=np.asarray(result[idx]).copy()
                    if key in first:delta=max(delta,float(np.max(np.abs(first[key]-val))))
                    else:first[key]=val
                    count+=1
                return result
            manager.get_end_effector_real_val=get_value
            try:
                return pop(*a,**kw)
            finally:
                controls.pop=pop
                manager.get_end_effector_real_val=get
                (loop.output/"gripper-reads.json").write_text(json.dumps(dict(reads=count,distinct=len(first),max_repeat_difference=delta)))
    reset = loop.reset
    def write_poses(query):
        layout=loop.env.reward_manager.func_parser.layout_manager
        poses=[]
        for i in range(loop.n):
            row=[]
            for obj in ("bottle0","bottle1","bottle2","bottle3","dustbin"):
                pos,rot=layout.get_instance_pose(env_idx=i,label=obj)
                row.append(np.r_[pos,rot].tolist())
            poses.append(row)
        (loop.output/f"poses-{query}.json").write_text(json.dumps(poses))
    def measured_reset(request):
        reply = reset(request)
        if loop.output.name.endswith("p0"):
            controls.pop=count_pop
        parser = loop.env.reward_manager.func_parser
        boxes = static_box_reader(parser.layout_manager)
        parser.is_A_on_B_bottom = lambda args: reuse_bottom(parser, args, calc_polygon, boxes)
        write_poses(0)
        return reply
    loop.reset = measured_reset
    step = loop.step
    query = 0
    def measured_step(request):
        nonlocal query
        result = step(request)
        query += 1
        if query in (1,3,6,10):
            write_poses(query)
        return result
    loop.step = measured_step
    first = True
    original = loop.env.take_action_batch
    def sample(*args, **kwargs):
        nonlocal first
        if not first or not loop.output.name.endswith("p0"):
            return original(*args, **kwargs)
        first = False
        profiler = cProfile.Profile()
        value = profiler.runcall(original, *args, **kwargs)
        stats = pstats.Stats(profiler).stats
        result = {f"{Path(path).name}/{func}": dict(calls=v[1], seconds=v[3])
                  for (path,line,func),v in stats.items() if func in ("_on_objects_changed","_on_usd_changed")}
        (loop.output/"scene-events.json").write_text(json.dumps(result))
        return value
    loop.env.take_action_batch = sample
