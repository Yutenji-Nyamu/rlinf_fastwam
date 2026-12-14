"""Time the same screened setup. Wrap existing task methods and profile one warm lane."""
import cProfile
from collections import Counter
import json
from pathlib import Path
import pstats
from time import perf_counter
from unittest.mock import patch

# One private process per replay. As in RoboScope-Kit install_shared_engine,
# share the factory objects, not physics state, cameras, materials or scenes.
_shared = {}


def share_scene_factories(task):
    original = task.setup_scene
    api = original.__func__.__globals__["sapien"]

    def setup(*a,**kw):
        if not _shared:
            value = original(*a,**kw)
            _shared.update(engine=task.engine,renderer=task.renderer)
            return value
        # Only this function uses the two replacement constructors. Avoid
        # monkeypatching any SAPIEN module used by the other environments.
        from types import FunctionType
        fn = original.__func__
        class Reuse:
            def __getattr__(self, name):
                return getattr(api,name)
            def Engine(self):
                return _shared["engine"]
            def SapienRenderer(self):
                return _shared["renderer"]
        call = FunctionType(fn.__code__, dict(fn.__globals__,sapien=Reuse()), fn.__name__,
                            fn.__defaults__, fn.__closure__)
        call.__kwdefaults__ = fn.__kwdefaults__
        value = call(task,*a,**kw)
        assert task.engine is _shared["engine"] and task.renderer is _shared["renderer"]
        return value
    task.setup_scene = setup


def create(factory,args,seed,lane,folder,change):
    from robotwin.envs import vector_env
    make = vector_env.class_decorator
    elapsed = Counter()
    calls = Counter()
    def build(*a,**kw):
        task = make(*a,**kw)
        if change in ("pool_engine","setup_engine"):
            calls["reuse_engine"] = int(bool(_shared))
            share_scene_factories(task)
        def timed(key,fun):
            def wrapper(*args,**kwargs):
                start = perf_counter()
                try:
                    return fun(*args,**kwargs)
                finally:
                    calls[key] += 1
                    elapsed[key] += perf_counter()-start
            return wrapper
        for key in ("setup_demo","setup_scene","create_table_and_wall","load_robot","load_camera",
                    "together_open_gripper","load_actors","check_stable","get_obs"):
            if hasattr(task,key):
                setattr(task,key,timed(key,getattr(task,key)))
        # Same policy3 cameras and spp as the real evaluator, before the first
        # take_picture. Unprofiled production normally applies this after reset.
        load=task.load_camera
        def cameras(*a,**kw):
            result=load(*a,**kw)
            cams=task.cameras
            if change in ("setup","setup_engine"):
                from robots.robotwin.collection_rendering import configure_collection_cameras
                profile=configure_collection_cameras(cams)
                assert profile and profile["spp"]==32, profile
            if change in ("setup","setup_engine"):
                # Time exactly the three calls made by the installed clean update_picture.
                import inspect
                import ast, textwrap
                expected=["self.left_camera.take_picture()", "self.right_camera.take_picture()", "camera.take_picture()"]
                tree=ast.parse(textwrap.dedent(inspect.getsource(cams.update_picture)))
                if sum(isinstance(node,ast.Call) for node in ast.walk(tree))==3 and all(
                        code in inspect.getsource(cams.update_picture) for code in expected):
                    def pictures():
                        if cams.collect_wrist_camera:
                            timed("left_first",cams.left_camera.take_picture)()
                            timed("right_first",cams.right_camera.take_picture)()
                        for camera in cams.static_camera_list:
                            timed("head_first",camera.take_picture)()
                    cams.update_picture=pictures
            counts=list(cams.static_camera_name)
            calls["static_count"]=len(counts)
            for name in counts: calls["static_"+name]=1
            return result
        task.load_camera=cameras
        return task
    profile = cProfile.Profile() if lane==1 else None
    start=perf_counter()
    if profile: profile.enable()
    with patch.object(vector_env,"class_decorator",build):
        ep=factory(args,seed)
    if profile: profile.disable()
    record=dict(lane=lane,seed=seed,wall=perf_counter()-start,elapsed=elapsed,calls=calls)
    if profile:
        report=pstats.Stats(profile)
        rows = [(cnt,own,alltime,Path(f).name,line,fn) for (f,line,fn),(_,cnt,own,alltime,_) in report.stats.items()]
        record["self"]=sorted(rows,key=lambda x:-x[1])[:45]
        record["inclusive"]=sorted(rows,key=lambda x:-x[2])[:60]
    with (folder/"build.jsonl").open("a") as f:
        f.write(json.dumps(record)+"\n")
    return ep
