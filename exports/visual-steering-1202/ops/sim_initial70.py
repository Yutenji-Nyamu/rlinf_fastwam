"""Isolated clean replay. Reuse RGB only; task state, score and commands are always live."""
from copy import deepcopy
import numpy as np
from time import perf_counter
import json
from pathlib import Path

def key(task):
    # Only within a single clean seed, before any action. The camera rig and lighting are fixed.
    if getattr(task,"take_action_cnt",0) or task.crazy_random_light:return None
    q=task.object.get_pose()
    poses=[q.p,q.q]
    for rig in (task.robot.left_entity,task.robot.right_entity,task.cabinet.actor):
        base=rig.get_root_pose()
        poses.extend((base.p,base.q,rig.get_qpos()))
    return tuple(np.asarray(a).tobytes()for a in poses)

def attach(task,bank):
    old=task.get_obs
    def observe(*args,**kwargs):
        k=key(task)
        if k is None or args or kwargs or getattr(task,'measure_uncached',False):return old(*args,**kwargs)
        cams=task.cameras
        capture,rgb=cams.update_picture,cams.get_rgb
        begin=perf_counter()
        hit=k in bank
        # Keep native camera pose updates, configuration, live qpos, and now_obs.
        if hit:
            cams.update_picture=lambda:None
            names=set(cams.static_camera_name)
            if cams.collect_wrist_camera:
                names.update(('left_camera','right_camera'))
            if not names.issubset(bank[k]):
                cams.update_picture=capture
                return old()
            cams.get_rgb=lambda:{name:deepcopy(value) for name,value in bank[k].items() if name in names}
        else:
            def capture_rgb():
                data=rgb()
                bank[k]=deepcopy(data)
                return data
            cams.get_rgb=capture_rgb
        try:
            result=old()
            with (Path(__file__).resolve().parents[1]/'initial-cost.jsonl').open('a')as f:
                print(json.dumps(dict(pid=__import__('os').getpid(),hit=hit,s=perf_counter()-begin)),file=f)
            return result
        finally:
            cams.update_picture,cams.get_rgb=capture,rgb
    task.get_obs=observe

def install(src):
    # Starts from unmodified files in an isolated run directory.
    f=src/'sim_profile_build.py'
    a=f.read_text()
    marker='        task = make(*a,**kw)'
    assert a.count(marker)==1
    a=a.replace(marker,marker+'\n        if change=="pool":\n            import sim_initial70\n            sim_initial70.attach(task,{})')
    # A pool worker's native reset also includes an unused fourth view. Only replay active keys.
    f.write_text(a)
    f=src/'sim_bench61.py'
    a=f.read_text()
    assert a.count('            observe=task.get_obs')==1
    # The per-group lock in get() encloses calls to observe; one bank per identical seed only.
    a=a.replace('    screen=None','    screen=None\n    cache={}')
    a=a.replace('            observe=task.get_obs','            import sim_initial70\n            sim_initial70.attach(task,cache)\n            observe=task.get_obs')
    f.write_text(a)
