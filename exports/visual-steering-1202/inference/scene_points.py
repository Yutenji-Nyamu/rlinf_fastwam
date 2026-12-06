"""Offline annotation metadata from RoboTwin's actual actor APIs; never policy input."""
import json
import numpy as np


def capture_scene_points(task):
    actors={};seen=set()
    for name,value in vars(task).items():
        values=list(enumerate(value)) if isinstance(value,(list,tuple)) else list(value.items()) if isinstance(value,dict) else [(None,value)]
        for key,actor in values:
            if name in ('wall','table') or id(actor) in seen or not callable(getattr(actor,'get_point',None)):
                continue
            config=getattr(actor,'config',{})
            if not isinstance(config,dict):continue
            seen.add(id(actor));pose=actor.get_pose()
            row=dict(pose_wxyz=[*map(float,pose.p),*map(float,pose.q)],points={})
            world_from_actor=np.asarray(pose.to_transformation_matrix(),dtype=float)
            for kind,field in [('functional','functional_matrix'),('target','target_pose'),('orientation','orientation_point')]:
                for idx in range(len(config.get(field,[]))):
                    # Native get_point scales in place on np.array(config). Some
                    # assets store integer target matrices; use a float copy.
                    local=np.array(config[field][idx],dtype=float,copy=True)
                    if local.shape!=(4,4):continue
                    local[:3,3]*=np.asarray(config['scale'],dtype=float)
                    point=(world_from_actor@local)[:3,3]
                    row['points'][f'{kind}:{idx}']=point.tolist()
            if name == 'alarm' and config.get('contact_points_pose') is not None and len(config['contact_points_pose']):
                # click_alarmclock.check_success uses this exact contact, even when the TCP is offscreen.
                row['points']['contact:0'] = list(map(float, actor.get_contact_point(0)[:3]))
            actors[name if key is None else f'{name}[{key}]']=row
    return np.frombuffer(json.dumps(actors,separators=(',',':')).encode(),dtype=np.uint8).copy()
