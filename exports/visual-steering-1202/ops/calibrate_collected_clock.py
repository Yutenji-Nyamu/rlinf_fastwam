"""Reconstruct a recorded static button, comparing the original head view before using it."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


def measure(case_root, gpu_pci):
    from robots.robotwin.env_server import make_env
    cfg=json.loads((case_root/'selected.json').read_bytes())['episodes'][0]
    task,seed=cfg['task'],cfg['seed']
    if task != 'click_alarmclock':
        raise ValueError('Static calibration is implemented for the native alarm contact only')
    policy=Path(cfg['policy_run'])
    target=policy.parent/'static-contact-measurement.json'
    with np.load(policy/'initial.npz',allow_pickle=False) as f:
        raw=f['head'].copy()
    env=make_env(task,'demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],1000)
    try:
        env.reset(env_idx=[0],env_seeds=[seed])
        t=env._sub_env(0).task
        cam=t.cameras.static_camera_list[t.cameras.head_camera_id]
        now=t.get_obs()['observation']['head_camera']['rgb']
        if raw.shape!=now.shape: raise ValueError((raw.shape,now.shape))
        diff=np.abs(raw.astype(float)-now.astype(float)).mean(axis=2)
        center=t.alarm.get_contact_point(0)[:3]
        K=cam.get_intrinsic_matrix(); E=cam.get_extrinsic_matrix()
        cv=K@(E@np.r_[center,1])[:3]; u,v=(cv[:2]/cv[2]).tolist()
        h,w=diff.shape
        x=max(0,min(round(u),w-1)); y=max(0,min(round(v),h-1))
        crop=diff[max(y-28,0):min(y+29,h),max(x-28,0):min(x+29,w)]
        out=dict(task=task,seed=seed,point_id='alarm/contact:0',world_xyz=np.asarray(center).tolist(),
                 image_wh=[w,h],uv=[u,v],head_mae=float(diff.mean()),contact_crop_mae=float(crop.mean()),
                 arm='left' if t.alarm.get_pose().p[0]<0 else 'right',asset_id=int(t.alarmclock_id),
                 confirmed=bool(diff.mean()<2 and crop.mean()<3),renderer_pci=str(gpu_pci))
        if out['confirmed']:
            tmp=target.with_suffix('.tmp')
            tmp.write_text(json.dumps(out,indent=2));tmp.replace(target)
        return out
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cases',nargs='+',required=True,type=Path)
    p.add_argument('--pci',required=True)
    args=p.parse_args()
    import sapien
    from sapien.wrapper import engine,renderer
    device=sapien.Device('cuda:0')
    if str(device.pci_string).lower().split(':')[-2:] != args.pci.lower().split(':')[-2:]:
        raise RuntimeError(f'Expected {args.pci}, selected {device.pci_string}')
    class BoundRenderer(sapien.SapienRenderer):
        def __init__(self,**kwargs):
            sapien.pysapien.render.SapienRenderer.__init__(self,device)
    def bound_scene(self,config=engine.SceneConfig()):
        sapien.physx.set_scene_config(config)
        return sapien.Scene([sapien.physx.PhysxCpuSystem(),sapien.render.RenderSystem(device)])
    sapien.SapienRenderer=BoundRenderer
    sapien.Engine.create_scene=bound_scene
    base=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(base/'rpent'))
    for case in args.cases:
        print(json.dumps(measure(case,device.pci_string)),flush=True)
