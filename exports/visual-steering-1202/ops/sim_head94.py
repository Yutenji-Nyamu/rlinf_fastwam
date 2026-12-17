"""Dojo: check the smaller head camera's intrinsics and observation layout without Kit.

Run in the CPU inference environment with sim-261214 as the sole argument.
Read the deployed definitions, including their actual calculation of camera intrinsics.
This is an input contract test, not a frame time or new rendering measurement.
"""
from pathlib import Path
import ast
import json
import sys
import time
from types import SimpleNamespace as NS
import numpy as np
import yaml
from PIL import Image


def definitions(path, names, cls=None):
    body = ast.parse(path.read_text()).body
    if cls:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == cls)
    funcs = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(funcs) == len(names)
    return compile(ast.Module(funcs, type_ignores=[]), str(path), 'exec')


def inspect_camera(root):
    cfg = json.loads((Path.home()/'deployment-20261204/bottle-terminal-fp32-56/plan.json').read_text())
    repo = Path(cfg['native_repo'])
    entry = Path(cfg['training_source'])/'tools/dojo_grpo/native_entry.py'
    cam = repo/'env/camera_manager/camera_manager.py'
    head = yaml.safe_load((repo/'env_cfg/camera/camera_config.yml').read_text())['cam_head']['camera']['type']
    wrist = yaml.safe_load((repo/'Assets/Robots/x5/robot_config.yml').read_text())['camera'][0]['type']
    assert head == 'Gemini_345Lg' and wrist == 'd435'
    data = {}
    template = repo/'env_cfg/camera/template.py'
    for node in ast.parse(template.read_text()).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ('GEMINI_345LG','D435'):
            data[node.targets[0].id] = ast.literal_eval(node.value)
    kinds = (head, wrist, wrist)
    table = {head:data['GEMINI_345LG'], wrist:data['D435']}
    names = ['cam_head','cam_left_wrist','cam_right_wrist']
    scope = dict(REAL_MAP=table, np=np, time=time)
    exec(definitions(cam, ['get_camera_intrinsics'], 'CameraManager'), scope)
    model = NS(camera_names=[names], camera_config={n:NS(camera=NS(type=t)) for n,t in zip(names,kinds)})
    def matrices():
        return np.stack([scope['get_camera_intrinsics'](model, i) for i in range(3)])
    base = matrices()
    assert all(t['resolution'] == (640,480) for t in table.values())
    table[head] = dict(table[head], resolution=(320,240))
    half = matrices()
    assert np.array_equal(base[1:], half[1:])
    assert np.array_equal(np.diag([.5,.5,1.]) @ base[0], half[0])
    exec(definitions(entry, ['image_hwc']), scope)
    exec(definitions(entry, ['observations'], 'NativeLoop'), scope)
    checked = 0
    for run in ('live65/1','live65/2','recheck65/1','recheck65/2'):
        for tick in (50,250):
            with np.load(root/'accel65'/run/'case/worker'/f'input{tick}.npz') as rec:
                main, wrists, states, labels = (rec[k] for k in ('main','wrists','state','labels'))
            small = np.stack([np.asarray(Image.fromarray(img).resize((320,240), Image.Resampling.BOX)) for img in main])
            rows = [dict(vision=dict(zip(names, (h,w[0],w[1]))), instruction=t, state=s)
                    for h,w,s,t in zip(small, wrists, states, labels)]
            loop = NS(n=len(rows),env=NS(get_obs_batch=lambda **kw:rows,robot_action_dim_info=None),
                      pack=lambda x,*args,**kwargs:x['state'], totals={'observation_seconds':0})
            obs = scope['observations'](loop)
            assert obs['main_images'].shape == (8,240,320,3) and np.array_equal(obs['main_images'],small)
            assert obs['wrist_images'].shape == (8,2,480,640,3) and np.array_equal(obs['wrist_images'],wrists)
            assert np.array_equal(obs['states'],states.astype(np.float32)) and obs['task_descriptions']==list(labels)
            checked += loop.n
    return dict(rows=checked, cameras=kinds, before=base.tolist(), after=half.tolist(),
                head=list(small.shape), wrists=list(wrists.shape), simulator=False)


if __name__ == '__main__':
    print(json.dumps(inspect_camera(Path(sys.argv[1]))))
