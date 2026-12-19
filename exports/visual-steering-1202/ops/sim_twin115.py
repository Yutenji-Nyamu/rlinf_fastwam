"""Opt-in native half-resolution camera trial for isolated Robotwin TE/TG workers.

Call install(Camera) once inside the worker before constructing any Episode.
The CPU check does not import a rendering backend or modify the package on disk.
"""
import json
import statistics as st
import sys
from pathlib import Path

VIEWS = ('head_camera', 'left_camera', 'right_camera')


class _Half:
    def __init__(self, real):
        self.real = real
        self.names = []

    def add_camera(self, **settings):
        name = settings['name']
        if name in VIEWS:
            if (settings['width'], settings['height']) != (320, 240):
                raise ValueError('Expected D435 320x240 before downscaling')
            settings.update(width=160, height=120)
            self.names.append(name)
        return self.real.add_camera(**settings)


def install(camera_cls):
    original = camera_cls.load_camera

    def load(self, scene):
        proxy = _Half(scene)
        result = original(self, proxy)
        assert sorted(proxy.names) == sorted(VIEWS)
        i = self.head_camera_id
        # D435 can also be used by front_camera. Do not mutate shared YAML records.
        self.static_camera_config[i] = dict(self.static_camera_config[i], w=160, h=120)
        return result
    camera_cls.load_camera = load


def check(root):
    """Exercise the installed load_camera body with a recording scene. No GPU."""
    import ast
    import os
    from types import SimpleNamespace
    import yaml
    import numpy as np

    class Scene:
        def __init__(self):
            self.records = []

        def add_camera(self, **kw):
            self.records.append(kw)
            return SimpleNamespace(entity=SimpleNamespace(set_pose=lambda p: kw.update(pose=p.tolist())))

    config = root/'task_config'
    namespace = dict(os=os, yaml=yaml, np=np, CONFIGS_PATH=str(config),
                     sapien=SimpleNamespace(Pose=lambda x:x))
    path = root/'envs/camera/camera.py'
    tree = ast.parse(path.read_bytes())
    fn, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=='load_camera']
    exec(compile(ast.Module([fn],type_ignores=[]), str(path), 'exec'), namespace)
    Camera = type('Camera', (), dict(load_camera=namespace['load_camera']))
    params = yaml.safe_load((config/'demo_clean.yml').read_bytes())['camera']

    def run():
        np.random.seed(5)
        obj, scene = Camera(), Scene()
        obj.__dict__.update(params)
        obj.random_head_camera_dis = 0
        obj.static_camera_config = []
        obj.static_camera_info_list = [dict(name=name, type='D435', position=[0,0,1],
                                            forward=[0,1,0],left=[1,0,0])
                                       for name in ('front_camera','head_camera')]
        obj.load_camera(scene)
        return scene.records, obj.static_camera_config

    old, cfg = run()
    install(Camera)
    new, new_cfg = run()
    assert len(new) == len(old) and cfg[0] == new_cfg[0]
    assert new_cfg[1] == dict(cfg[1], w=160, h=120)
    for a, b in zip(old, new, strict=True):
        target = dict(a,width=160,height=120) if a['name'] in VIEWS else a
        assert b == target
    def pixels(records):
        return sum(r['width']*r['height'] for r in records if r['name'] in VIEWS)
    return dict(cameras=len(old), native_pixels=pixels(old), small_pixels=pixels(new),
                shared_config_unchanged=cfg[0]==new_cfg[0], geometry_unchanged=True)



def read(p):
    return json.loads(p.read_bytes())


def rows(folder):
    return list(map(json.loads, (folder/'build.jsonl').read_bytes().splitlines()))


def summarize(items):
    return {k: round(st.mean(i[k] for i in items), 4) for k in items[0]}


def report(root):
    results = {}
    for tag in ['ref', 'repeat']:
        groups = []
        for rank in range(4):
            case = root/f'accel60/TE/{tag}/{rank}/case'
            log = rows(case)
            lane = read(case/'lane-0.json')
            assert len(log) == len(lane['episodes']) == 12
            draw = [r['elapsed']['get_obs'] for r in log]
            prof = log[1]['inclusive']
            shot = sum(t[2] for t in prof if 'render.take_picture' in t[-1])
            assert shot > 0
            groups.append(dict(setup=lane['setup_seconds'], elapsed=lane['seconds'],
                first=draw[0], rest=st.mean(draw[1:]), rest_sum=sum(draw[1:]),
                draw_sum=sum(draw), second=draw[1], second_shot=shot,
                camera_create=sum(r['elapsed']['load_camera'] for r in log)))
        results['TE_'+tag] = dict(mean=summarize(groups), workers=groups)
    tg = root/'accel79/tg94-resident-1797499377256655402'
    record = read(tg/'result.json')
    assert record['verified'] == 192 and record['source'] == 'live native'
    for wave in (0, 1):
        groups = []
        for i in range(12):
            case = tg/f'resident/{i}/{(i+wave)%4}/case'
            info = read(case/'clock.json')
            log = rows(case)
            assert len(log) == 8
            physical = sum(r['wall'] for r in log)
            assert physical < info['setup']
            assert len({r['seed'] for r in log}) == 1
            groups.append(dict(wall=info['wall'], setup=info['setup'], execution=info['execution'],
                physical=physical, shared_remainder=info['setup']-physical,
                physical_camera=sum(r['elapsed']['load_camera'] for r in log),
                physical_obs=sum(r['elapsed']['get_obs'] for r in log)))
        results['TG_'+str(wave)] = dict(mean=summarize(groups), workers=groups)
    results['TG_wall'] = record['timing']['resident']
    return results



def adapt(src):
    """Keep the one-wave reference's controls and RGB checks, fail if the hook was bypassed."""
    key = '    import size_eval_episode as sensor'
    frame = '                emit(pixels, obs["views"][cam]["rgb"])'
    assert src.count(key) == src.count(frame) == 1
    change = src.replace(key, key + """
    from robotwin.envs.camera.camera import Camera
    from sim_twin115 import install
    install(Camera)""")
    change = change.replace(frame, '                assert obs["views"][cam]["rgb"].shape == (120,160,3)\n'+frame)
    compile(change, '<native 160x120>', 'exec')
    return change


def launch(route):
    """Run only the isolated one-wave fixed-action comparator after card assignment."""
    import shutil
    from unittest.mock import patch
    import sim_four91 as template
    stage = template.stage_twin

    def low(out, **opts):
        src = stage(out, **opts)
        shutil.copyfile(Path(__file__), src/'sim_twin115.py')
        worker = src/'sim_trial_twin.py'
        worker.write_text(adapt(worker.read_text()))
        return src
    with patch.object(template, 'stage_twin', low), patch.object(sys, 'argv', ['sim_four91.py','run',route]):
        template.main()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['report', 'check', 'run'])
    parser.add_argument('target', help='sim-261214 directory, or TE/TG for an explicitly scheduled run')
    args = parser.parse_args()
    if args.mode == 'report':
        print(json.dumps(report(Path(args.target)),indent=2))
    elif args.mode == 'check':
        replay = Path(args.target)/'accel65/src/sim_trial_twin.py'
        adapt(replay.read_text())
        print(check(Path(args.target).resolve().parents[3]/'projects/rlinf-shenzhen/RoboTwin-RLinf-support'))
    elif args.target in ('TE','TG'):
        launch(args.target)
    else:
        parser.error('run requires TE or TG')
