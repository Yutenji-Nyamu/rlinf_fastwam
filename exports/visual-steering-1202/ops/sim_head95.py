"""Check RoboScope's camera-sizes.patch on a disposable copy of the native Dojo sources.

Use CPU Python with the upstream patch and the deployment sim-261214 directory.
No simulator, HTTP requests, or writes to the installed environment.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import numpy as np

from sim_head94 import definitions, inspect_camera

PATCH = '72d1ce5c81da2370de145450e403f5e02b59b507380751fb85596d6d84d882af'
CAMERA = 'env/camera_manager/camera_manager.py'


def run(patch, data):
    content = patch.read_bytes()
    if hashlib.sha256(content).hexdigest() != PATCH:
        raise ValueError('Review the upstream patch revision before running')
    native = Path(json.loads((Path.home()/'deployment-20261204/bottle-terminal-fp32-56/plan.json').read_text())['native_repo'])
    reference = inspect_camera(data)
    with tempfile.TemporaryDirectory(prefix='dojo-head95-') as work:
        stage = Path(work)
        for name in [CAMERA,'utils/save_file.py']:
            (stage/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(native/name, stage/name)
        both = subprocess.run(['git','apply','--check','-'],cwd=stage,input=content,capture_output=True)
        if both.returncode and b'utils/save_file.py' not in both.stderr:
            raise RuntimeError(both.stderr)
        # Both requested sizes are even. Do not change any video encoding logic.
        for check in (['--check'],[]):
            subprocess.run(['git','apply','--include='+CAMERA,*check,'-'],cwd=stage,input=content,check=True)
        cam = stage/CAMERA
        patched = ast.parse(cam.read_text())
        table = {}
        for n in ast.parse((native/'env_cfg/camera/template.py').read_text()).body:
            if isinstance(n,ast.Assign) and n.targets[0].id in ('GEMINI_345LG','D435'):
                table[n.targets[0].id]=ast.literal_eval(n.value)
        tags = reference['cameras']
        types = dict(zip(tags,[table['GEMINI_345LG'],table['D435'],table['D435']]))
        names = ['cam_head','cam_left_wrist','cam_right_wrist']
        model = NS(camera_names=[names],camera_config={k:NS(camera=NS(type=t)) for k,t in zip(names,tags)})
        init = next(node for node in patched.body if isinstance(node,ast.Assign)
                    and node.targets[0].id == 'ROBOSCOPE_CAMERA_RESOLUTIONS')
        sites = []
        for fn in ast.walk(patched):
            if isinstance(fn,ast.FunctionDef) and any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                    and n.func.id=='roboscope_camera_args' for n in ast.walk(fn)):
                sites.append(fn.name)
        assert set(sites)=={'create_cameras','get_camera_intrinsics'}
        trials=[]
        for key,settings in [('before',{}),('after',{'cam_head':[320,240]}),('before',{})]:
            env = {'ROBODOJO_CAMERA_RESOLUTIONS':json.dumps(settings)} if settings else {}
            scope=dict(os=NS(environ=env),np=np,REAL_MAP=types,json=json)
            exec(compile(ast.Module([init],type_ignores=[]),str(cam),'exec'),scope)
            exec(definitions(cam,['roboscope_camera_args']),scope)
            exec(definitions(cam,['get_camera_intrinsics'],'CameraManager'),scope)
            dims=[scope['roboscope_camera_args'](t,n)['resolution'] for t,n in zip(tags,names)]
            matrices=[scope['get_camera_intrinsics'](model,i) for i in range(3)]
            assert np.array_equal(matrices,reference[key])
            assert dims==([(320,240)] if settings else [(640,480)])+[(640,480)]*2
            assert scope['roboscope_camera_args'](tags[0],'other')['resolution']==(640,480)
            trials.append(dict(camera_sizes=dims, intrinsics_match=True))
        return dict(patch=PATCH,full_patch_matches=(both.returncode==0),camera_patch_matches=True,sites=sites,inputs=reference['rows'],trials=trials,simulator=False)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]))))
