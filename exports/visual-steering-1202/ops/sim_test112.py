"""Exercise real Dojo camera setup and observation code on CPU. No Isaac or CUDA imports."""
from __future__ import annotations
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import time
from unittest.mock import patch
import numpy as np
from omegaconf import OmegaConf
from sim_head112 import NAMES, HOME, configure, geometry, compare_arrays


def files():
    cfg = json.loads((Path.home()/'deployment-20261204/bottle-terminal-fp32-56/plan.json').read_bytes())
    base = Path(cfg['native_repo'])
    cams = base/'env/camera_manager'
    return dict(template=base/'env_cfg/camera/template.py',head=base/'env_cfg/camera/camera_config.yml',
                wrist=base/'Assets/Robots/x5/robot_config.yml',camera=cams/'camera_manager.py',
                capture=cams/'capture/tiled_capture_manager.py',view=cams/'capture/camera_view.py',
                obs=base/'env/observation_manager/obs_manager.py',entry=Path(cfg['training_source'])/'tools/dojo_grpo/native_entry.py')


def extract(path, scope, names, cls=None):
    src = ast.parse(path.read_bytes()).body
    if cls:
        src = next(x.body for x in src if isinstance(x,ast.ClassDef) and x.name==cls)
    code = [x for x in src if (isinstance(x,ast.FunctionDef) and x.name in names)
            or (isinstance(x,ast.Assign) and getattr(x.targets[0],'id','') in names)]
    assert len(code)==len(names), (path.name,names)
    exec(compile(ast.Module(code,type_ignores=[]),str(path),'exec'),scope)


class Sensor:
    def __init__(self,prim_path,resolution,frequency):
        self.prim_path,self._resolution,self.lens = prim_path,resolution,{}
    def __getattr__(self,k):
        assert k.startswith('set_'), k
        return lambda *a,**kw:self.lens.update({k:[a,kw]})


def build(n, width):
    f = files()
    g = dict(deepcopy=deepcopy,OmegaConf=OmegaConf,np=np,time=time,
             Camera=Sensor,SingleGeometryPrim=NS,torch=NS(zeros=np.zeros),
             find_unique_string_name=lambda path,**kw:path,
             get_current_stage=lambda:NS(DefinePrim=lambda *a:None),wp=NS(uint8=np.uint8,float32=np.float32,uint32=np.uint32))
    template = {}
    extract(f['template'],template,['GEMINI_345LG','D435','PINHOLE','THIRD_VIEW','LARGE_D435'])
    t = NS(**{k:v for k,v in template.items() if k.isupper()})
    configure(t,width)
    g.update(vars(t))
    extract(f['camera'],g,['REAL_MAP','VISUAL_MAP'])
    extract(f['camera'],g,['create_cameras','get_camera_intrinsics'],'CameraManager')
    extract(f['view'],g,['ANNOTATOR_SPEC'])
    extract(f['view'],g,['_get_tiled_resolution'],'CameraView')
    extract(f['capture'],g,['init_cameras','step'],'TiledCaptureManager')
    extract(f['obs'],g,['get_obs','ANNOTATORS_TO_COLLECT'],'ObsManager')
    extract(f['entry'],g,['image_hwc'])
    extract(f['entry'],g,['observations'],'NativeLoop')
    cfg = OmegaConf.load(f['head'])
    cfg.default_frequency=25
    wrist=OmegaConf.load(f['wrist']).camera[0]
    for name in NAMES[1:]:
        cfg[name] = dict(camera=dict(mesh=wrist.mesh,type=wrist.type,mount_link=wrist.link))
    cm = NS(num_envs=n,init_config=cfg,cameras=[],cameras_xform_path=[],cameras_xform=[],
            action_noise=[],camera_names=[])
    g['create_cameras'](cm)
    cm.get_camera_intrinsics = lambda j,i=0:g['get_camera_intrinsics'](cm,j,i)
    def tile(paths,camera_resolution,output_annotators):
        assert len(paths)==n and output_annotators==['rgb']
        return NS(camera_resolution=camera_resolution,
                  tiled_resolution=g['_get_tiled_resolution'](None,n,camera_resolution),
                  _render_product=None,get_data=lambda _,out:(out,None))
    g['CameraView']=tile
    cp = NS(num_envs=n,num_cams=3,config=cfg,camera_prim_paths=[],cameras=cm.cameras,
            camera_names=cm.camera_names,annotator=[],annotator_type=[],annotator_device=[],
            tiled_cameras=[],tiled_render_products=[],_output_buffers={})
    modules={'env.camera_manager.capture.camera_view':NS(ANNOTATOR_SPEC=g['ANNOTATOR_SPEC']),
             'warp':NS(zeros=lambda shape,dtype,device:np.zeros(shape,dtype=dtype))}
    with patch.dict(sys.modules,modules):
        g['init_cameras'](cp)
    cp.step = lambda **kw:g['step'](cp,**kw)
    desc = geometry(cm,cp,width)
    obs = NS(num_envs=n,collect_freq=25,collect_shape=True,collect_intrinsic_matrix=True,
             collect_extrinsic_matrix=False,camera_manager=cm,capture_manager=cp,robot_manager=None,
             ANNOTATORS_TO_COLLECT=g['ANNOTATORS_TO_COLLECT'])
    def rows(env_idx_list,last_frame):
        records=g['get_obs'](obs,env_idx_list)
        for i,row in records.items():
            row['state']=obs.states[i]
        return list(records.values())
    loop = NS(n=n,totals=dict(observation_seconds=0),env=NS(get_obs_batch=rows,robot_action_dim_info=None),
              pack=lambda row,*a,**kw:row['state'])
    def run(data,i,labels):
        images=data[f'{i}_main_images']
        wrists=data[f'{i}_wrist_images']
        if width==320:
            images=((images.reshape(n,240,2,320,2,3).sum((2,4),dtype=np.uint16)+2)//4).astype('u1')
        obs.states=data[f'{i}_states']
        obs.instruction=labels
        for j,src in enumerate((images,wrists[:,0],wrists[:,1])):
            cp._output_buffers[j]['rgb'][...,:3]=src
        out=g['observations'](loop)
        for a,b in ((out['main_images'],images),(out['wrist_images'],wrists),(out['states'],obs.states)):
            assert np.array_equal(a,b)
        assert out['task_descriptions']==labels
        return out['main_images']
    return run,desc,[[c.lens for c in row] for row in cm.cameras]


def test(route):
    n = 8 if route=='DE' else 16
    base,a,la = build(n,640)
    small,b,lb = build(n,320)
    assert la==lb
    for name in NAMES:
        scale=np.diag([0.5,0.5,1.]) if name==NAMES[0] else np.eye(3)
        assert np.array_equal(scale@a[name]['K'],b[name]['K'])
    count = 0
    for k in range(2 if route=='DE' else 4):
        p=HOME/f'accel60/{route}/repeat/{k}/case/worker'
        labels=json.loads((p/'measurement.json').read_bytes())['prompts']
        with np.load(p/'observations.npz') as f:
            data=dict(f)
        out=data.copy()
        for step in (0,50):
            base(data,step,labels)
            out[f'{step}_main_images']=small(data,step,labels)
            count+=n
        pair=compare_arrays(data,out)
        assert not pair['non_image_changes'] and not any(pair['image_mae'].values())
        out['50_states']=out['50_states'].copy()
        out['50_states'][0,0]+=1
        assert compare_arrays(data,out)['non_image_changes']==['50_states']
    return dict(observations=count,baseline=a,small=b,same_lens_calls=True,changed_state_detected=True)


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    result = {r:test(r) for r in ('DE','DG')}
    result['source_sha256']={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files().items()}
    assert 'isaacsim' not in sys.modules and 'warp' not in sys.modules
    print('RESULT',json.dumps(result))
