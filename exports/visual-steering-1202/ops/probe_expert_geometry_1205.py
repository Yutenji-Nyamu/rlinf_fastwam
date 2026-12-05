"""Check archived-seed reconstruction against a native expert first frame."""
import io,json,os,sys,time,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path.insert(0,str(B/'rpent'))
from robots.robotwin.env_server import make_env
from robotwin.envs.utils import Actor
import inspect
out=B/'results/expert-geometry-pilot-1205';out.mkdir(exist_ok=True)
(out/'actor-api.py').write_text(inspect.getsource(Actor))
manifest=json.loads((D/'source_manifest.json').read_text());rows=[]
for task_name in ['move_pillbottle_pad','hanging_mug','place_bread_skillet']:
 c=next(c for c in manifest['sources'] if c['name']==task_name)
 with zipfile.ZipFile(c['native_archive']) as z:
  prefix=c['native_file_template'].split('/data/')[0]
  seed=int(z.read(prefix+'/seed.txt').decode().split()[0]);info=json.loads(z.read(prefix+'/scene_info.json'))
  expected_info=info.get('episode_0',info.get('episode0'))
  import h5py
  with h5py.File(io.BytesIO(z.read(c['native_file_template'].format(episode_index=0))),'r') as h:
   expected=np.array(Image.open(io.BytesIO(np.asarray(h['observation/head_camera/rgb'][0]).tobytes())))
 env=make_env(task_name,'demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],1000)
 try:
  sub=env._sub_env(0);sub.args['eval_mode']=False
  env.reset(env_seeds=[seed]);t=sub.task;obs=t.get_obs();rgb=obs['observation']['head_camera']['rgb']
  actual=Image.fromarray(rgb).resize((expected.shape[1],expected.shape[0]));a=np.asarray(actual)
  frames=Image.new('RGB',(expected.shape[1]*2,expected.shape[0]));frames.paste(Image.fromarray(expected),(0,0));frames.paste(actual,(expected.shape[1],0));frames.save(out/f'{task_name}.jpg')
  actors={}
  for name,value in vars(t).items():
   if callable(getattr(value,'get_functional_point',None)):
    pose=value.get_pose();actors[name]=dict(position=pose.p.tolist(),quaternion=pose.q.tolist(),config=value.config)
  row=dict(task=task_name,seed=seed,expected_scene=expected_info,actual_scene=t.get_info(),head_mae=float(np.abs(expected.astype(float)-a).mean()),actors=actors,
   head_intrinsic=np.asarray(t.cameras.static_camera_list[t.cameras.head_camera_id].get_intrinsic_matrix()).tolist(),
   head_extrinsic=np.asarray(t.cameras.static_camera_list[t.cameras.head_camera_id].get_extrinsic_matrix()).tolist())
  rows.append(row);(out/'result.json').write_text(json.dumps(rows,indent=2,default=lambda v:np.asarray(v).tolist()));print(json.dumps({k:v for k,v in row.items() if k not in ['actors','head_intrinsic','head_extrinsic']}),flush=True)
 finally:env.close()
