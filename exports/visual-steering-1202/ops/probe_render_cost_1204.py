"""Measure actual SAPIEN camera costs and pixel changes on an unchanged scene."""
import json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
sys.path.insert(0,str(B/'rpent'))
from robots.robotwin.env_server import make_env
out=B/'results/render-cost-1204';out.mkdir(exist_ok=True)
env=make_env('adjust_bottle','demo_randomized',100000,os.environ['ROBOTWIN_ASSETS_PATH'],450)
env.reset(env_seeds=[100000]);sub=env._sub_env(0);task=sub.task
cams=[env._get_camera(sub,k) for k in ('head','left_wrist','right_wrist')]
print(json.dumps({'camera_type':str(type(cams[0])),'properties':[n for n in dir(cams[0]) if 'prop' in n or 'render' in n],'data_type':task.data_type}),flush=True)
result={'task':'adjust_bottle','seed':100000,'profiles':[]}
baseline=None
original_list=list(task.cameras.static_camera_list);original_names=list(task.cameras.static_camera_name)
for spp,three in ((32,False),(32,True),(8,True),(4,True)):
 pairs=[(c,n) for c,n in zip(original_list,original_names) if not three or n=='head_camera']
 task.cameras.static_camera_list=[c for c,n in pairs];task.cameras.static_camera_name=[n for c,n in pairs]
 for c in cams:c.set_property('spp',spp)
 rows=[]
 for n in range(8):
  t=time.perf_counter();task._update_render();a=time.perf_counter()
  task.cameras.update_picture();b=time.perf_counter();rgb=task.cameras.get_rgb();c=time.perf_counter()
  if n>=2:rows.append([a-t,b-a,c-b])
 head=rgb['head_camera']['rgb'];Image.fromarray(head).save(out/f'spp{spp}-three{int(three)}.png')
 if baseline is None:baseline={k:v['rgb'].copy() for k,v in rgb.items()}
 pixel={k:float(np.abs(v['rgb'].astype(float)-baseline[k]).mean()) for k,v in rgb.items()}
 result['profiles'].append(dict(spp=spp,three_cameras_only=three,mean_seconds=np.mean(rows,axis=0).tolist(),rgb_mae_255=pixel))
 print(json.dumps(result['profiles'][-1]),flush=True)
(out/'result.json').write_text(json.dumps(result,indent=2))
env.close()
