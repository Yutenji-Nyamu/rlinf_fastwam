"""Project verified seed-scene functional points into archived canonical images."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
out=B/'results/expert-geometry-pilot-1205'
rows=json.loads((out/'result.json').read_text())
cameras={r['task']:r for r in json.loads((B/'results/native-rgb-convention-1205.json').read_text())}
selected={'move_pillbottle_pad':('pad',1),'hanging_mug':('rack',0),'place_bread_skillet':('skillet',0)}
report=[]
for row in rows:
 task=row['task'];name,idx=selected[task];actor=row['actors'][name]
 w,x,y,z=actor['quaternion']
 R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
  [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
  [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
 local=np.array(actor['config']['functional_matrix'][idx])[:3,3]*actor['config']['scale']
 xyz=R@local+actor['position']
 camera=cameras[task];E=np.array(camera['native_extrinsic']);K=np.array(camera['native_K'])
 uvw=K@(E@np.r_[xyz,1]);uv=uvw[:2]/uvw[2]
 im=Image.open(out/f'{task}-canonical.png');draw=ImageDraw.Draw(im);u,v=uv
 color_arm='#ff00ff' if task=='move_pillbottle_pad' else '#00ffff'
 for color,width in [('black',11),(color_arm,7)]:
  draw.line((u-20,v,u+20,v),fill=color,width=width);draw.line((u,v-20,u,v+20),fill=color,width=width)
 im.save(out/f'{task}-api-functional.jpg')
 report.append(dict(task=task,episode=0,actor=name,point_type='functional',point_index=idx,
  world_xyz=xyz.tolist(),uv=uv.tolist(),reference_frame=0,
  source='Actor.get_point: actor_pose @ scaled_functional_matrix',
  static_across_episode=task!='place_bread_skillet',
  camera_extrinsic_max_error=float(np.abs(E-np.array(row['head_extrinsic'])).max()),
  camera_intrinsic_scale=float(K[0,0]/row['head_intrinsic'][0][0]),
  camera_scaled_intrinsic_max_error=float(np.abs(K-np.diag([2,2,1])@np.array(row['head_intrinsic'])).max())))
(out/'projected.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
