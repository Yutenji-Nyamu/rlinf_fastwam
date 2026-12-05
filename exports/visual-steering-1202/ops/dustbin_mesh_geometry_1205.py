import json,os
from pathlib import Path
import numpy as np,trimesh
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
A=Path(json.loads((B/'inference-environment.json').read_text())['ROBOTWIN_ASSETS_PATH'])
p=A/'assets/objects/011_dustbin'
print('FILES',[(str(f.relative_to(p)),f.stat().st_size) for f in p.rglob('*') if f.is_file()])
visual=next(f for f in [p/'visual/base0.glb',p/'base0.glb',p/'textured0.obj'] if f.exists())
m=trimesh.load(visual,force='mesh');v=np.asarray(m.vertices);lo,hi=v.min(0),v.max(0)
result=dict(mesh=str(visual),vertices=len(v),bounds=[lo.tolist(),hi.tolist()],slices=[])
for f in [0.7,.8,.9,.95,.98,.99,.995]:
 level=lo[1]+f*(hi[1]-lo[1]);top=v[v[:,1]>=level]
 section=m.section(plane_origin=[0,level,0],plane_normal=[0,1,0])
 result['slices'].append(dict(f=f,y=level,top_bounds=[top.min(0).tolist(),top.max(0).tolist()],
  loops=[] if section is None else [dict(vertices=len(line),bounds=[line.min(0).tolist(),line.max(0).tolist()]) for line in section.discrete]))
print(json.dumps(result));(B/'results/dustbin-mesh-geometry-1205.json').write_text(json.dumps(result,indent=2))
print('CLEAN_CONFIG',(A/'task_config/demo_clean.yml').read_text() if (A/'task_config/demo_clean.yml').exists() else 'not at default path')
