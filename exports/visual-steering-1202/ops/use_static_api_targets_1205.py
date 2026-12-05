import json,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
rows=json.loads((B/'results/expert-geometry-pilot-1205/projected.json').read_text());changes=[]
for r in rows:
 if not r['static_across_episode']:continue
 p=D/'annotations'/r['task']/'episode_000000.json';label=json.loads(p.read_text())
 backup=D/'target-review-1205'/r['task']/'episode_000000.before-api.json'
 if not backup.exists():backup.write_bytes(p.read_bytes())
 for index,s in enumerate(label['segments']):
  selected=[q for q in s.get('operation_points',[]) if q.get('semantic_role')=='target' and
   (r['task']=='move_pillbottle_pad' or any(k in q['description'].lower() for k in ['peg','rack','hook']))]
  for q in selected:
   s['operation_points'].remove(q)
   s['spatial_targets']=[v for v in s.get('spatial_targets',[]) if v['arm']!=q['arm']]
   s['spatial_targets'].append(dict(arm=q['arm'],native_frame=0,world_xyz=r['world_xyz'],
    coordinate_source='seed_reconstructed_static_actor_functional',point_id=r['actor']+'/functional:'+str(r['point_index']),description=q['description']))
   changes.append(dict(task=r['task'],episode=0,segment=index,old_uv=q['uv_normalized'],new_uv=r['uv']))
 tmp=p.with_suffix('.next');tmp.write_text(json.dumps(label,indent=2));tmp.replace(p)
receipt=dict(time=time.time(),changes=changes,moving_receivers_changed=False)
(B/'results/static-api-targets-applied-1205.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
