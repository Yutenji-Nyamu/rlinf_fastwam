"""Apply the reviewed two-role mapping to all 50 expert tasks, retaining originals."""
import collections,copy,json,sys,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path.insert(0,str(B/'data'))
from point_semantics import apply_semantics
from robotwin50_language import validate_labels
rows=[]
for path in sorted((D/'annotations').glob('*/episode_*.json')):
 a=json.loads(path.read_text());old=copy.deepcopy(a)
 req=json.loads((D/'requests'/a['task']/path.name).read_text()) if (D/'requests'/a['task']/path.name).exists() else None
 if req is None:
  # The two source-reviewed block-stacking tasks have no operation or holding goals.
  assert not any(s.get('operation_points') for s in a['segments']) and a['task'] not in ('adjust_bottle','pick_diverse_bottles','pick_dual_bottles','lift_pot'),a['task']
  a['point_semantics']='source-disc_target-cross-v2'
 else:apply_semantics(a,req['native_frame_indices'])
 frames=a['segments'][-1]['end_frame']+1
 validate_labels(a,a['task'],a['episode_index'],frames)
 backup=D/'annotation-semantics-v2-before'/a['task']/path.name
 if a!=old:
  backup.parent.mkdir(parents=True,exist_ok=True)
  if not backup.exists():backup.write_text(json.dumps(old,ensure_ascii=False,indent=2))
  tmp=path.with_suffix('.next');tmp.write_text(json.dumps(a,ensure_ascii=False,indent=2));tmp.replace(path)
 roles=collections.Counter(p['semantic_role'] for s in a['segments'] for p in s.get('operation_points',[]))
 rows.append(dict(task=a['task'],episode=a['episode_index'],changed=a!=old,roles=dict(roles),
   holding_goals=sum(len(s.get('spatial_targets',[])) for s in a['segments'])))
assert len(rows)==2500 and len({r['task'] for r in rows})==50
result=dict(time=time.time(),episodes=len(rows),tasks=50,changed=sum(r['changed'] for r in rows),
 semantics='source-disc_target-cross-v2',rows=rows)
(B/'results/two-point-semantics-1204.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
