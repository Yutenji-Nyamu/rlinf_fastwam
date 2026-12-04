"""Report every task's applied roles and any literal shape words in fine language."""
import collections,json,re,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
tasks={};mentions=[]
for p in (D/'annotations').glob('*/episode_*.json'):
 a=json.loads(p.read_text());assert a['point_semantics']=='source-disc_target-cross-v2'
 row=tasks.setdefault(a['task'],dict(episodes=0,grasp_events=0,release_events=0,source_operations=0,target_operations=0,holding_goals=0))
 row['episodes']+=1
 for s in a['segments']:
  for e in s['verified_events']:row[e['kind']+'_events']+=1
  for x in s.get('operation_points',[]):row[x['semantic_role']+'_operations']+=1
  row['holding_goals']+=len(s.get('spatial_targets',[]))
  if re.search(r'\b(circle|disc|cross|plus|dot|marker)\b|圆|十字',s['instruction'],re.I):
   mentions.append(dict(task=a['task'],episode=a['episode_index'],instruction=s['instruction']))
assert len(tasks)==50 and all(r['episodes']==50 for r in tasks.values())
out=dict(time=time.time(),tasks=tasks,literal_marker_mentions=mentions,episodes=2500)
(B/'results/point-role-audit-1204.json').write_text(json.dumps(out,indent=2))
print(json.dumps(dict(tasks=len(tasks),episodes=2500,literal_marker_mentions=mentions)))
