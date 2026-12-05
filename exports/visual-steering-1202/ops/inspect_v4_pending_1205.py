import collections,json
from pathlib import Path
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50');rows=[]
for p in (D/'target-review-1205').glob('*/episode_*.json'):
 if p.name.count('.')!=1:continue
 r=json.loads(p.read_text())
 if r.get('version')!='task_goal_v4' or r['status']=='reviewed':continue
 rows.append(dict(task=r['task'],episode=r['episode'],status=r['status'],attempt=r.get('attempt'),error=r.get('error'),traceback=r.get('traceback'),
  unresolved=[dict(segment=s['segment'],note=s.get('note'),arms=s.get('arms')) for s in r.get('response',{}).get('segments',[]) if s['unresolved']]))
print(json.dumps(dict(counts=dict(collections.Counter(r['status'] for r in rows)),rows=rows),ensure_ascii=False))
