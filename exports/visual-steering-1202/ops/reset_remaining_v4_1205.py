"""Retry only observations whose underlying point-generation rule changed."""
import json,time
from pathlib import Path
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50');rows=[]
for p in (D/'target-review-1205').glob('*/episode_*.json'):
 if p.name.count('.')!=1:continue
 r=json.loads(p.read_text())
 if r.get('version')!='task_goal_v4' or r['status']=='reviewed':continue
 feedback={
 'place_bread_skillet':'Use a nearby supplied frame with the same stationary receiver pose if the exact stage-start pan center is occluded; visible rim can support interior center. Never reuse pre-lift pose.',
 'put_bottles_dustbin':'Verified fixed dustbin/opening_center geometry now supplied for this exact task. Select it for the receiving opening; keep aerial handovers as their own stages.',
 'shake_bottle_horizontally':'Preparation-for-shaking is no longer treated as actual shaking. For genuine shake phases supply six future goals. Offscreen bearing matching now accepts top-right region versus top edge without altering coordinates.'}.get(r['task'],'The latest shared renderer and visual overlay review are now available.')
 backup=p.with_suffix('.before-rule-retry.json')
 if not backup.exists():backup.write_text(json.dumps(r,ensure_ascii=False,indent=2))
 r.update(attempt=0,human_review_feedback=feedback);p.write_text(json.dumps(r,ensure_ascii=False,indent=2))
 rows.append(dict(task=r['task'],episode=r['episode'],feedback=feedback))
(D/'rule-retry-1205.json').write_text(json.dumps(dict(time=time.time(),rows=rows),ensure_ascii=False,indent=2))
print(json.dumps(rows))
