"""Put observed review failures back into the existing annotation retry path."""
import json,time
from pathlib import Path
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
cases=[dict(task='place_bread_skillet',episode=0,segments=[1],feedback=
 'Actual f88 image: the old f0 pan-center cross now falls on the handle/gripper. In segment1 the pan is being repositioned and the bread hand merely waits; omit its target until depositing begins. At segment2 use the current pan interior. Do not follow a wrist or reuse stale receiver coordinates.')]
for task,episodes,feedback in [
 ('dump_bin_bigbin',[0,23,48],'A verified fixed-task large-bin opening candidate is now supplied with world geometry and provenance. Use that receiving opening, not small-bin rim or moving wrist, including its honest offscreen bearing.'),
 ('shake_bottle',[0,31,36],'Use the new motion-target visibility contract. For each future half-stroke, use the same visible bottle part; when fully offscreen use verified edge direction and phase_instruction. Do not replace goals with current tracking.'),
 ('shake_bottle_horizontally',[0,17,32],'The bottle really leaves the head image at some future endpoints. Use visibility=offscreen plus edge_direction and half-stroke phase_instruction there; visible endpoints use the same visible bottle part. No invented edge object.'),
 ('lift_pot',[0,3],'The pinned expert closes grippers to .5 in the air before grasp_actor makes handle contact. There is no grasp transition inside approach. Mark actual left/right handles with image or sim_point, not recorded_grasp. Remove contact circles in the lift stage. Do not retrieve an old grasp from elsewhere.')]:
 for ep in episodes:cases.append(dict(task=task,episode=ep,segments=[],feedback=feedback))
selected={(c['task'],c['episode']) for c in cases}
for p in (D/'target-review-1205').glob('*/episode_*.json'):
 if p.name.count('.')!=1:continue
 r=json.loads(p.read_text())
 if r.get('version')=='task_goal_v4' and r.get('status')=='error' and (r['task'],r['episode']) not in selected:
  cases.append(dict(task=r['task'],episode=r['episode'],segments=[],feedback='Retry after the completed first pass. Return image coordinates only for supplied raw head frames. Previous failure: '+r.get('error','')))
for case in cases:
 p=D/'target-review-1205'/case['task']/f"episode_{case['episode']:06d}.json"
 r=json.loads(p.read_text());backup=p.with_suffix('.before-human-feedback.json')
 if not backup.exists():backup.write_text(json.dumps(r,ensure_ascii=False,indent=2))
 r.update(status='needs_frames',attempt=0,human_review_feedback=case['feedback'])
 for s in r.get('response',{}).get('segments',[]):
  if s['segment'] in case['segments']:s['unresolved']=True
 p.write_text(json.dumps(r,ensure_ascii=False,indent=2))
 label=D/'annotations'/case['task']/p.name;a=json.loads(label.read_text());a['target_review_pending']=case['feedback']
 tmp=label.with_suffix('.next');tmp.write_text(json.dumps(a,ensure_ascii=False,indent=2));tmp.replace(label)
(D/'human-visual-feedback-1205.json').write_text(json.dumps(dict(time=time.time(),cases=cases),ensure_ascii=False,indent=2))
print(json.dumps(cases))
