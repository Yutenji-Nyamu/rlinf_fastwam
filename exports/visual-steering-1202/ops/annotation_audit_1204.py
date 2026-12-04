"""Find concrete semantic-review candidates; summarize coverage without changing labels."""
import collections,json,time
from pathlib import Path
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
rows=[];flags=[];samples=[];missing=[];counts={}
for task in sorted((d/'annotations').iterdir()):
 if not task.is_dir():continue
 labels=[]
 for p in sorted(task.glob('episode_*.json')):
  a=json.loads(p.read_text());labels.append(a)
  request=d/'requests'/task.name/p.name
  q=json.loads(request.read_text()) if request.exists() else None
  issues=[]
  for i,s in enumerate(a['segments']):
   # One operation target per acting arm is the current renderer's contract.
   if len(s.get('operation_points',[]))>len({v['arm'] for v in s.get('operation_points',[])}):issues.append([i,'multiple operation points for one arm'])
   if any(v['reference_frame']>s['start_frame'] for v in s.get('operation_points',[])):issues.append([i,'operation reference after step start: inspect moving-target mismatch'])
   if any(v['arm'] not in s['arms'] for v in s.get('verified_events',[])):issues.append([i,'event arm absent from current arms'])
   if q and 'retreat' in s['semantic_phase'].lower() and s.get('verified_events'):issues.append([i,'retreat retains events: inspect whether points disappear'])
   if not s.get('verified_events') and not s.get('operation_points') and any(w in s['instruction'].lower() for w in ['press','rotate','open the','turn the','shake','hammer']):issues.append([i,'operation language without any visual point'])
  if issues:flags.append(dict(task=task.name,episode=a['episode_index'],issues=issues))
  rows.append(dict(task=task.name,episode=a['episode_index'],segments=len(a['segments']),method=a['provenance']['method']))
 counts[task.name]=len(labels)
 for ep in range(50):
  if not (task/f'episode_{ep:06d}.json').exists():missing.append(dict(task=task.name,episode=ep))
 if labels:samples.append(labels[0])
out=dict(time=time.time(),labels=len(rows),counts=counts,methods=dict(collections.Counter(r['method'] for r in rows)),
         missing=missing,flags=flags,samples=samples)
(d/'annotation-audit-1204.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='samples'},ensure_ascii=False))
