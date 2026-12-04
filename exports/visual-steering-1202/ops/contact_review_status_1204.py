"""Summarize the nine explicitly selected semantic rechecks and current source diff."""
import json, subprocess, time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
extra=json.loads((D/'quality-review-extra-1204.json').read_text())
out={'time':time.time(),'extra_requests':extra,'reviews':[]}
for task,episodes in [('lift_pot',[1,20,22,31]),('dump_bin_bigbin',[10,18,44]),('place_empty_cup',[4]),('put_bottles_dustbin',[30])]:
 for ep in episodes:
  label=D/'annotations'/task/f'episode_{ep:06d}.json'
  candidates=list((D/'annotation-review-1204'/task).glob(f'*{ep:04d}*.review.json'))
  row={'task':task,'episode':ep,'review_paths':[str(p) for p in candidates]}
  row['reviews']=[json.loads(p.read_text()) for p in candidates]
  if label.exists():
   obj=json.loads(label.read_text());row['segments']=obj.get('segments');row['label_mtime']=label.stat().st_mtime
  out['reviews'].append(row)
(B/'results/contact-review-progress-1204.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False))
for repo in ['rpent','rpent-latest']:
 print(repo,subprocess.check_output(['git','diff','--stat'],cwd=B/repo,text=True))
