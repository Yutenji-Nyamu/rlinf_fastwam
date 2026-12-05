"""Retry the actual offscreen-source example after correcting the shared prompt."""
import json,os,subprocess,time,sys
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
task='put_bottles_dustbin' if len(sys.argv)>1 and sys.argv[1]=='bin' else 'grab_roller'
p=D/'target-review-1205'/task/'episode_000030.json'
r=json.loads(p.read_text());backup=p.with_suffix('.before-offscreen-source-fix.json')
if not backup.exists():backup.write_text(json.dumps(r,indent=2))
feedback='Actual raw f0: the right roller end itself leaves the lower image edge. The new shared prompt permits its verified future grasp as an edge-disc bearing. This differs from a visible handle with an inaccurate TCP proxy. Do not invent an image point.'
if task=='put_bottles_dustbin':feedback='We inspected all head/left-wrist/right-wrist frames127,138,161,180,196. Head138 clearly shows the red-labeled bottle at approximately full-image pixel[30,260]; wrist views confirm the same red-capped bottle inside the bin. Previous claim that no supplied head frame shows it was wrong. Use a visible image contact source for the attempted grasp if supported; keep attempted wording and no verified grasp event: original notes deliberately excluded close196/open264 because the bottle was not held. Bottle settles between127 and138, so do not call the old image point a tracked/stationary bottle coordinate. No arbitrary TCP target for this unsuccessful reaching attempt.'
r.update(attempt=0,human_review_feedback=feedback)
p.write_text(json.dumps(r,indent=2))
entry="import sys,json;from pathlib import Path;sys.path[:0]=["+repr(str(B/'data'))+","+repr(str(B/'inference'))+"];sys.path.append('/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages');from review_destination_points import review;d=Path("+repr(str(D))+");c=next(c for c in json.loads((d/'source_manifest.json').read_text())['sources'] if c['name']=="+repr(task)+");print(json.dumps(review(c,30,d)),flush=True)"
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
with (B/'results'/('bin30-contact-retry-1205.log' if task=='put_bottles_dustbin' else 'offscreen-roller-retry-1205.log')).open('w') as log:
 child=subprocess.Popen(['/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python','-uB','-c',entry],cwd=B/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=child.pid,time=time.time())))
