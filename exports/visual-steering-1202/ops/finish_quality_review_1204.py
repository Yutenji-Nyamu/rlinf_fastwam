"""Resume only unfinished per-task/corner-case reviews after the current review."""
import json,os,subprocess,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
old=json.loads((d/'quality-review-1204-launch.json').read_text())['pid']
def active(pid):
 try:
  p=Path(f'/proc/{pid}')
  return b'--review-existing' in (p/'cmdline').read_bytes() and (p/'stat').read_text().split()[2]!='Z'
 except FileNotFoundError:return False
while active(old):time.sleep(15)
env={**os.environ,**json.loads((b/'inference-environment.json').read_text()),
     'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
python='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
while True:
 selected=[]
 extra_path=d/'quality-review-extra-1204.json'
 extra={(x['task'],x['episode']):x.get('recheck_after',0) for x in json.loads(extra_path.read_text())} if extra_path.exists() else {}
 for task in sorted((d/'annotations').iterdir()):
  if not task.is_dir():continue
  for i,p in enumerate(sorted(task.glob('episode_*.json'))):
   label=json.loads(p.read_text())
   future=any(v['reference_frame']>s['start_frame'] for s in label['segments'] for v in s.get('operation_points',[]))
   if (i==0 or future or (task.name,label['episode_index']) in extra) and (d/'requests'/task.name/p.name).is_file():
    review=d/'annotation-review-1204'/task.name/(p.stem+'.review.json')
    if not review.is_file() or json.loads(review.read_text()).get('time',0)<extra.get((task.name,label['episode_index']),0):
     selected.append(dict(task=task.name,episode=label['episode_index']))
 count=len(list((d/'annotations').glob('*/episode_*.json')))
 selected.sort(key=lambda x:(0 if (x['task'],x['episode']) in extra else 1,x['task'],x['episode']))
 record=dict(time=time.time(),expert_labels=count,pending_reviews=selected)
 (d/'quality-review-pending-1204.json').write_text(json.dumps(record,indent=2))
 if not selected:
  if count>=2500:
   (d/'QUALITY_REVIEW_COMPLETE.json').write_text(json.dumps(record,indent=2));break
  time.sleep(30);continue
 request=d/'quality-review-retry-1204.json';request.write_text(json.dumps(selected))
 cmd=[python,'-uB',str(b/'data/robotwin50_annotate.py'),'--root',str(d),
      '--source-cache',str(b/'robotwin-source-cache'),'--request-list',str(request),
      '--review-existing','--resume-evidence','--workers','2','--timeout','600']
 result=subprocess.run(cmd,cwd=b/'rpent',env=env)
 if result.returncode:time.sleep(30)
print(json.dumps(dict(time=time.time(),event='targeted_quality_review_complete')))
