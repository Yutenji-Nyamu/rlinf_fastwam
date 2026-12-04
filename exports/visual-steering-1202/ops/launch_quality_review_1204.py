"""Continue missing labels, then review every task sample and actual corner-case candidates."""
import json,os,subprocess,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
env={**os.environ,**json.loads((b/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
python='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
base=[python,'-uB',str(b/'data/robotwin50_annotate.py'),'--root',str(d),'--source-cache',str(b/'robotwin-source-cache'),'--timeout','600']
selected={}
for task in sorted((d/'annotations').iterdir()):
 if not task.is_dir():continue
 for i,p in enumerate(sorted(task.glob('episode_*.json'))):
  a=json.loads(p.read_text())
  future=any(v['reference_frame']>s['start_frame'] for s in a['segments'] for v in s.get('operation_points',[]))
  if (i==0 or future) and (d/'requests'/task.name/p.name).exists():selected[(task.name,a['episode_index'])]=dict(task=task.name,episode=a['episode_index'],reason='future-frame operation point' if future else 'first complete sample per task')
rows=list(selected.values());rows.sort(key=lambda r:(0 if r['task'] in ['shake_bottle','dump_bin_bigbin','turn_switch'] else 1,r['episode'],r['task']))
request=d/'quality-review-selected-1204.json';request.write_text(json.dumps(rows,indent=2))
launch=d/'quality-review-1204-launch.json'
if launch.exists():
 old=json.loads(launch.read_text());p=Path(f'/proc/{old["pid"]}/cmdline')
 if p.exists() and b'--review-existing' in p.read_bytes():raise RuntimeError('Existing quality review is already running')
with (d/'quality-review-1204.log').open('a') as log:
 cmd=base+['--request-list',str(request),'--review-existing','--resume-evidence','--workers','2']
 p=subprocess.Popen(cmd,cwd=b/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record=dict(time=time.time(),pid=p.pid,episodes=len(rows),workers=2,command=cmd)
launch.write_text(json.dumps(record,indent=2));print(json.dumps(record))
