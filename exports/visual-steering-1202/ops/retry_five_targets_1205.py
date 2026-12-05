"""One escalation for the five visible cases after clarifying native task semantics."""
import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
selected=[('scan_object',0),('scan_object',30),('scan_object',46),('click_alarmclock',0),('adjust_bottle',4)]
for task,ep in selected:
 p=D/'target-review-1205'/task/f'episode_{ep:06d}.json';r=json.loads(p.read_text())
 if r['status']=='reviewed':continue
 backup=p.with_suffix('.before-final-escalation.json')
 if not backup.exists():backup.write_bytes(p.read_bytes())
 if 'model_not_in_accessible_catalog' in r.get('error',''):r=json.loads(backup.read_text())
 r['attempt']=1;r['escalation_reason']='verified contact geometry and native face semantics; one retry for timeout'
 p.write_text(json.dumps(r))
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
entry="import sys,runpy;sys.path.append('/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages');runpy.run_path("+repr(str(B/'data/review_destination_points.py'))+",run_name='__main__')"
cmd=['/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python','-uB','-c',entry,'--root',str(D),'--workers','3','--gallery-only','--tasks','scan_object','click_alarmclock','adjust_bottle','--model','gpt-6.1-sol']
with (B/'results/five-targets-escalation-1205.log').open('w') as log:
 p=subprocess.Popen(cmd,cwd=B/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,time=time.time(),cases=selected,model='gpt-6.1-sol',effort='high')))
