"""Review the 150 diverse visible trajectories before accepting the full queue."""
import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
entry="import sys,runpy;sys.path.append('/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages');runpy.run_path("+repr(str(B/'data/review_destination_points.py'))+",run_name='__main__')"
cmd=['/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python','-uB','-c',entry,'--root',str(D),'--gallery-only','--workers','8']
logpath=B/'results'/f'v4-gallery-review-{time.time_ns()}.log'
with logpath.open('w') as log:
 p=subprocess.Popen(cmd,cwd=B/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,time=time.time(),episodes=150,workers=8,version='task_goal_v4',log=str(logpath))))
