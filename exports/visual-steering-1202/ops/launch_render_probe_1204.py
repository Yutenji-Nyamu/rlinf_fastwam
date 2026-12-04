import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'5',
 'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
assert json.loads((B/'collection-queue.json').read_text())['physical_gpus']==[5,6]
with (B/'results/render-probe-1204.log').open('w') as log:
 p=subprocess.Popen(['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',str(B/'ops/probe_render_cost_1204.py')],cwd=B/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,gpu=5,log=str(B/'results/render-probe-1204.log'),purpose='same scene three SPP settings; no policy or data budget change')))
