import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'5',
 'RPENT_LAZY_CUROBO':'1','RPENT_CAPTURE_CAMERAS':'policy3','RPENT_RAY_SPP':'8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
env.pop('RPENT_RECOVERY_RECORD_DIR',None)
with (B/'results/lazy-curobo-probe-1205.log').open('w') as log:
 p=subprocess.Popen(['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',str(B/'ops/probe_lazy_curobo_1205.py')],cwd=B/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,time=time.time(),gpu=5,scope='one retained QPOS tape; original planning same pose')))
