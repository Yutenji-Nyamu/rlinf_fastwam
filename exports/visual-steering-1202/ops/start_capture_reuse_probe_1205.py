import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
mem=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
gpu,free=next(tuple(map(int,l.split(','))) for l in mem.splitlines() if int(l.split(',')[0])==5);assert free>=5000,(gpu,free)
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':str(gpu),
 'RPENT_LAZY_CUROBO':'1','RPENT_CAPTURE_CAMERAS':'policy3','RPENT_RAY_SPP':'8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
with (B/'results/capture-reuse-probe-1205.log').open('w') as log:
 p=subprocess.Popen(['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',str(B/'ops/probe_capture_rgb_reuse_1205.py')],cwd=B/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,time=time.time(),gpu=gpu,free_mib=free)))
