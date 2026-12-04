import json,os,subprocess
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
with (B/'results/multi-review-v2-export.log').open('w') as log:
 p=subprocess.Popen(['/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python','-uB',str(B/'ops/export_multi_episode_review_1204.py')],env=env,cwd=B,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'pid':p.pid,'log':str(B/'results/multi-review-v2-export.log')}))
