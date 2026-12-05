import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
python='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
entry="import runpy;runpy.run_path("+repr(str(B/'ops/export_multi_episode_review_1204.py'))+",run_name='__main__');runpy.run_path("+repr(str(B/'ops/package_local_review_1205.py'))+",run_name='__main__')"
with (B/'results/v4-gallery-export.log').open('w') as log:
 p=subprocess.Popen([python,'-uB','-c',entry],cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=p.pid,time=time.time())))
