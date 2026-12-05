import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
if os.environ.get('EVENING_GALLERY_CHILD')!='1':
 with (B/'results/evening-gallery-1205.log').open('w') as log:
  p=subprocess.Popen(['/usr/bin/python3','-uB',str(B/'ops/start_evening_gallery_1205.py')],cwd=B,env={**env,'EVENING_GALLERY_CHILD':'1'},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt=dict(pid=p.pid,time=time.time(),complete=False)
 (B/'results/evening-gallery-1205.json').write_text(json.dumps(receipt));print(json.dumps(receipt))
else:
 for script in ['export_multi_episode_review_1204.py','package_local_review_1205.py']:
  subprocess.run(['/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python','-uB',str(B/'ops'/script)],cwd=B,env=env,check=True)
 (B/'results/evening-gallery-1205.json').write_text(json.dumps(dict(complete=True,time=time.time())))
