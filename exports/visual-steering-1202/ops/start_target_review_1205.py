"""Bounded first pilot; full queue uses the identical reviewer after visual acceptance."""
import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'',
 'PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
entry="import sys,runpy;sys.path.append('/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages');runpy.run_path("+repr(str(B/'data/review_destination_points.py'))+",run_name='__main__')"
argv=['/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python','-uB','-c',entry,
 '--root',str(D),'--tasks','beat_block_hammer','dump_bin_bigbin','handover_block','handover_mic',
 'place_bread_skillet','put_object_cabinet','shake_bottle','shake_bottle_horizontally','--limit','1','--workers','4']
with (B/'results/target-review-pilot-1205.log').open('w') as log:
 p=subprocess.Popen(argv,cwd=B/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(pid=p.pid,time=time.time(),argv=argv,cpu_only=True)
(B/'results/target-review-pilot-1205.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
