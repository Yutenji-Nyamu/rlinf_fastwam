"""Correct the newly observed moving-receiver phase in an actual policy success."""
import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');O=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-success-examples-1205')
feedback='Actual generated f87 has a cyan source floating in empty space: red block is still at upper left. At f155 the same pixel is on the presented block. The existing segment87-224 combines moving the donor INTO the handover pose and receiver acquisition. Split these using actual observed motion; donor transport uses an aerial target without early receiver source. Only the receiving stage uses a visible exposed block part from its current starting view. Do not apply the serial expert timing to this natural policy rollout. Preserve actual actions/events and other correct stages.'
p=O/'handover-review-request.json';p.write_text(json.dumps([dict(task='handover_block',episode=0,error=feedback)]))
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
plan=json.loads((B/'collection-queue.json').read_text())
cmd=['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',str(B/'data/robotwin50_annotate.py'),'--root',str(O),'--source-cache',plan['source_cache'],'--workers','1','--review-existing','--resume-evidence','--request-list',str(p)]
with (O/'handover-review.log').open('w') as log:
 child=subprocess.Popen(cmd,cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=child.pid,time=time.time(),model='gpt-6.1-terra',effort='medium',feedback=feedback)))
