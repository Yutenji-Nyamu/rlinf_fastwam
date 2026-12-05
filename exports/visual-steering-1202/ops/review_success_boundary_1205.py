"""Return an observed early grasp-completion boundary to the original labeler."""
import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');O=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-success-examples-1205')
feedback='The first pass ended the acquire stage BEFORE recorded right grasp native65, then labeled the next stage already held. Inspect actual frames around the recorded grasp. Correct the acquire/lift boundary using native_frame_indices; event frame is prior phase endpoint. Do not invent timestamps or hide the source to bypass this mismatch. Clear acquired source discs under the current contract.'
p=O/'boundary-review-request.json';p.write_text(json.dumps([dict(task='adjust_bottle',episode=0,error=feedback)]))
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
plan=json.loads((B/'collection-queue.json').read_text())
cmd=['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',str(B/'data/robotwin50_annotate.py'),'--root',str(O),'--source-cache',plan['source_cache'],'--workers','1','--review-existing','--resume-evidence','--request-list',str(p)]
with (O/'boundary-review.log').open('w') as log:
 child=subprocess.Popen(cmd,cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=child.pid,time=time.time(),model='gpt-6.1-terra',effort='medium',feedback=feedback)))
