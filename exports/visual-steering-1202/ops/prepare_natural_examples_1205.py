"""Two retained natural failures, recovered by actual executed programs, through joint labeling."""
import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
O=D/'natural-recovery-examples-1205';O.mkdir(exist_ok=True)
DP='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
AP='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
rows=[json.loads((D/'natural-rollouts'/task/f'seed-{seed}/done.json').read_text()) for task,seed in [('beat_block_hammer',100024),('grab_roller',100047)]]
assert all(r['status']=='recovered' and r['failure']['source']=='actual_policy_failure' for r in rows)
collection=O/'selected-collection.json';collection.write_text(json.dumps(dict(complete=True,episodes=rows),indent=2))
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
if os.environ.get('RPENT_TWO_EXAMPLES_CHILD')!='1':
 with (O/'prepare.log').open('w') as log:
  p=subprocess.Popen(['/usr/bin/python3','-uB',str(B/'ops/prepare_natural_examples_1205.py')],cwd=B/'rpent',env={**env,'RPENT_TWO_EXAMPLES_CHILD':'1'},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print(json.dumps(dict(pid=p.pid,output=str(O),time=time.time())))
else:
 plan=json.loads((B/'collection-queue.json').read_text())
 if not (O/'source_manifest.json').exists():
  subprocess.run([DP,'-uB',str(B/'data/prepare_collected_successes.py'),'--collection',str(collection),'--expert-manifest',str(D/'source_manifest.json'),'--output',str(O)],env=env,check=True)
 command=[AP,'-uB',str(B/'data/robotwin50_annotate.py'),'--root',str(O),'--source-cache',plan['source_cache'],'--workers','2']
 for attempt in range(2):
  result=subprocess.run(command,env=env,check=False)
  if result.returncode==0:break
 assert result.returncode==0,'Two examples need explicit label repair; see prepare.log'
 subprocess.run([DP,'-uB',str(B/'data/robotwin50_pipeline.py'),'build','--manifest',str(O/'source_manifest.json'),'--annotations',str(O/'annotations'),'--output',str(O/'joint'),'--resume'],env=env,check=True)
 (O/'PREPARED.json').write_text(json.dumps(dict(time=time.time(),episodes=2,source='actual_policy_failure',joint=str(O/'joint'))))
