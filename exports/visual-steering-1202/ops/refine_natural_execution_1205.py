"""Recheck two recovery labels using recorded tool counts, not unexecuted code."""
import json,os,subprocess,sys,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50');O=D/'natural-recovery-examples-1205'
AP='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python';DP='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
sys.path.insert(0,str(B/'data'))
from recovery_execution import recorded_execution_evidence
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(B/'rpent'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
if os.environ.get('RPENT_REFINE_TWO_CHILD')!='1':
 with (O/'refine-execution.log').open('w') as log:
  p=subprocess.Popen(['/usr/bin/python3','-uB',str(B/'ops/refine_natural_execution_1205.py')],env={**env,'RPENT_REFINE_TWO_CHILD':'1'},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print(json.dumps(dict(pid=p.pid,log=str(O/'refine-execution.log'))))
else:
 for p in (O/'requests').glob('*/episode_*.json'):
  request=json.loads(p.read_text());run=Path(request['execution_context']['source_run']);records=[]
  for phase in ['prefix_replay','teacher']:records.extend(json.loads(s) for s in (run/'native_steps'/phase/'steps.jsonl').read_text().splitlines())
  evidence=recorded_execution_evidence(run,records);assert evidence['tool_counts_match_recorded_teacher']
  request['execution_context'].update(evidence);p.write_text(json.dumps(request,ensure_ascii=False,indent=2))
  print(json.dumps(dict(task=request['task'],execution=evidence)),flush=True)
 mark=O/'PREPARED.json'
 if mark.exists():mark.rename(O/'PREPARED.before-execution-review.json')
 subprocess.run([AP,'-uB',str(B/'data/robotwin50_annotate.py'),'--root',str(O),'--source-cache',str(B/'robotwin-source-cache'),'--workers','2','--review-existing'],env=env,check=True)
 # The regular entry skips complete initial labels and invokes the same target review.
 subprocess.run([AP,'-uB',str(B/'data/robotwin50_annotate.py'),'--root',str(O),'--source-cache',str(B/'robotwin-source-cache'),'--workers','2'],env=env,check=True)
 target=O/'joint-execution-v2'
 subprocess.run([DP,'-uB',str(B/'data/robotwin50_pipeline.py'),'build','--manifest',str(O/'source_manifest.json'),'--annotations',str(O/'annotations'),'--output',str(target),'--resume'],env=env,check=True)
 mark.write_text(json.dumps(dict(time=time.time(),episodes=2,source='actual_policy_failure',joint=str(target),execution_counts_verified=True)))
 subprocess.run([DP,'-uB',str(B/'ops/export_natural_examples_1205.py')],env=env,check=True)
