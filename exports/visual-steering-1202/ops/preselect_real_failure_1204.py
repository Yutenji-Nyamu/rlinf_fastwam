"""Prepare one observed failure entry on CPU while the natural wave finishes."""
import json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
plan=json.loads((B/'collection-queue.json').read_text());root=Path(plan['output'])
for p in sorted(root.glob('*/seed-*/done.json')):
 row=json.loads(p.read_text());dest=p.parent/'failure-entry.json'
 if row['status']!='natural_failure' or not row.get('recovery_deferred') or dest.exists():continue
 launch=p.parent/'failure-selection-cpu-launch.json'
 if launch.exists():continue
 env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),
      'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONPATH':str(B/'rpent')}
 argv=['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-uB',
       str(B/'inference/select_failure_entry.py'),'--run',row['policy_run'],
       '--task-source',str(Path(plan['source_cache'])/'envs'/f"{row['task']}.py"),'--output',str(dest)]
 with (p.parent/'selection.log').open('w') as log:
  child=subprocess.Popen(argv,cwd=B/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt=dict(time=time.time(),pid=child.pid,task=row['task'],seed=row['seed'],policy_actions=row['policy_actions'],
              output=str(dest),source='actual_policy_failure',gpu_used=False)
 launch.write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt));break
