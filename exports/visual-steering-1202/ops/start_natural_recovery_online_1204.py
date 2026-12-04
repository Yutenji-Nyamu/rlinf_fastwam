"""One ordinary pending task trial, using the live shared policy and original recovery pipeline."""
import json,os,subprocess,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
plan=json.loads((b/'collection-queue.json').read_text())
item=next(x for x in plan['episodes'] if x['task']=='handover_mic' and x['seed']==100000)
launch=b/'results/natural-recovery-online-1204-launch.json'
if launch.exists():
 print(launch.read_text());raise SystemExit(0)
used=int(subprocess.check_output(['nvidia-smi','-i','6','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
assert used<65000,f'Wait for memory: {used} MiB'
endpoint=None
for p in Path('/proc').glob('[0-9]*'):
 try:
  if p.stat().st_uid!=os.getuid():continue
  argv=(p/'cmdline').read_bytes().decode().split('\0')
  if str(b/'inference/batched_pi05.py') not in argv:continue
  environ=dict(v.split('=',1) for v in (p/'environ').read_bytes().decode().split('\0') if '=' in v)
  if environ.get('CUDA_VISIBLE_DEVICES')=='6':endpoint='http://127.0.0.1:'+argv[argv.index('--port')+1]
 except (FileNotFoundError,PermissionError):pass
assert endpoint
one={**plan,'partial':True,'episodes':[item],'execution_gpu':6,'policy_endpoint':endpoint,'defer_recovery':False,
     'progress_path':str(b/'results/natural-recovery-online-1204-progress.json')}
path=b/'results/natural-recovery-online-1204-plan.json';path.write_text(json.dumps(one,indent=2))
env={**os.environ,**json.loads((b/'inference-environment.json').read_text()),'CUDA_VISIBLE_DEVICES':'6',
     'RPENT_SHARED_POLICY':'1','RPENT_VISUAL_STAGE_TOOLS':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONPATH':str(b/'rpent')}
python='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
with (b/'results/natural-recovery-online-1204.log').open('a') as log:
 p=subprocess.Popen([python,'-uB',str(b/'inference/natural_failure_pipeline.py'),'--plan',str(path)],
     cwd=b/'rpent',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record=dict(time=time.time(),pid=p.pid,task=item['task'],seed=item['seed'],physical_gpu=6,prior_used_mib=used,
            policy_endpoint=endpoint,source='ordinary pending collection trial; no perturbation')
launch.write_text(json.dumps(record,indent=2));print(json.dumps(record))
