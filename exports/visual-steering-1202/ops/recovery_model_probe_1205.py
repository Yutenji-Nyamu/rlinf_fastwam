"""Compare inexpensive teachers on the same two retained natural failures."""
import concurrent.futures,json,os,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
OUT=D/'model-probe-1205';OUT.mkdir(exist_ok=True)
env={**os.environ,**json.loads((B/'inference-environment.json').read_text()),'RPENT_SHARED_POLICY':'1',
     'RPENT_CAPTURE_CAMERAS':'policy3','RPENT_RAY_SPP':'8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
     'PYTHONPATH':str(B/'rpent')+':'+str(B/'inference')}
env.pop('CODEX_SERVICE_TIER',None)
template=json.loads((B/'inference/agent_monitor_smoke_argv.json').read_text());arg=lambda k:template[template.index(k)+1]
plans=[json.loads(p.read_text()) for p in sorted((D/'natural-rollouts/beat_block_hammer').glob('seed-*/recovery-plan.json'),key=lambda p:p.stat().st_mtime,reverse=True)]
endpoints={}
for p in plans:
 if p['execution_gpu'] not in endpoints:endpoints[p['execution_gpu']]=p['policy_endpoint']
assert set(endpoints)=={5,6}
cases=[('click_bell',100003),('beat_block_hammer',100056)]
def card(gpu,model):
 rows=[]
 for task,seed in cases:
  source=D/'natural-rollouts'/task/f'seed-{seed}'
  entry=json.loads((source/'failure-entry.json').read_text())
  out=OUT/f'{task}-{seed}-{model}'
  argv=[arg('--pi05-python')]
  python='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
  argv=[python,'-uB',str(B/'inference/behavior_recovery_smoke.py')]
  for k in ['--vla-backend','--pi05-python','--pi05-rlinf-repo','--vla-model-path','--task-config']:argv += [k,arg(k)]
  argv += ['--cuda-device',str(gpu),'--vla-endpoint',endpoints[gpu],'--task-name',task,'--seed',str(seed),
    '--output-dir',str(out),'--request-json',str(source/'policy/request.json'),'--replay-source-run',str(source/'policy'),
    '--replay-prefix-steps',str(entry['prefix_steps']),'--teacher-script',str(out/'teacher.py'),
    '--teacher-task-source',str(B/f'robotwin-source-cache/envs/{task}.py'),'--teacher-wait-seconds','360','--max-episode-steps','2000']
  start=time.time()
  from sys import path;path.insert(0,str(B/'inference'))
  from natural_failure_pipeline import execute
  if out.exists():
   receipt=json.loads((out/'receipt.json').read_text()) if (out/'receipt.json').exists() else {};rc=None
  else:
   child_env={**env,'CUDA_VISIBLE_DEVICES':str(gpu),'RPENT_TEACHER_MODEL':model,'RPENT_TEACHER_EFFORT':'high'}
   with (OUT/f'{task}-{model}.log').open('w') as log:
    child=subprocess.Popen(argv,env=child_env,cwd=B/'rpent',stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:rc=child.wait(timeout=900)
    except subprocess.TimeoutExpired:
     import signal;os.killpg(child.pid,signal.SIGTERM);rc=124
   receipt=json.loads((out/'receipt.json').read_text()) if (out/'receipt.json').exists() else {}
  row=dict(task=task,seed=seed,model=model,effort='high',gpu=gpu,seconds=time.time()-start,
      returncode=rc,success=receipt.get('successful_teacher_candidate',False),receipt=receipt,output=str(out))
  rows.append(row);(OUT/f'{model}-progress.json').write_text(json.dumps(rows,indent=2))
 return rows
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 result=list(pool.map(lambda pair:card(*pair),[(5,'gpt-6-luna'),(6,'gpt-6.1-terra')]))
(OUT/'complete.json').write_text(json.dumps(dict(time=time.time(),rows=sum(result,[])),indent=2))
