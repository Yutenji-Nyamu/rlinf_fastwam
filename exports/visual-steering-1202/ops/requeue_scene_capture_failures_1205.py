"""Drain current trials and retry only zero-action failures from the fixed dtype bug."""
import json,os,signal,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');R=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')
receipt=B/'results/capture-type-requeue-1205.json'
def processes():
 rows={}
 for p in Path('/proc').glob('[0-9]*'):
  try:
   if p.stat().st_uid!=1003:continue
   st=(p/'stat').read_text().rsplit(')',1)[1].split()
   if st[0]!='Z':rows[int(p.name)]=dict(ppid=int(st[1]),cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode())
  except OSError:pass
 return rows
if os.environ.get('RPENT_CAPTURE_REQUEUE_CHILD')!='1':
 rows=processes();pids=[p for p,r in rows.items() if str(B/'inference/parallel_natural_collection.py')+' --plan ' in r['cmd']]
 assert len(pids)==1
 pid=pids[0];os.kill(pid,signal.SIGSTOP)
 record=dict(time=time.time(),state='draining_existing_trials',pid=pid,cmd=rows[pid]['cmd']);receipt.write_text(json.dumps(record))
 with (B/'results/capture-type-requeue-1205.log').open('w') as log:
  child=subprocess.Popen(['/usr/bin/python3','-uB',str(B/'ops/requeue_scene_capture_failures_1205.py')],env={**os.environ,'RPENT_CAPTURE_REQUEUE_CHILD':'1'},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print(json.dumps(dict(**record,helper_pid=child.pid)))
else:
 record=json.loads(receipt.read_text());pid=record['pid'];deadline=time.monotonic()+3600
 while True:
  rows=processes();assert rows[pid]['cmd']==record['cmd'];desc={pid}
  for _ in range(20):desc|={p for p,r in rows.items() if r['ppid'] in desc}
  active=[p for p in desc if any(s in rows[p]['cmd'] for s in ['natural_failure_pipeline.py','agent_smoke.py','behavior_recovery_smoke.py','env_server.py'])]
  if not active:break
  if time.monotonic()>deadline:
   os.kill(pid,signal.SIGCONT);record.update(state='resumed_after_drain_budget',time=time.time());receipt.write_text(json.dumps(record));raise SystemExit(1)
  time.sleep(5)
 repaired=[]
 for p in R.glob('*/seed-*/done.json'):
  r=json.loads(p.read_text());log=p.parent/'policy.log'
  if r['status']!='infrastructure_skipped' or not log.exists():continue
  if "Cannot cast ufunc 'multiply' output from dtype('float64') to dtype('int64')" not in log.read_text(errors='replace'):continue
  result=p.parent/'policy/collection.json'
  if result.exists() and json.loads(result.read_text()).get('policy_actions')!=0:continue
  backup=p.with_name('done.capture-type-error-1205.json');assert not backup.exists();p.rename(backup)
  repaired.append(dict(task=r['task'],seed=r['seed']))
 for child in desc-{pid}:
  try:os.kill(child,signal.SIGTERM)
  except ProcessLookupError:pass
 time.sleep(2);os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
 record.update(state='handed_to_existing_owner',time=time.time(),requeued=repaired)
 receipt.write_text(json.dumps(record,indent=2));print(json.dumps(record))
