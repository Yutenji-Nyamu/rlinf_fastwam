"""Drain this collector once, then apply the capacity derived from live measurements."""
import json,os,signal,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
out=B/'results/lazy-concurrency-transition-1205.json'

def processes():
 rows={}
 for p in Path('/proc').glob('[0-9]*'):
  try:
   if p.stat().st_uid!=os.getuid():continue
   s=(p/'stat').read_text().rsplit(')',1)[1].split()
   if s[0]=='Z':continue
   rows[int(p.name)]=dict(ppid=int(s[1]),cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode())
  except (FileNotFoundError,ProcessLookupError,PermissionError):pass
 return rows

if os.environ.get('RPENT_RESIZE_CHILD')!='1':
 assert (B/'results/lazy-curobo-deployed-1205.json').exists()
 rows=processes();roots=[p for p,r in rows.items() if str(B/'inference/parallel_natural_collection.py')+' --plan ' in r['cmd']]
 assert len(roots)==1
 pid=roots[0];os.kill(pid,signal.SIGSTOP)
 record=dict(time=time.time(),state='draining',coordinator=pid,cmd=rows[pid]['cmd'],natural=16,recovery=10,
  basis=dict(total_mib=81559,policy_mib=8548,lazy_env_mib=4176,full_env_mib=6562,
   predicted_natural_mib=8548+16*4176,predicted_recovery_mib=8548+10*6562))
 out.write_text(json.dumps(record,indent=2))
 with (B/'results/lazy-concurrency-transition-1205.log').open('w') as log:
  child=subprocess.Popen(['/usr/bin/python3','-uB',str(B/'ops/resize_lazy_collection_1205.py')],env={**os.environ,'RPENT_RESIZE_CHILD':'1'},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 record['transition_pid']=child.pid;out.write_text(json.dumps(record,indent=2));print(json.dumps(record))
else:
 record=json.loads(out.read_text());pid=record['coordinator'];deadline=time.monotonic()+1500
 while True:
  rows=processes();assert rows[pid]['cmd']==record['cmd']
  desc={pid}
  for _ in range(20):desc|={p for p,r in rows.items() if r['ppid'] in desc}
  active=[p for p in desc if any(x in rows[p]['cmd'] for x in ['natural_failure_pipeline.py','agent_smoke.py','behavior_recovery_smoke.py','env_server.py'])]
  if not active:break
  if time.monotonic()>deadline:
   os.kill(pid,signal.SIGCONT);record.update(state='drain_budget_reached_resumed',active=active,time=time.time());out.write_text(json.dumps(record,indent=2));raise SystemExit(1)
  time.sleep(5)
 planpath=B/'collection-queue.json';plan=json.loads(planpath.read_text());assert plan['physical_gpus']==[5,6]
 plan.update(envs_per_gpu=16,recovery_envs_per_gpu=10,lazy_curobo=True)
 tmp=planpath.with_suffix('.next');tmp.write_text(json.dumps(plan,indent=2));tmp.replace(planpath)
 for child in desc-{pid}:
  try:os.kill(child,signal.SIGTERM)
  except ProcessLookupError:pass
 time.sleep(3)
 os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
 record.update(state='handed_to_existing_owner',time=time.time(),stopped_subtree=sorted(desc))
 out.write_text(json.dumps(record,indent=2));print(json.dumps(record))
