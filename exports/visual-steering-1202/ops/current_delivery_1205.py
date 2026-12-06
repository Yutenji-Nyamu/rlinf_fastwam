"""Small live evidence: own collection outcomes, GPU usage and filesystem capacity."""
import collections,json,os,shutil,subprocess,sys,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path.insert(0,str(B/'data'))
from review_versions import review_is_current
configs={c['name']:c for c in json.loads((D/'source_manifest.json').read_text())['sources']}
plan=json.loads((B/'collection-queue.json').read_text());transition=json.loads((B/'results/lazy-concurrency-transition-1205.json').read_text())
done=[json.loads(p.read_text()) for p in (D/'natural-rollouts').glob('*/seed-*/done.json')]
review=[json.loads(p.read_text()) for p in (D/'target-review-1205').glob('*/episode_*.json') if p.name.count('.')==1]
current_review=sum(review_is_current(r,json.loads((D/'annotations'/r['task']/f"episode_{r['episode']:06d}.json").read_text()),configs[r['task']]) for r in review)
processes=[]
for p in Path('/proc').glob('[0-9]*'):
 try:
  if p.stat().st_uid!=1003:continue
  cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode();s=(p/'stat').read_text().rsplit(')',1)[1].split()
  if s[0]!='Z' and any(x in cmd for x in ['env_server.py','parallel_natural_collection.py','review_destination_points.py','agent_smoke.py','generate_teacher_program.py']):
   env={a.split('=',1)[0]:a.split('=',1)[1] for a in (p/'environ').read_bytes().decode().split('\0') if '=' in a}
   processes.append(dict(kind=next(x for x in ['env_server.py','parallel_natural_collection.py','review_destination_points.py','agent_smoke.py','generate_teacher_program.py'] if x in cmd),gpu=env.get('CUDA_VISIBLE_DEVICES'),pid=int(p.name)))
 except (OSError,ProcessLookupError):pass
gpu=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
meminfo={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if len(line.split())>=2 and line.split()[1].isdigit()}
new=[r for r in done if r.get('time',0)>transition['time']]
out=dict(time=time.time(),local_time=time.strftime('%Y-%m-%d %H:%M:%S'),
 plan={k:plan.get(k) for k in ['physical_gpus','envs_per_gpu','recovery_envs_per_gpu','episodes_per_task','lazy_curobo']},
 collection=dict(total=len(done),statuses=dict(collections.Counter(r['status'] for r in done)),
  tasks=len({r['task'] for r in done}),after_transition=len(new),new_statuses=dict(collections.Counter(r['status'] for r in new)),
  elapsed_since_transition_seconds=time.time()-transition['time']),
 review=dict(total=len(review),statuses=dict(collections.Counter(r['status'] for r in review if r.get('version')=='task_goal_v4')),versions=dict(collections.Counter(r.get('version','legacy') for r in review)),current_contract='task_goal_v4',current_render_reviewed=current_review),
 gpus=[dict(zip(['index','used_mib','total_mib','utilization'],map(int,line.split(',')))) for line in gpu.splitlines()],
 env_processes=dict(collections.Counter(p['gpu'] for p in processes if p['kind']=='env_server.py')),
 server=dict(logical_cpus=os.cpu_count(),load_1_5_15=os.getloadavg(),ram_available_gib=round(meminfo['MemAvailable']/2**20,1),ram_total_gib=round(meminfo['MemTotal']/2**20,1)),
 disks={name:dict(free_gib=round(shutil.disk_usage(name).free/2**30,1),total_gib=round(shutil.disk_usage(name).total/2**30,1)) for name in ['/','/home','/data','/data2','/dev/shm']},
 transition=transition['state'],grpo=('terminal GRPO handoff recorded' if (Path.home()/'deployment-20261204/bottle-terminal-fp32-56/handoff.json').is_file() else 'old CP47 preserved; terminal reward restart after natural collection and recovery' if (B/'collection-first-order.json').is_file() else 'old CP47 preserved; see terminal GRPO queue'),sft='completed' if (B/'sidney_visual-complete.json').is_file() else 'see formal training queue')
maintenance=B/'results/capture-type-requeue-1205.json'
if maintenance.exists():
 m=json.loads(maintenance.read_text());out['capture_fix']=dict(state=m['state'],time=m['time'],requeued=len(m.get('requeued',[])))
for key,path in [('scheduler_transition',B/'results/global-collection-transition-1205.json'),
                 ('scheduler_runtime',D/'natural-rollouts/parallel-runtime/scheduler.json')]:
 if path.exists():out[key]=json.loads(path.read_text())
out['collection']['deferred_recovery']=sum(r['status']=='natural_failure' and bool(r.get('recovery_deferred')) for r in done)
capacity=D/'natural-rollouts/parallel-runtime/recovery-width12-trial.json'
if capacity.is_file():
 trial=json.loads(capacity.read_bytes())
 try:
  proc=Path(f"/proc/{trial['pid']}")
  argv=[Path(os.fsdecode(a)) for a in (proc/'cmdline').read_bytes().split(b'\0') if a]
  active=proc.stat().st_uid==os.getuid() and any(
   (proc/'cwd'/arg).resolve()==(B/'ops/probe_recovery_capacity.py').resolve() for arg in argv if arg.name=='probe_recovery_capacity.py')
 except OSError:active=False
 out['recovery_capacity_trial']=dict(active=active,per_gpu=trial['capacity_per_gpu'],finished=len(trial['finished']),total=len(trial['cases']))
out['collection']['completed_tasks']=sum(n==plan['episodes_per_task'] for n in collections.Counter(r['task'] for r in done).values())
(B/'results/current-delivery-1205.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
