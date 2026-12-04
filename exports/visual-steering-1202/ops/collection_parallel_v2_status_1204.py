import collections,csv,json,os,statistics,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
R=D/'natural-rollouts'
restart=json.loads((B/'results/collection-parallel-v2-restart-1204.json').read_text())['time']
done=[json.loads(p.read_text()) for p in R.glob('*/seed-*/done.json')]
new=[r for r in done if r.get('time',0)>restart]
active=[];timings=[]
for log in R.glob('*/seed-*/policy.log'):
    if log.stat().st_mtime<restart:continue
    trial=log.parent/'policy';steps=trial/'native_steps/policy/steps.jsonl'
    rows=steps.read_bytes().splitlines() if steps.exists() else []
    t=trial/'native_steps/capture-timing.jsonl'
    if t.exists() and t.stat().st_mtime>restart:
        for line in t.read_text().splitlines():timings+=json.loads(line)['capture_action_write_seconds']
    if not (trial/'process-exit.json').exists():
        active.append(dict(task=log.parent.parent.name,seed=log.parent.name,actions=len(rows),
                           seconds_since_log=time.time()-log.stat().st_mtime,
                           tail=log.read_text(errors='replace')[-450:]))
recoveries=[]
for p in R.glob('*/seed-*/recovery-pipeline.log'):
    if p.stat().st_mtime>restart:recoveries.append(dict(run=str(p.parent),tail=p.read_text(errors='replace')[-550:]))
out=dict(time=time.time(),local_time=time.strftime('%Y-%m-%d %H:%M:%S %Z'),
    restart_time=restart,elapsed=time.time()-restart,
    counts=dict(collections.Counter(r['status'] for r in done)),
    after_restart=dict(collections.Counter(r['status'] for r in new)),
    recent_new=[{k:r[k] for k in ('task','seed','status','policy_actions') if k in r} for r in sorted(new,key=lambda r:r['time'])[-8:]],
    active=active,recovery_active=recoveries,
    timed_actions=len(timings),mean_capture_action_write_seconds=[statistics.mean(v[i] for v in timings) for i in range(3)] if timings else None,
    gpus=[dict(gpu=int(row[0]),memory_mib=int(row[1]),utilization=int(row[2])) for row in csv.reader(
        subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines())])
(B/'results/collection-parallel-v2-status-1204.json').write_text(json.dumps(out,indent=2))
print(json.dumps({**{k:v for k,v in out.items() if k not in ('active','recovery_active')},
    'active_trials':len(active),'active_action_counts':[r['actions'] for r in active],
    'active_recovery_runs':[r['run'] for r in recoveries]}))
