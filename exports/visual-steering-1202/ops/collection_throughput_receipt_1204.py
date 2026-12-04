"""Estimate queue duration from completed real episodes, not standalone model throughput."""
import json,statistics,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')
restart=json.loads((B/'results/collection-throughput-restart-1204.json').read_text())
rows=[];totals=[]
for p in D.glob('*/seed-*/done.json'):
    r=json.loads(p.read_text());totals.append(r)
    if r.get('time',0)<=restart['time']:continue
    run=Path(r['policy_run']);started=(run/'run.json').stat().st_mtime
    rows.append(dict(task=r['task'],seed=r['seed'],status=r['status'],actions=r['policy_actions'],
        seconds=r['time']-started,finished=r['time']))
timings=[]
for p in D.glob('*/seed-*/policy/native_steps/capture-timing.jsonl'):
    for line in p.read_text().splitlines():timings.extend(json.loads(line)['capture_action_write_seconds'])
elapsed=time.time()-restart['time'];rate=len(rows)/elapsed*3600
out=dict(time=time.time(),restart_time=restart['time'],envs_per_gpu=2,
    completed_total=len(totals),completed_after_restart=len(rows),elapsed_seconds=elapsed,
    new_completed=rows,episodes_per_hour_including_startup=rate,
    extrapolated_3200_days=3200/rate/24 if rate else None,
    median_completed_episode_seconds=statistics.median(r['seconds'] for r in rows) if rows else None,
    timed_actions=len(timings),mean_capture_action_write_seconds=[statistics.mean(v[i] for v in timings) for i in range(3)] if timings else None,
    interpretation='Measured completed episodes are still mostly short adjust_bottle trials. The extrapolation is a reference pace, not an ETA for all 50 tasks or recoveries.')
(B/'results/collection-throughput-1204.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
