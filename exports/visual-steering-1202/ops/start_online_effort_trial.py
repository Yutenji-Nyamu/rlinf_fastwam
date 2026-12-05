"""Assign alternating unstarted collection seeds to low and regular effort, on one task."""
import json
import os
from pathlib import Path
import time

base = Path('/data/chenyiteng/deployment-20261202/visual-steering56')
root = Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')
sources = base/'inference'
plan = json.loads((base/'collection-queue.json').read_text())
trial_path = sources/'online_effort_trial.json'
if trial_path.exists():
    print(trial_path.read_text())
    raise SystemExit(0)
queue = plan['episodes']
run_start = json.loads((root/'parallel-runtime/scheduler.json').read_text())['time']
for task in ('place_container_plate', 'place_empty_cup', 'place_fan', 'place_mouse_pad'):
    seeds = []
    for episode in queue:
        if episode['task'] != task:
            continue
        seed = episode['seed']
        path = root/task/f'seed-{seed}'
        latest = path/'natural-plan.json'
        current_run_started = latest.is_file() and latest.stat().st_mtime >= run_start
        outcome = path/'policy/collection.json'
        recorded_actions = json.loads(outcome.read_text())['policy_actions'] if outcome.is_file() else 0
        if not (path/'done.json').exists() and not current_run_started and not recorded_actions:
            seeds.append(seed)
    if len(seeds) >= 8:
        break
else:
    raise SystemExit('No eight eligible unstarted seeds in the candidate tasks')

item = dict(task=task,low_seeds=seeds[:8:2],regular_seeds=seeds[1:8:2],
            collection_root=str(root),baseline='gpt-6.1-terra/medium',candidate='gpt-6.1-terra/low',created=time.time(),
            source='eight consecutive unstarted seeds in the existing queue; all attempts retained')
temp = trial_path.with_suffix('.tmp')
temp.write_text(json.dumps(item,indent=2))
os.replace(temp, trial_path)
print(json.dumps(item))
