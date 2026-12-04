"""Prepare the user's 50-trial/task expansion for review, leaving the live queue intact."""
import json,time
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
live=json.loads((b/'collection-queue.json').read_text())
tasks={r['task']:r['native_step_limit'] for r in live['episodes']}
assert len(tasks)==50
candidate={**live,'enabled':False,'episodes_per_task':50,
    'episodes':[dict(task=t,seed=s,native_step_limit=tasks[t]) for s in range(100000,100050) for t in sorted(tasks)],
    'state':'reviewable_expansion_pending_collection_parallelism_check',
    'budget_estimate':dict(pilot_episodes=2,pilot_seconds=882.1089494369808,
                          serial_linear_days=882.1089494369808/2*2500/86400,
                          includes_natural_recovery_time=False),
    'updated':time.time()}
path=b/'collection-queue-50-candidate.json';path.write_text(json.dumps(candidate,indent=2))
print(json.dumps(dict(candidate=str(path),candidate_episodes=len(candidate['episodes']),live_episodes=len(live['episodes']),estimate=candidate['budget_estimate'])))
