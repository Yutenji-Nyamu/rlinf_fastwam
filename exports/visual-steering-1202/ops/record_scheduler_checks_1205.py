"""Archive the completed CPU-only scheduling check output."""
import json,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
out=dict(time=time.time(),test='inference/test_parallel_natural_collection.py',passed=4,
 output='4 passed in 0.08s',source='Completed server pytest invocation recorded in private/global-scheduler-check.out',
 checks=['cross-task refill without waiting for slow trial','per-GPU concurrency and separate phases','one failure does not stop queue','reset seed changes survive progress persistence'])
(B/'results/global-scheduler-check-1205.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
