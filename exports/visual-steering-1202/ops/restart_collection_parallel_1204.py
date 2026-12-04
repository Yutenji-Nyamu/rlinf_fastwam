"""Apply the measured camera profile and resume the same 50 x 64 queue."""
import json,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
p=B/'collection-queue.json';plan=json.loads(p.read_text())
assert plan['physical_gpus']==[5,6]
assert len(plan['episodes'])==3200 and plan['episodes_per_task']==64
(B/'results/collection-plan-before-parallel-v2-1204.json').write_text(p.read_text())
plan.update(capture_cameras='policy3',ray_spp=8,recover_after_each_task=True)
p.write_text(json.dumps(plan,indent=2))
script=(B/'ops/restart_collection_measured_1204.py').read_text()
script=script.replace("plan['envs_per_gpu']=2","plan['envs_per_gpu']=8")
script=script.replace('new_envs_per_gpu=2','new_envs_per_gpu=8')
script=script.replace('collection-throughput-restart-1204.json','collection-parallel-v2-restart-1204.json')
exec(compile(script,'<existing exact-subtree restart>','exec'))
