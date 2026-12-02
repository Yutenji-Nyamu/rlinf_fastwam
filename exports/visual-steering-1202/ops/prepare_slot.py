"""Reuse the accepted checkpoint-slot scheduler for one online test."""
import json,sys
from pathlib import Path
base=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
root=base/'slot-01';root.mkdir(exist_ok=True)
prior=Path.home()/'deployment-20261201/dojo-pose-sync56/slot.py'
source=prior.read_text();old='previous = queue.read(PRELUDE / "ready.json")["step"]'
assert source.count(old)==1
source=source.replace(old,'previous = 2')
scope={'__name__':'visual_steering_slot','__file__':str(prior)}
exec(compile(source,str(prior),'exec'),scope)
formal=Path(json.loads((Path.home()/'deployment-20261127/bottle-score56/plan.json').read_text())['training_source']).parent
scope.update(ROOT=root,FORMAL=formal)
if '--arm' in sys.argv:
 print(json.dumps(scope['arm']()))
else:
 queue=scope['load_queue']()
 print(json.dumps({'routes':queue.q.actual_routes(),'latest':queue.latest(),'root':str(root)}))
