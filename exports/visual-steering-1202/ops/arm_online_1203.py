"""Reuse the accepted next-checkpoint handoff for one bounded online slot."""
import json
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');root=b/'slot-05-1203'
assert (root/'commands.json').is_file() and (root/'pose_job.py').is_file()
prior=Path.home()/'deployment-20261201/dojo-pose-sync56/slot.py'
source=prior.read_text()
old='previous = queue.read(PRELUDE / "ready.json")["step"]'
assert source.count(old)==1
source=source.replace(old,'previous = 2')
scope={'__name__':'visual_online_1203','__file__':str(prior)}
exec(compile(source,str(prior),'exec'),scope)
formal=Path(json.loads((Path.home()/'deployment-20261127/bottle-score56/plan.json').read_text())['training_source']).parent
scope.update(ROOT=root,FORMAL=formal)
print(json.dumps(scope['arm']()))
