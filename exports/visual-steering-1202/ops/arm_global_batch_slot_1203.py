"""Use the already accepted next-complete-checkpoint handoff, then return to GRPO."""
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
source=Path('/home/chenyiteng/deployment-20261201/dojo-pose-sync56/slot.py').read_text()
source=source.replace('previous = queue.read(PRELUDE / "ready.json")["step"]','previous = 2')
scope={'__name__':'visual_global_batch_1203','__file__':'/home/chenyiteng/deployment-20261201/dojo-pose-sync56/slot.py'}
exec(compile(source,scope['__file__'],'exec'),scope)
scope['ROOT']=b/'slot-08-1203'
scope['FORMAL']=Path('/home/chenyiteng/deployment-20261201/bottle-time256-56')
print(scope['arm']())
