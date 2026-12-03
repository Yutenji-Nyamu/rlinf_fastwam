"""Reuse accepted next-complete-checkpoint handoff for reviewed slot 6."""
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
assert (b/'slot-05-1203/released.json').is_file()
source=Path('/home/chenyiteng/deployment-20261201/dojo-pose-sync56/slot.py').read_text()
source=source.replace('previous = queue.read(PRELUDE / "ready.json")["step"]','previous = 2')
scope={'__name__':'visual_online_1203_6','__file__':'/home/chenyiteng/deployment-20261201/dojo-pose-sync56/slot.py'}
exec(compile(source,scope['__file__'],'exec'),scope)
scope['ROOT']=b/'slot-06-1203'
scope['FORMAL']=Path('/home/chenyiteng/deployment-20261201/bottle-time256-56')
print(scope['arm']())
