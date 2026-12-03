"""Reuse the accepted checkpoint handoff after the first successful fresh GRPO update."""
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
source=Path('/home/chenyiteng/deployment-20261201/dojo-pose-sync56/slot.py').read_text()
source=source.replace('previous = queue.read(PRELUDE / "ready.json")["step"]','previous = 0')
# The accepted stable owner still launches from Dec 1; its training source is
# the new Dec 3 checkout. Retain exact PID/start/UID and all GPU/config checks.
old='launcher in (src/"pair_owner.py",owner/"source/tools/dojo_grpo/pair_owner.py")'
new='launcher in (src/"pair_owner.py",owner/"source/tools/dojo_grpo/pair_owner.py",Path.home()/"deployment-20261201/bottle-time256-56/source/tools/dojo_grpo/pair_owner.py")'
anchor='    code = inspect.getsource(reader)\n'
assert source.count(anchor)==1
source=source.replace(anchor,anchor+f'    code = code.replace({old!r}, {new!r})\n')
scope={'__name__':'natural_data_pilot_1203','__file__':'/home/chenyiteng/deployment-20261201/dojo-pose-sync56/slot.py'}
exec(compile(source,scope['__file__'],'exec'),scope)
scope['ROOT']=b/'slot-09-natural-1203'
scope['FORMAL']=Path('/home/chenyiteng/deployment-20261203/bottle-time256-fp32-56')
print(scope['arm']())
