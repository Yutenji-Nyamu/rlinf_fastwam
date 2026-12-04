import json,shutil,tarfile,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
with tarfile.open(B/'capture-update-1204.tar') as tar:
    for m in tar:
        p=B/m.name
        assert m.isfile() and p.resolve().is_relative_to(B)
        data=tar.extractfile(m).read();compile(data,m.name,'exec')
        p.write_bytes(data)
for repo in ('rpent','rpent-latest'):
    for name in ('visual_guidance.py','collection_rendering.py'):
        shutil.copy2(B/'inference'/name,B/repo/'robots/robotwin'/name)
print(json.dumps(dict(time=time.time(),installed=True,physics_and_action_budget_unchanged=True)))
