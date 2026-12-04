import json,shutil,subprocess,tarfile,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
with tarfile.open(B/'semantics-v2.tar') as t:
 for m in t:
  p=B/m.name;assert m.isfile() and p.resolve().is_relative_to(B)
  data=t.extractfile(m).read()
  if m.name.endswith('.py'):compile(data,m.name,'exec')
  p.write_bytes(data)
for repo in ['rpent','rpent-latest']:
 shutil.copy2(B/'inference/visual_guidance.py',B/repo/'robots/robotwin/visual_guidance.py')
print(json.dumps(dict(time=time.time(),installed=True)))
