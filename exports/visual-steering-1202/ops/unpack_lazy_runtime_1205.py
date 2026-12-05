import subprocess,tarfile
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
allowed={'inference/lazy_curobo.py','inference/test_lazy_curobo.py','ops/deploy_lazy_curobo_1205.py','ops/resize_lazy_collection_1205.py'}
with tarfile.open(B/'lazy-runtime-1205.tar') as t:
 for m in t:
  assert m.isfile() and m.name in allowed
  (B/m.name).write_bytes(t.extractfile(m).read())
subprocess.run(['/usr/bin/python3',str(B/'ops/deploy_lazy_curobo_1205.py')],check=True)
subprocess.run(['/usr/bin/python3',str(B/'ops/resize_lazy_collection_1205.py')],check=True)
