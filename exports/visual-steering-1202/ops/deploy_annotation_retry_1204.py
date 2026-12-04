"""Install only the reviewed annotation retry increment."""
import tarfile,json
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
allowed={'robotwin50_annotate.py','robotwin50_language.py','annotation_motion.py'}
with tarfile.open(b/'results/annotation-retry-1204.tar') as tf:
    assert {m.name for m in tf}==allowed
    for item in tf:
        content=tf.extractfile(item).read();compile(content,item.name,'exec')
        (b/'data'/item.name).write_bytes(content)
print(json.dumps({'installed':sorted(allowed)}))
