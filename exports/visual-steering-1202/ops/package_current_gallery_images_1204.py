import json,tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
root=b/'results/label-gallery-1204'
data=json.loads((root/'gallery.json').read_text())
files={v for t in data['tasks'] for s in t['segments'] for f in s['samples'] for v in f['images'].values()}
prefix='exports/visual-steering-1202/public/gallery-images/'
with tarfile.open(b/'results/gallery-images-1204.tar.gz','w:gz') as tar:
 for name in sorted(files):tar.add(root/name,arcname=prefix+Path(name).name)
print(json.dumps(dict(images=len(files),labels=data['label_count'],segments=sum(len(t['segments']) for t in data['tasks']))))
