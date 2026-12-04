"""Package the already-rendered browser previews without rereading trajectories."""
import json,tarfile
from pathlib import Path
from PIL import Image
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56/results')
root=b/'label-gallery-1204'
for p in (root/'images').glob('*.webp'):
    with Image.open(p) as im: image=im.copy()
    image.save(p,format='WEBP',quality=90,method=4)
with tarfile.open(b/'label-gallery-1204.tar.gz','w:gz') as tar:
    for p in sorted(root.rglob('*')):
        if p.is_file():tar.add(p,arcname=p.relative_to(root))
print(json.dumps(dict(bytes=(b/'label-gallery-1204.tar.gz').stat().st_size,
                     images=len(list((root/'images').glob('*.webp'))))))
