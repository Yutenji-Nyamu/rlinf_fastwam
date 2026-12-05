"""Install only light review artifacts on E: and in the existing publication scope."""
import json,shutil,tarfile
from pathlib import Path
B=Path(__file__).resolve().parents[1]
root=Path('E:/robotwin-review-20261204/site-v2')
dest=root/'recovery';dest.mkdir(exist_ok=True)
public=B/'public/recovery-natural-1205';public.mkdir(exist_ok=True)
with tarfile.open(root.parent/'natural-recovery-gallery-1205.tar.gz') as archive:
 for item in archive:
  assert item.isfile() and Path(item.name).name==item.name
  assert item.size<2_000_000
  data=archive.extractfile(item).read()
  (dest/item.name).write_bytes(data);(public/item.name).write_bytes(data)
shutil.copy2(B/'gallery/local-review.html',root/'index.html')
print(json.dumps(json.loads((dest/'summary.json').read_text()),ensure_ascii=False))
