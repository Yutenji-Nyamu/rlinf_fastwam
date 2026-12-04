"""Update only generated gallery assets from the server's reviewed snapshot."""
import json,tarfile
from pathlib import Path
b=Path(__file__).resolve().parents[1]
root=b.parents[1]/'sites/robotwin50-label-review/dist'
with tarfile.open(b/'private/label-gallery-reviewed-1204.tar.gz') as archive:
 for member in archive:
  if not member.isfile():continue
  target=(root/member.name).resolve()
  assert target.is_relative_to(root.resolve())
  assert member.name=='gallery.json' or member.name.startswith('images/')
  target.parent.mkdir(parents=True,exist_ok=True)
  target.write_bytes(archive.extractfile(member).read())
data=json.loads((root/'gallery.json').read_text(encoding='utf8'))
print(json.dumps({'tasks':len(data['tasks']),'labels':data['label_count'],
 'segments':sum(len(t['segments']) for t in data['tasks'])}))
