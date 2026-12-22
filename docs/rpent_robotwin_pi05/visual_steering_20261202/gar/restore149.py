"""Check the merged GAR 149 volumes. Only write a separate local-path manifest."""
import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
for line in (root/'SHA256SUMS').read_text().splitlines():
    sha,name=line.split('  ',1)
    f=root/name
    assert f.resolve().is_relative_to(root)
    with f.open('rb')as s:
        h=hashlib.sha256()
        for chunk in iter(lambda:s.read(4<<20),b''):h.update(chunk)
    if h.hexdigest()!=sha:raise ValueError(name)
data=json.loads((root/'mix143.json').read_bytes())
bank=json.loads((root/'bank148.json').read_bytes())
for r in data['all']:
    r['root']=str(root/r['pool'])
    assert Path(r['root']).is_dir()
n=sum(b-a for r in data['all'] for a,b in r['spans'])
assert len(data['all'])==108 and n==20068 and len(bank['rows'])==12
(root/'mix149-local.json').write_text(json.dumps(data,sort_keys=True,ensure_ascii=False),encoding='utf8')
print('GAR 149:',n+12,'starts. mix149-local.json + bank148.json and bank148/ ready.')
