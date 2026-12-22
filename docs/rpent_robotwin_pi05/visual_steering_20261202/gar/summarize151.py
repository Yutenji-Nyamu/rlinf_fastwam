"""Combine completed physical branches on the same 34 demonstration IDs. No filtering on success."""
from pathlib import Path
import json
h=Path(__file__).resolve().parent
all_rows=json.loads((h/'paired136.json').read_bytes())['rows']
for target in ('settled','pace','pairs'):
    out=[]
    for x in all_rows:
        i=x['episode'];path=h/f'{target}151-{i}.json'
        if not path.is_file():continue
        row=json.loads(path.read_bytes())
        assert row['episode']==i and row['seed']==x['seed']
        out.append(row)
    print(target,len(out),flush=True)
    if len(out)==34:
        fields=[k for k in out[0]if k not in ('episode','seed')]
        for key in fields:
            print(key,'official loss',[r['seed']for r in out if not r[key][1]],
                  'unstable',[r['seed']for r in out if not r[key][2]],flush=True)
        (h/f'{target}151.json').write_text(json.dumps(out,separators=(',',':')))
