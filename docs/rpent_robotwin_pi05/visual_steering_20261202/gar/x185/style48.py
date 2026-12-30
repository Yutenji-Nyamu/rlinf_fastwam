"""Construct the 48-scene style and baseline panel using seed IDs only."""
import hashlib,json
from pathlib import Path
base=Path(__file__).resolve().parent
src=json.loads((base/'morning186.json').read_bytes())
names=[r['task']for r in src['tasks']]
entries=[]
for t,n in enumerate([10,10,10,9,9]):
    candidates=[int(z['seed']) for z in src['core_rows'][48*t:48*t+48]]
    assert len(set(candidates))==48
    rank=lambda s:hashlib.sha256(f'gar187-style-v1:{names[t]}:{s}'.encode()).digest()
    for s in sorted(candidates,key=rank)[:n]:
        entries.append(dict(task=names[t],t=t,seed=s))
assert len(entries)==48
print(json.dumps(entries,indent=1))
