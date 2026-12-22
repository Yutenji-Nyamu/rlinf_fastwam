"""Run after extracting all four volumes to the same empty destination."""
from pathlib import Path
import json,hashlib,numpy as np
dir=Path(__file__).resolve().parent/'frames152'
rows=json.loads((dir/'manifest.json').read_bytes())
count=sum(len(r['starts']) for r in rows)
assert len(rows)==110 and count==4080+460+sum(r['n']-r['cut']for r in rows if r['tag']=='place')
for r in rows:
    key=r['key']
    assert key==str(int(r['seed']))+'-'+r['style'] and r['style']in ('fast','careful','lift_high','recovery')
    f=dir/(key+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha']
    with np.load(f,allow_pickle=False)as data:
        assert json.loads(str(data['meta']))['key']==key
        for name in ('q','rgb'):
            out=f.with_name(f.stem+'-'+name+'.npy')
            if not out.exists():np.save(out,data[name])
            assert np.array_equal(np.load(out,mmap_mode='r'),data[name])
print('verified 110 episodes,',count,'supervised starts')
