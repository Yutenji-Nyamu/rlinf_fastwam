"""Package only the incremental camera bank and its label table. The public 149 base is unchanged."""
from pathlib import Path
import hashlib,json,zipfile,re,time
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent
P=H/'frames152'
TARGET=H/'publication152'
def sha(f):
    h=hashlib.sha256()
    with f.open('rb')as source:
        for b in iter(lambda:source.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def package():
    TARGET.mkdir(exist_ok=True)
    raw=(P/'manifest.json').read_bytes()
    rows=json.loads(raw)
    expected=4080+460+sum(r['n']-r['cut']for r in rows if r['tag']=='place')
    assert len(rows)==110 and sum(len(r['starts'])for r in rows)==expected
    assert len(set(r['key']for r in rows))==len(rows)
    groups=Counter(r['style']for r in rows)
    assert groups==dict(fast=34,careful=34,lift_high=34,recovery=8)
    summary=dict(starts=expected,base=20080,count=groups,manifest=hashlib.sha256(raw).hexdigest(),volumes={})
    for label in sorted(groups):
        pack=TARGET/f'GAR152-{label}.zip'
        if not pack.is_file():
            tmp=pack.with_suffix('.part')
            with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
                for r in rows:
                    if r['style']!=label:continue
                    name=r['key']
                    assert name==str(int(r['seed']))+'-'+label and not Path(r['path']).is_absolute()and '..'not in r['path']
                    f=P/(name+'.npz')
                    assert f.resolve()==f and sha(f)==r['sha']
                    with np.load(f,allow_pickle=False)as t:
                        assert set(t.files)=={'meta','q','physical','rgb'}
                        assert json.loads(str(t['meta']))['key']==name
                        assert t['rgb'].dtype==np.uint8 and t['q'].shape==(r['n']+1,14)
                        assert not re.search(r'(?i)(/(?:home|data2?|root)/|password|bearer |access_token)',str(t['meta'])+str(r))
                    z.write(f,'frames152/'+f.name)
                if label=='careful':
                    z.writestr('frames152/manifest.json',raw)
                    z.write(H/'guide152.md','README.md')
                    z.write(H/'unpack152.py','unpack152.py')
            tmp.replace(pack)
        with zipfile.ZipFile(pack)as z:
            assert z.testzip()is None
            if label=='careful':assert z.read('frames152/manifest.json')==raw
            for r in rows:
                if r['style']==label:
                    assert hashlib.sha256(z.read('frames152/'+r['key']+'.npz')).hexdigest()==r['sha']
        summary['volumes'][pack.name]=dict(sha256=sha(pack),bytes=pack.stat().st_size)
        print(pack.name,pack.stat().st_size,flush=True)
    (H/'volume152.json').write_text(json.dumps(summary,indent=1))
    return summary
if __name__=='__main__':package()
