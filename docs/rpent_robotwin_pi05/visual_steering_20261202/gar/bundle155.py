"""Recreate a portable, versioned three-volume delta. This command does not publish files."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,zipfile,os
from switch155 import M,write,read
from mix155 import P,sha
OUT=M/'publication155'
def make(label):
    rows=[r for r in read(P/'manifest.json')if r['style']==label]
    assert len(rows)==34
    files={}
    for r in rows:
        key=r['key'];assert key==str(int(r['seed']))+'-'+label
        obs=P/(key+'.npz')
        tape=M/'style-bank155-final'/(key+'.npz')
        assert sha(obs)==r['sha']and sha(tape)==r['sha256']
        files.update({f.relative_to(M).as_posix():f for f in (obs,tape)})
    if label=='careful':
        for f in (P/'manifest.json',M/'style-bank155-final/manifest.json',M/'ready155.json',M/'alias155.json'):
            files[f.relative_to(M).as_posix()]=f
    dest=OUT/f'GAR155-{label}.zip'
    tmp=dest.with_suffix('.part')
    if not dest.exists():
        with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
            for name,src in sorted(files.items()):
                assert not src.is_symlink()and src.resolve()==src
                z.write(src,name)
        tmp.replace(dest)
    with zipfile.ZipFile(dest)as z:
        assert len(z.namelist())==len(files) and set(z.namelist())==set(files)
        for name,src in files.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==sha(src)
    return dict(file=dest.name,items=len(files),bytes=dest.stat().st_size,sha256=sha(dest))
if __name__=='__main__':
    r=read(M/'ready155.json')
    assert r['manifest']==sha(P/'manifest.json')and r['style_starts']==4080
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3)as threads:
        rows=list(threads.map(make,['fast','careful','lift_high']))
    data=dict(volumes=rows,manifest=r['manifest'],base=['149','152-recovery','154-follow'])
    write(M/'bundle-check155.json',data)
    print('verified',data,flush=True)
