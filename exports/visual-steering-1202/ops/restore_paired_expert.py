"""Restore a PyTorch zip without unpickling any checkpoint. Requires NumPy."""
import argparse,hashlib,json,os,shutil,zlib,zipfile
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def undo(raw,src):
    n=len(src)//4*4
    a=np.frombuffer(raw[:n],np.uint8).reshape(4,-1).T.copy().reshape(-1)
    np.bitwise_xor(a,np.frombuffer(src[:n],np.uint8),out=a)
    return a.tobytes()+bytes(x^y for x,y in zip(raw[n:],src[n:]))

def restore(reference,folder,target):
    data=json.loads((folder/'patch.json').read_bytes())
    assert sha(reference)==data['reference_sha256']
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_name(target.name+'.partial')
    if target.exists() or tmp.exists():raise FileExistsError(target)
    with reference.open('rb')as r,tmp.open('xb')as out:
        shutil.copyfileobj(r,out,8<<20)
        for i,rec in enumerate(data['parts']):
            p=folder/f'{i:04}.bin'
            assert sha(p)==rec['sha256']
            raw=zlib.decompress(p.read_bytes())
            assert len(raw)==rec['length']
            r.seek(rec['offset'])
            out.seek(rec['offset'])
            out.write(undo(raw,r.read(rec['length'])))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        sig=hashlib.sha256(json.dumps([(i.filename,i.file_size,i.CRC)for i in z.infolist()]).encode()).hexdigest()
        assert sig==data['members_sha256']
    if data.get('sha256'):assert sha(tmp)==data['sha256']
    os.replace(tmp,target)
    print('Verified',target,sha(target))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('reference','folder','target'):ap.add_argument(k,type=Path)
    restore(**vars(ap.parse_args()))
