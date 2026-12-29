"""Optional post-restore verification of every triplet, calibration, command, and label.

python msplus186_audit.py fresh-186 > receipt.json
Requires the optional --xbase step of msplus186_restore. No access to the original image store.
"""
from pathlib import Path
import argparse,hashlib,json,ctypes,os
import numpy as np
from msplus186_restore import EXPECTED,verify,read,check
N=3*240*320*3
def decoder():
    try:
        from zstandard import ZstdDecompressor
        reader=ZstdDecompressor()
        return reader.decompress
    except ImportError:
        z=ctypes.CDLL('libzstd.so.1')
        fn=z.ZSTD_decompress
        fn.argtypes=(ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t)
        fn.restype=ctypes.c_size_t
        buffer=ctypes.create_string_buffer(N)
        def decode(chunk):
            check(fn(buffer,N,chunk,len(chunk))==N,'zstd')
            return buffer.raw
        return decode
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def main(folder):
    if hasattr(os,'nice'):os.nice(10)
    x=folder/'x186'
    for name,sha in EXPECTED.items():verify(x/(name+'.npy'),sha)
    manifest=read(folder/'dense158/manifest159.json')
    records=read(folder/'admitted.json')
    rows=manifest[2691:]
    check(len(rows)==len(records)==124,'count')
    states=np.load(x/'proprio.npy',mmap_mode='r');labels=np.load(x/'actions.npy',mmap_mode='r')
    lookup=np.load(x/'lookup.npy',mmap_mode='r')
    decode=decoder();result=[]
    for r,a in zip(rows,records):
        k=r['key'];d=folder/'frames'/k
        check(d==Path(r['folder'])and k==a['key'] and d==d.resolve(),k)
        check(read(d/'pass.json')==r,k)
        cut=r['cut'];n=r['n']
        idx=np.load(d/'offsets.npy');views=np.load(d/'views.npy')
        check(idx.shape==(n+1,) and idx[0]==0 and views.shape==(n,),k)
        h=hashlib.sha256()
        with (d/'rgb.zst').open('rb')as f:
            for i,size in enumerate(np.diff(idx)):
                check(size>0,k)
                chunk=f.read(int(size));h.update(chunk)
                image=decode(chunk)
                check(len(image)==N and hashlib.blake2b(image,digest_size=16).digest()==views[i].tobytes(),k)
            check(not f.read(1) and h.hexdigest()==r['sha256'],k)
        with np.load(d/'execution.npz')as z:
            K=z['intrinsic'];ext=z['extrinsic']
            check(K.shape==(3,3,3)and ext.shape==(n,3,3,4)and np.isfinite(K).all()and np.isfinite(ext).all(),k)
            check((K[:,0,0]>0).all()and(K[:,1,1]>0).all(),k)
            check(np.array_equal(z['q'],np.load(d/'q.npy'))and digest(z['act'][cut:])==r['suffix'],k)
        begin=a['start'];p=a['physical'];nz=n-cut
        l=lookup[begin:begin+nz]
        check(np.array_equal(l[:,1],np.arange(cut,n))and np.array_equal(l[:,3],np.arange(p,p+nz)),k)
        result.append(dict(key=k,n=n,cut=cut,starts=nz,rgb=h.hexdigest(),intrinsic=digest(K),extrinsic=digest(ext),
                         action=digest(labels[p:p+nz]),state=digest(states[begin:begin+nz])))
    check(sum(r['starts']for r in result)==22402 and sum(r['n']for r in result)==29783,'sizes')
    print(json.dumps(dict(files=20,decoded=29783,images=89349,calibration_steps=29783,issued_labels=22402,
        merged_sha256=EXPECTED,items=result),sort_keys=True))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    main(parser.parse_args().directory.resolve())
