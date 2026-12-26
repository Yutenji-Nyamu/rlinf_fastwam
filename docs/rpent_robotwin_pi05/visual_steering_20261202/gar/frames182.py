"""Lossless, random-access 3-camera observations. One compressed record per pre-action step."""
from pathlib import Path
import numpy as np
import os,hashlib,zstandard as zstd
class Pixels:
    def __init__(self,d):
        self.ids=np.load(d/'offsets.npy')
        self.p=d/'rgb.zst'
        self.z=zstd.ZstdDecompressor()
        self.handle=None
        assert self.ids[0]==0 and self.ids[-1]==self.p.stat().st_size
    def __len__(self):return len(self.ids)-1
    def record(self,t):
        a,b=self.ids[t:t+2];size=int(b-a)
        if self.handle is None:self.handle=self.p.open('rb',buffering=0)
        return os.pread(self.handle.fileno(),size,int(a))
    def __getitem__(self,t):
        return np.frombuffer(self.z.decompress(self.record(t)),np.uint8).reshape(3,240,320,3)
    def close(self):
        if self.handle:self.handle.close();self.handle=None

class Tape:
    def __init__(self,path):
        self.path=path;path.mkdir(exist_ok=True,parents=True)
        self.tmp=path/'rgb.tmp'
        self.z=zstd.ZstdCompressor(level=1,write_checksum=True)
        self.f=self.tmp.open('wb')
        self.ids=[0];self.digests=[];self.h=hashlib.sha256()
    def take(self,image=None,blob=None,hashcode=None):
        if blob is None:
            assert image.shape==(3,240,320,3)and image.dtype==np.uint8
            assert np.ptp(image,axis=(1,2,3)).min()>0
            blob=self.z.compress(image)
            hashcode=hashlib.blake2b(image,digest_size=16).digest()
        self.f.write(blob);self.h.update(blob);self.ids.append(self.ids[-1]+len(blob))
        self.digests.append(hashcode)
    def finish(self):
        self.f.close();self.tmp.replace(self.path/'rgb.zst')
        np.save(self.path/'offsets.npy',np.asarray(self.ids,dtype=np.int64))
        np.save(self.path/'views.npy',np.asarray(self.digests,dtype='V16'))
        return dict(frames=len(self.ids)-1,bytes=self.ids[-1],sha256=self.h.hexdigest())
