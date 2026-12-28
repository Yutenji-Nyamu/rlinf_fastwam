"""One parent may retain the sealed, full FP16-width BF16 prefix across a short GPU handoff."""
import os,sys,hashlib,mmap
from pathlib import Path
import train185 as t

def main():
    if len(sys.argv)==1:
        os.execve(t.PY,[str(t.PY),'-Bu',__file__,'inner'],t.runtime())
    from xdata import D,read,digest,WEIGHTS
    import torch
    keys=t.indices('train',0)
    manifest=read(D/'prepared.json')
    assert t.progress()>0 and manifest['base']==digest(WEIGHTS/'model.safetensors')==t.UPSTREAM
    assert manifest['draws']==digest(D/'draws.npy') and manifest['batch']==64
    parent=int(os.environ['X185_KEEPER'])
    path=Path(os.environ['X185_PREFIX'])
    assert path.parent==Path('/proc',str(parent),'fd') and path.stat().st_uid==os.getuid()
    assert os.readlink(path)=='/memfd:x185-prefix (deleted)'
    assert os.stat(path).st_size==len(keys)*409600 and len(keys)==718172
    def attach():
        fd=os.open(path,os.O_RDONLY)
        assert os.fstat(fd).st_ino==int(os.environ['X185_INODE'])
        return fd
    def view(proc,base,local,rank,fd,probe,micro):
        assert not probe and (local==keys).all()
        table=torch.frombuffer(mmap.mmap(fd,0,access=mmap.ACCESS_COPY),dtype=torch.bfloat16)
        print('restored prefix',rank,len(keys),flush=True)
        return table.view(len(keys),*t.CACHE_SHAPE)
    t.indices=lambda mode,step:keys
    t.shared_fd=attach
    t.cached=view
    if len(sys.argv)>2:
        import argparse
        p=argparse.ArgumentParser()
        p.add_argument('mode');p.add_argument('--inner',action='store_true')
        p.add_argument('--rank',type=int);p.add_argument('--fd',type=int)
        a=p.parse_args()
        t.worker(a.mode,a.rank,a.fd,int(os.environ['X185_MICRO']))
        return
    import inspect
    # Same worker, optimizer, sampling and checkpoints. A read-only cache never needs truncation.
    source=inspect.getsource(t.attempt)
    assert source.count('os.ftruncate(fd, size)')==1
    t.__file__=__file__
    exec(source.replace('os.ftruncate(fd, size)','assert os.fstat(fd).st_size==size').replace('free < size+80','free < 80'),vars(t))
    t.supervise('train')
if __name__=='__main__':main()
