"""One parent may retain the sealed, full FP16-width BF16 prefix across a short GPU handoff."""
import os,sys,hashlib,mmap
from pathlib import Path
import train185 as t

def main():
    if len(sys.argv)==1:
        os.execve(t.PY,[str(t.PY),'-Bu',__file__,'inner'],t.runtime())
    from xdata import D,read,digest,WEIGHTS,UPSTREAM
    import torch
    keys=t.indices('train',0)
    manifest=read(D/'prepared.json')
    assert t.progress()>0 and manifest['base']==UPSTREAM
    if len(sys.argv)==2:
        assert digest(WEIGHTS/'model.safetensors')==UPSTREAM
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
        # Reuse the launcher's real OOM and rank handling. Keep the original
        # worker in a separate namespace so fallback is never recursive.
        import types,functools
        from loader185 import run
        t.worker=functools.partial(run,types.SimpleNamespace(**vars(t)))
        return t.entry()
    # Optional single repeat on this checkpoint, while the queue still holds both cards.
    # No extra model or optimizer is left in the training workers.
    pending=D/'repeat-once.json'
    if pending.exists() and not (D.parent/'pi185/ready.json').exists():
        cfg=read(pending)
        if cfg==dict(step=t.progress(),inode=int(os.environ['X185_INODE'])):
            import subprocess,time
            from xdata import write
            stamp=time.time_ns()
            pending.rename(D/f'repeat-{stamp}.started')
            with (D/'repeat.log').open('ab') as log:
                r=subprocess.run([t.PY,'-Bu',t.ROOT/'speed185.py','launch'],
                     cwd=t.ROOT,env=dict(os.environ,X185_DIAG='repeat'),stdout=log,stderr=log)
            write(D/'repeat-done.json',dict(step=t.progress(),rc=r.returncode,stamp=stamp))
            encoder=t.ROOT.parent/'pi185/teacher_batch.py'
            if (D/'labels-once.json').is_file() and not (D.parent/'pi185/ready.json').exists():
                if read(D/'labels-once.json')==cfg:
                    (D/'labels-once.json').rename(D/f'labels-{stamp}.started')
                    with (D/'teacher_batch.log').open('ab') as log:
                        out=subprocess.run([t.PY,'-Bu',encoder],cwd=encoder.parent,
                            env=dict(os.environ,PYTHONPATH=''),stdout=log,stderr=log)
                    write(D/'labels-done.json',dict(step=t.progress(),rc=out.returncode,stamp=stamp))
            pair=t.ROOT.parent/'agent_round185.py'
            if (D/'review-once.json').is_file() and not (D.parent/'pi185/ready.json').exists():
                if read(D/'review-once.json')==cfg:
                    (D/'review-once.json').rename(D/f'review-{stamp}.started')
                    py=Path.home()/'venvs/rlinf-7d07-openpi-robotwin/bin/python'
                    with (D/'agent_round.log').open('ab') as log:
                        out=subprocess.run([py,'-Bu',pair],cwd=pair.parent,
                            env=dict(os.environ,PYTHONPATH=''),stdout=log,stderr=log)
                    write(D/'review-done.json',dict(step=t.progress(),rc=out.returncode,stamp=stamp))
    selection=D/'loader-selection.json'
    if selection.is_file():
        item=read(selection)
        if item['inode']==int(os.environ['X185_INODE']):
            rows=read(D/item['report'])['cases']
            base,choice=rows[0],next(x for x in rows if x['batch']==64 and x['method']==item['mode'])
            assert base['method']=='original' and base['batch']==64 and choice['exact']
            assert choice['seconds']<base['seconds'] and choice['method'] in ('prefetch','bucket64')
            os.environ['X185_LOADER']=choice['method']
            print('verified transfer',item['mode'],flush=True)
    import inspect
    # Same worker, optimizer, sampling and checkpoints. A read-only cache never needs truncation.
    source=inspect.getsource(t.attempt)
    assert source.count('os.ftruncate(fd, size)')==1
    t.__file__=__file__
    exec(source.replace('os.ftruncate(fd, size)','assert os.fstat(fd).st_size==size').replace('free < size+80','free < 80'),vars(t))
    t.supervise('train')
if __name__=='__main__':main()
