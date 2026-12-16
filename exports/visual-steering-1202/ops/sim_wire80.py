"""Lossless three-view IPC for the local 640x480 RoboDojo native shard runtime.

Bind client(RoboDojoEnv), broker(native_shards), and worker(NativeLoop) once in
the corresponding processes. Every observation owns its mapping. The tmpfs name
is removed after all producers reply. A NumPy view or torch.from_numpy tensor
keeps the underlying mapping alive, including during later requests.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import numpy as np

KEY='_local_dojo_three_views'
FIELDS=('main_images','wrist_images')
ROOT=Path('/dev/shm')
SHAPE=(480,640,3)


def mapping(name,n,create):
    if not name.startswith('dojo-views-') or Path(name).name!=name or n<1:
        raise ValueError('invalid local camera layout')
    folder=ROOT/name
    if folder.stat().st_uid!=os.getuid() or (folder.stat().st_mode&0o077):
        raise PermissionError('private tmpfs directory required')
    file=folder/'images'
    size=n*3*480*640*3
    if create:
        with file.open('xb')as f:
            os.posix_fallocate(f.fileno(),0,size)
    image=np.memmap(file,dtype='u1',mode='r+',shape=(3*n,*SHAPE))
    return {FIELDS[0]:np.asarray(image[:n]),FIELDS[1]:np.asarray(image[n:]).reshape(n,2,*SHAPE)}


def client(env_cls):
    rpc=env_cls._rpc
    def call(self,op,**kwargs):
        if op not in ('reset','step'):
            return rpc(self,op,**kwargs)
        with TemporaryDirectory(prefix='dojo-views-',dir=ROOT)as d:
            name=Path(d).name
            n=self.num_envs
            views=mapping(name,n,True)
            value=rpc(self,op,**kwargs,**{KEY:(name,n,0)})
            obs=value['obs']
            # Optional protocol. An unmodified server returns ordinary images.
            if KEY not in obs:return value
            assert obs.pop(KEY)==list(range(n))
            assert all(k not in obs for k in FIELDS)
            obs.update(views)
            return value
    env_cls._rpc=call


def broker(module):
    split=module.parts
    def parts(request,widths):
        out=split(request,widths)
        if KEY in request:
            name,n,i=request[KEY]
            assert n==sum(widths)
            for req,w in zip(out,widths,strict=True):
                req[KEY]=(name,n,i)
                i+=w
        return out
    module.parts=parts


def worker(loop):
    def adapt(fn):
        def wrapped(self,req):
            value=fn(self,req)
            if KEY not in req:return value
            name,n,offset=req[KEY]
            obs=value['obs']
            width=len(obs['states'])
            assert 0<=offset<offset+width<=n
            target=mapping(name,n,False)
            for field in FIELDS:
                dst=target[field][offset:offset+width]
                src=obs[field]
                assert src.shape==dst.shape and src.dtype==dst.dtype
                dst[:]=src
            small={k:v for k,v in obs.items()if k not in FIELDS}
            small[KEY]=list(range(offset,offset+width))
            return dict(value,obs=small)
        return wrapped
    loop.reset=adapt(loop.reset)
    loop.step=adapt(loop.step)
