"""Re-use immutable GAR slots inside one two-GPU lease. Never evict entries under another rank."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import gar_shared130 as sh
from size_shared_vision import SharedFrames,FEATURE_SHAPE,VIEWS
def state(cfg):
    h=Path(cfg.actor.map159).parent
    x=json.loads((h/'lease.json').read_bytes())
    assert x['batch']==cfg.actor.global_batch_size and x['sha']==hashlib.sha256((h/'slots.npy').read_bytes()).hexdigest()
    return x
def opened(x,k):
    p,dev,ino,n=x[k]
    h=open(p,'r+b',buffering=0)
    s=os.fstat(h.fileno())
    assert (dev,ino,n)==(s.st_dev,s.st_ino,s.st_size)
    return h
class Images(SharedFrames):
    def __init__(self,x):
        self.total=x['slots']
        self.written=0
        self.key=x['sha']
        self.lock=opened(x,'ready')
        self.ready=np.memmap(self.lock,dtype=np.uint8,mode='r+',shape=(self.total,VIEWS))
        self.source=opened(x,'features')
        self.features=np.memmap(self.source,dtype=np.uint16,mode='r+',shape=(self.total,VIEWS,*FEATURE_SHAPE))
        self.initial_frames=self.complete_frames()
        self.reused=bool(self.initial_frames)
class Bank(sh.SharedPrefix):
    def __init__(self,x):
        self.name=x['sha']
        self.total=x['slots']
        self.written=self.conflicts=0
        self.failed=None
        self.index=opened(x,'index')
        self.data=opened(x,'data')
        self.view=np.memmap(self.data,mode='r',dtype=np.uint16,shape=(self.total,*sh.SHAPE))
        self.initial=len(self)
def cold_provider(cfg,tower):
    # Used only by the isolated B64 configuration, before the mixed reader takes over.
    return Images(state(cfg))
