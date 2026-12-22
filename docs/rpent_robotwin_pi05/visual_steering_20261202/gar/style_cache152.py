"""Route one mixed B16 across the existing raw banks and old and new recovery banks."""
import os
from pathlib import Path
import fcntl
import numpy as np
import torch
import gar_shared130 as shared
from size_shared_vision import SharedFrames, HOST_BANK
from gar_prefix130 import LazyPrefix
from train142_data import RAW, REC
from retry_data148 import N
REC+=N
from style_data152 import BASE,NEW


def locate(k):
    if k<RAW:return 0,k
    if k<18823:return 1,k-RAW
    if k<BASE:return 2,k-18823
    if k<NEW:return 3,k-BASE
    return 4,k-NEW


def groups(ids):
    if min(ids)<0:
        raise IndexError('Invalid compact start')
    for bank,base in ((0,0),(1,RAW),(2,18823),(3,BASE),(4,NEW)):
        pos=[i for i,x in enumerate(ids) if locate(x)[0]==bank]
        if pos:
            yield bank,pos,[ids[i]-base for i in pos]


class Frames:
    def __init__(self,raw,extra,added,norm,style):
        self.banks=raw,extra,added,norm,style
        self.total=NEW+style.total
        self.key='+'.join(i.key for i in self.banks)
        self.initial_frames=sum(i.initial_frames for i in self.banks)

    @property
    def written(self):
        return sum(b.written for b in self.banks)

    def complete_frames(self):
        return sum(b.complete_frames() for b in self.banks)

    def all_present(self,frames):
        return all(self.banks[b].all_present(ids) for b,_,ids in groups(frames))

    def fetch(self,frames,view):
        # As in SharedFrames.fetch. Stack exactly once, preserving original mixed order.
        return torch.from_numpy(np.stack([self.banks[b].features[i,view] for b,i in map(locate,frames)])).view(torch.bfloat16)

    def publish(self,frames,view,features):
        for b,pos,ids in groups(frames):
            bank=self.banks[b]
            if not bank.ready[ids,view].all():
                bank.publish(ids,view,features[pos])


class Prefix:
    def __init__(self,raw,extra,added,norm,style):
        self.banks=raw,extra,added,norm,style

    def __len__(self):
        return sum(len(b) for b in self.banks)

    def prepare(self,keys,stage):
        # Validate all tokens and masks before gathering. Skip the ~280 MiB copy on a miss.
        missing={}
        hit=True
        for b,pos,ids in groups([k[0] for k in keys]):
            bank=self.banks[b]
            if bank.failed:
                return False,{}
            with bank.lock(fcntl.LOCK_SH):
                for i,slot in zip(pos,ids):
                    key=keys[i]
                    digest=bank._read(slot)
                    if digest is None:
                        missing[key]=i
                    elif digest!=shared.digest((slot,*key[1:])):
                        bank.conflicts+=1
                        hit=False
        if missing or not hit:
            return False,missing
        views=stage.view(torch.uint16).numpy()
        def copy(part):
            for j in part:
                b,i=locate(keys[j][0])
                np.copyto(views[j],self.banks[b].view[i])
        if hasattr(self,'executor'):
            list(self.executor.map(copy,[range(8),range(8,16)]))
        else:copy(range(16))
        return True,{}

    def update(self,rows):
        parts=[[] for _ in self.banks]
        for key,row in rows:
            k=key[0]
            b,i=locate(k)
            parts[b].append(((i,*key[1:]),row))
        for bank,rows in zip(self.banks,parts):
            if rows:
                bank.update(rows)

    def report(self):
        reports=[b.report() for b in self.banks]
        return dict(shared130=True,**dict(zip(('raw','recovery','added','normal','style'),reports)),
                    conflicts=sum(r['conflicts'] for r in reports),error=next((r['error']for r in reports if r['error']),None),
                    prefix_key='+'.join(r['prefix_key']for r in reports),allocated_bytes=sum(r['allocated_bytes']for r in reports))


def open_mixed(worker):
    # Derive the *old* identity while the raw manifest and image bank are still visible.
    prefix=LazyPrefix(worker,'cache_full')
    images=worker.frame_features.shared
    if not prefix.shared or images.total!=RAW or prefix.bank.total!=RAW:
        raise RuntimeError('Expected the original shared raw image and prefix banks')
    dataset=worker.cfg.actor.recovery_key142
    other=SharedFrames(HOST_BANK,dict(frames=5363,raw=images.key,recovery142=dataset))
    spec=shared.identity(worker,worker.cfg.actor.gar_shared130)
    spec.update(frames=5363,vision=other.key,recovery142=dataset)
    extra=shared.SharedPrefix(Path('/dev/shm')/f'gar-kv130-{os.getuid()}',spec)
    added_key=worker.cfg.actor.addition143
    added=SharedFrames(HOST_BANK,dict(frames=1245+N,raw=images.key,addition143=added_key))
    spec3=shared.identity(worker,worker.cfg.actor.gar_shared130)
    spec3.update(frames=1245+N,vision=added.key,addition143=added_key)
    third=shared.SharedPrefix(Path('/dev/shm')/f'gar-kv130-{os.getuid()}',spec3)
    # A second tokenized form of the same normal frame uses its original SigLIP features.
    count=worker.cfg.actor.new152
    sha=worker.cfg.actor.dataset152
    style=SharedFrames(HOST_BANK,dict(frames=count,raw=images.key,style152=sha))
    spec4=shared.identity(worker,worker.cfg.actor.gar_shared130)
    spec4.update(frames=RAW,vision=images.key,style152='Style: normal. v1')
    spec5=shared.identity(worker,worker.cfg.actor.gar_shared130)
    spec5.update(frames=count,vision=style.key,style152=sha)
    normal=shared.SharedPrefix(Path.home()/'gar-kv-normal152',spec4)
    root=Path(worker.cfg.actor.retry_root148)/'kv-style152'
    fourth=shared.SharedPrefix(root,spec5)
    prefix.bank=Prefix(prefix.bank,extra,third,normal,fourth)
    worker.frame_features.shared=Frames(images,other,added,images,style)
    worker._prefix125=prefix
