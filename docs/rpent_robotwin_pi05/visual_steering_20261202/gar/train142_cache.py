"""Route one mixed B16 across the existing raw banks and new recovery-only banks."""
import os
from pathlib import Path
import fcntl
import numpy as np
import torch
import gar_shared130 as shared
from size_shared_vision import SharedFrames, HOST_BANK
from gar_prefix130 import LazyPrefix
from train142_data import RAW, REC


def groups(ids):
    if min(ids)<0 or max(ids)>=RAW+REC:
        raise IndexError('Invalid compact start')
    for bank,base in ((0,0),(1,RAW)):
        pos=[i for i,x in enumerate(ids) if int(x>=RAW)==bank]
        if pos:
            yield bank,pos,[ids[i]-base for i in pos]


class Frames:
    def __init__(self,raw,extra):
        self.banks=raw,extra
        self.total=RAW+REC
        self.key=raw.key+'+'+extra.key
        self.initial_frames=raw.initial_frames+extra.initial_frames

    @property
    def written(self):
        return sum(b.written for b in self.banks)

    def complete_frames(self):
        return sum(b.complete_frames() for b in self.banks)

    def all_present(self,frames):
        return all(self.banks[b].all_present(ids) for b,_,ids in groups(frames))

    def fetch(self,frames,view):
        # As in SharedFrames.fetch. Stack exactly once, preserving original mixed order.
        return torch.from_numpy(np.stack([self.banks[int(k>=RAW)].features[
            k if k<RAW else k-RAW,view] for k in frames])).view(torch.bfloat16)

    def publish(self,frames,view,features):
        for b,pos,ids in groups(frames):
            bank=self.banks[b]
            if not bank.ready[ids,view].all():
                bank.publish(ids,view,features[pos])


class Prefix:
    def __init__(self,raw,extra):
        self.banks=raw,extra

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
        for key,dest in zip(keys,stage.view(torch.uint16).numpy(),strict=True):
            k=key[0]
            np.copyto(dest,self.banks[int(k>=RAW)].view[k if k<RAW else k-RAW])
        return True,{}

    def update(self,rows):
        parts=[[],[]]
        for key,row in rows:
            k=key[0]
            parts[int(k>=RAW)].append(((k if k<RAW else k-RAW,*key[1:]),row))
        for bank,rows in zip(self.banks,parts):
            if rows:
                bank.update(rows)

    def report(self):
        a,b=[bank.report() for bank in self.banks]
        return dict(shared130=True,raw=a,recovery=b,conflicts=a['conflicts']+b['conflicts'],
                    error=a['error'] or b['error'],prefix_key=a['prefix_key']+'+'+b['prefix_key'],
                    allocated_bytes=a['allocated_bytes']+b['allocated_bytes'])


def open_mixed(worker):
    # Derive the *old* identity while the raw manifest and image bank are still visible.
    prefix=LazyPrefix(worker,'cache_full')
    images=worker.frame_features.shared
    if not prefix.shared or images.total!=RAW or prefix.bank.total!=RAW:
        raise RuntimeError('Expected the original shared raw image and prefix banks')
    dataset=worker.cfg.actor.recovery_key142
    other=SharedFrames(HOST_BANK,dict(frames=REC,raw=images.key,recovery142=dataset))
    spec=shared.identity(worker,worker.cfg.actor.gar_shared130)
    spec.update(frames=REC,vision=other.key,recovery142=dataset)
    extra=shared.SharedPrefix(Path('/dev/shm')/f'gar-kv130-{os.getuid()}',spec)
    prefix.bank=Prefix(prefix.bank,extra)
    worker.frame_features.shared=Frames(images,other)
    worker._prefix125=prefix
