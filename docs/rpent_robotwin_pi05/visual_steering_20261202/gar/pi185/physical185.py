"""Expanded joint185 dataset row -> physical keys in encode185 safetensors.
Create once per reader. Use the actual draw IDs, never the prefix-cache slots.
k = build().keys(ids)  # [..., 5]; gather only k[k >= 0]. Never use -1 to index labels.
"""
from pathlib import Path
import argparse
import json
import numpy as np

H = Path(__file__).resolve().parents[2]/'handoff182'
OFFSETS = np.arange(5, dtype=np.int64)*40


class Physical:
    def __init__(self, current, episode, frame, task):
        self.current = np.asarray(current, dtype=np.int64)
        self.episode = np.asarray(episode, dtype=np.int64)
        self.frame = np.asarray(frame, dtype=np.int64)
        self.task = np.asarray(task, dtype=np.int64)
        n = len(self.frame)
        if not n or not (self.frame.shape == self.episode.shape == self.task.shape == (n,)):
            raise ValueError('inconsistent physical arrays')
        if self.current.min() < -1 or self.current.max() >= n:
            raise ValueError('physical key outside label range')
        same = np.diff(self.episode)==0
        if np.any(np.diff(self.episode)<0) or np.any(np.diff(self.frame)[same]!=1) or np.any(np.diff(self.task)[same]):
            raise ValueError('non-contiguous source trajectory')
        ends = np.r_[np.flatnonzero(~same)+1, n]
        self.remaining = np.repeat(ends, np.diff(np.r_[0,ends]))-np.arange(n)-1

    def keys(self, ids):
        ids = np.asarray(ids)
        if ids.dtype.kind not in 'iu': raise TypeError('expected integer dataset IDs')
        good = (ids>=0) & (ids<len(self.current))
        key = np.where(good, self.current[np.where(good, ids, 0).astype(np.int64)], -1)
        last = self.remaining[np.maximum(0,key)]
        valid = (key[...,None]>=0) & (OFFSETS<=last[...,None])
        return np.where(valid, key[...,None]+OFFSETS, -1)

    __getitem__ = keys

    def verify_shard(self,path):
        """Read only the indices and feature shape; return physical [start, stop)."""
        from safetensors import safe_open
        with safe_open(str(path),framework='pt',device='cpu') as z:
            k=z.get_tensor('key').numpy()
            if k.ndim!=1 or not len(k) or k[0]<0 or k[-1]>=len(self.frame) or np.any(np.diff(k)!=1):
                raise ValueError(f'invalid key range in {path}')
            if z.get_slice('feature').get_shape()!=[len(k),3,16,2048]:
                raise ValueError(f'feature layout mismatch in {path}')
            for name in ('episode','frame','task'):
                if not np.array_equal(z.get_tensor(name).numpy(),getattr(self,name)[k]):
                    raise ValueError(f'{name} mismatch in {path}')
        return int(k[0]), int(k[-1])+1


def build(home=H):
    h=Path(home)
    read=lambda p: json.loads(p.read_bytes())
    j=h/'joint185'
    old=np.load(h/'x185/lookup.npy',mmap_mode='r')
    p=np.load(h/'pi185/physical.npy')
    rows=read(j/'dense158/manifest159.json')
    old_rows=read(h/'joint/dense158/manifest159.json')
    added=read(h/'recovery185/pi185-candidate.json')['items']
    if rows!=old_rows+added: raise ValueError('training and teacher manifests disagree')
    old_count=108+len(old_rows)
    if len(p)!=599683 or not np.array_equal(old[p,3],np.arange(len(p))):
        raise ValueError('unexpected 182 physical table')
    valid=old[:,3]>=0
    if not np.array_equal(old[valid,:2], old[p[old[valid,3]],:2]):
        raise ValueError('style alias mismatch')
    episode,frame=old[p,:2].T
    if episode[-1]+1!=old_count: raise ValueError('episode count mismatch')
    ex_ep,ex_time=[episode],[frame]
    for i,r in enumerate(added,old_count):
        if r['style']!='recovery' or r['starts']!=list(range(r['cut'],r['n'])) or r['stop']!=r['n']:
            raise ValueError(r['key'])
        ex_time.append(r['starts'])
        ex_ep.append(np.full(len(r['starts']),i))
    ep=np.concatenate(ex_ep)
    times=np.concatenate(ex_time)
    tasks=np.asarray([0]*108+[r['t'] for r in rows])[ep]
    current=np.r_[old[:,3],np.arange(len(p),len(ep))]
    data=Physical(current,ep,times,tasks)
    pop=read(j/'population.json')
    if len(data.current)!=pop['expanded'] or len(ep)!=pop['starts']-12 or ep[-1]+1!=pop['episodes']:
        raise ValueError('joint185 population mismatch')
    # lengths counts actions, not subsequent images. Exactly 160 actions left means 159 future frames.
    used=current>=0
    lens=np.load(j/'lengths.npy',mmap_mode='r')
    if not np.array_equal(lens[used],np.minimum(160,1+data.remaining[current[used]])):
        raise ValueError('pre-action and label alignment mismatch')
    return data


def test():
    # 161 frames, 160 frames, then a 41-frame recovery beginning at cut=24.
    ep=np.repeat([0,1,2],[161,160,41])
    frames=np.r_[0:161,0:160,24:65]
    a=Physical([0,0,-1,1,160,161,320,321,322,361],ep,frames,ep)
    assert a[0].tolist()==a[1].tolist()==[0,40,80,120,160]
    assert (a[[-1,2,10,1234]]==-1).all()
    assert a[3].tolist()==[1,41,81,121,-1]
    assert a[5].tolist()==[161,201,241,281,-1]
    assert a[7].tolist()==[321,361,-1,-1,-1]
    assert a.frame[a[7][:2]].tolist()==[24,64]
    assert (a[[4,6,8,9]][:,1:]==-1).all()
    assert a[np.arange(10).reshape(2,5)].shape==(2,5,5)
    print('aliases, gaps, boundaries, recovery cut, invalid IDs passed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--home',type=Path,default=H)
    parser.add_argument('--shards',type=Path)
    args=parser.parse_args()
    if args.test: test()
    else:
        bridge=build(args.home)
        draws=np.load(args.home/'joint185/draws64.npy',mmap_mode='r')
        total=np.zeros(5,dtype=np.int64)
        for block in range(0,len(draws),65536):
            keys=bridge.keys(draws[block:block+65536]).reshape(-1,5)
            if (keys[:,0]<0).any(): raise ValueError('invalid actual draw')
            total+=(keys>=0).sum(0)
        print(dict(physical=len(bridge.frame),eligible=total.tolist()))
        if args.shards:
            cursor=0
            for path in sorted(args.shards.glob('keys-*-*.safetensors')):
                a,b=bridge.verify_shard(path)
                if cursor!=a: raise ValueError(f'missing or repeated keys at {cursor}')
                cursor=b
            if cursor!=len(bridge.frame): raise ValueError(f'incomplete at {cursor}')
            print('verified',cursor)
