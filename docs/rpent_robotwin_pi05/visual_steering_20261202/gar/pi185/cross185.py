"""Compare real entries across independent workers, including an aliased frame under other slot IDs."""
import os
from pathlib import Path
import json
import hashlib
import numpy as np


def read(f):
    return json.loads(f.read_bytes())


def keys(a, root):
    import compact182
    saved = compact182.drawer_frames
    def existing(rows, folder):
        with np.load(folder/'drawer_hashes.npz') as archive:
            return {key:archive[key] for key in archive.files if key != 'stamp'}
    try:
        compact182.drawer_frames = existing
        return compact182.aliases(read(root/'dense158/manifest159.json'),a/'prefix-hashes',
                                  read(root/'population.json')['expanded'],33540)
    finally:
        compact182.drawer_frames = saved


def views(path):
    lease=read(path/'lease.json')
    def view(name,size):
        file,dev,ino,n=lease[name]
        with open(file,'rb') as src:
            st=os.fstat(src.fileno())
            assert st.st_uid==os.getuid() and (st.st_dev,st.st_ino,st.st_size)==(dev,ino,n)
            assert n==size*lease['slots']
            return np.memmap(src,mode='r',dtype='u1',shape=(lease['slots'],size))
    return [view(k,n) for k,n in [('index',33),('ready',3),('data',17842176),('features',3145728)]]


def capture(path, positions):
    index,ready,kv,image=views(path)
    assert np.all(index[positions,0]==1) and np.all(ready[positions]==1)
    return [[hashlib.sha256(arr[i]).hexdigest() for arr in (kv,image)] for i in positions]


def prepare(a, root):
    alias=keys(a,root)
    dirs=[root / 'active' / f'64-{p}' for p in range(4)]
    draws=np.load(root/'draws64.npy',mmap_mode='r').reshape(-1)
    assert hashlib.sha256(draws.tobytes()).hexdigest()==read(root/'draws64.json')['draw_sha256']
    order=[np.load(d/'order.npy') for d in dirs]
    for d,o in zip(dirs,order):
        assert hashlib.sha256((d/'slots.npy').read_bytes()).hexdigest()==read(d/'map.json')['sha']
        assert np.array_equal(np.load(d/'slots.npy')[o], np.arange(len(o)))
    docs={}
    for target in (0,3):
        ctx=alias[order[target]]
        if target==0:
            ctx=np.unique(alias[draws[:36*64]])
        _,old,ids=np.intersect1d(alias[order[2]],ctx,assume_unique=True,return_indices=True)
        if target==0:
            ids=np.searchsorted(alias[order[target]],ctx[ids])
        else:
            # Spread checks across consecutive minibatches early during the next fill.
            old,ids=old[:128],ids[:128]
        assert np.array_equal(alias[order[2][old]],alias[order[target][ids]])
        docs[str(target)]=dict(pos=ids.tolist(), source=old.tolist(),
            aliases=int((order[2][old]!=order[target][ids]).sum()),sha=capture(dirs[2],old))
    return docs


def compare(path,doc):
    got=capture(path,doc['pos'])
    matched=np.array(got)==np.array(doc['sha'])
    return dict(rows=len(got), aliases=doc['aliases'], kv_match=int(matched[:,0].sum()),
                vision_match=int(matched[:,1].sum()),slots_changed=int(np.sum(
                    np.asarray(doc['pos'])!=doc['source'])))


def layer_comparison(a, root, trial, output, when):
    """Split equal aliases by layer. Never return activations to the caller."""
    if when=='first':
        alias=keys(a,root)
        current=trial
        nxt=root/'active/64-3'
        slots=np.load(current/'slots.npy')
        draw=np.load(root/'draws64.npy',mmap_mode='r').reshape(-1)
        selected=np.unique(slots[draw[:36*64]])
        assert selected.min()>=0
        o1=np.load(current/'order.npy')
        o2=np.load(nxt/'order.npy')
        _,i,j=np.intersect1d(alias[o1[selected]],alias[o2],return_indices=True,assume_unique=True)
        i=selected[i]
        early=np.argsort(j)[:32]
        i,j=i[early],j[early]
        record=dict(source=i.tolist(),dest=j.tolist(),same_id=(o1[i]==o2[j]).tolist())
        assert np.array_equal(alias[o1[i]],alias[o2[j]])
    else:
        assert when=='second'
        current=root/'active/64-3'
        record=read(output)
    index, ready, kv, im = views(current)
    ids=record['source' if when=='first' else 'dest']
    assert all(index[i,0]==1 and ready[i].all() for i in ids)
    def fingerprints(i):
        return [hashlib.sha256(v).hexdigest() for v in kv[i].reshape(18,-1)]+[hashlib.sha256(im[i]).hexdigest()]
    h=[fingerprints(i) for i in ids]
    if when=='first':
        record['h']=h
        output.write_text(json.dumps(record))
        return dict(rows=len(h),last_slot=max(record['dest']))
    equal=np.array(h)==np.array(record['h'])
    return dict(rows=len(h),same_id=sum(record['same_id']),layers=equal[:,:18].sum(0).tolist(),
                images=int(equal[:,18].sum()))
