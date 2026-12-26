"""Exact row aliases for the frozen prefix only. Never change sample ids, actions, masks or timing."""
from pathlib import Path
from collections import defaultdict
import hashlib,sys,json,time,os
import numpy as np

def drawer_frames(rows,folder):
    folder.mkdir(exist_ok=True,parents=True)
    # Use all RGB bytes from this exact version. The ledger is indexed by (key, length).
    fp=folder/'drawer_hashes.npz'
    index={r['key']:Path(r['folder'])/'rgb.npy'for r in rows if r['source']=='drawer'}
    signature=lambda:hashlib.sha256(json.dumps([(k,p.stat().st_size,p.stat().st_mtime_ns) for k,p in index.items()]).encode()).hexdigest()
    stamp=signature()
    if fp.is_file():
        with np.load(fp)as z:
            if str(z['stamp'])==stamp:return {k:z[k]for k in index}
    frames={}
    for k,p in index.items():
        im=np.load(p,mmap_mode='r')
        assert im.dtype==np.uint8 and im.ndim==5 and im.shape[1:]==(3,240,320,3)
        frames[k]=np.array([hashlib.blake2b(np.ascontiguousarray(x),digest_size=16).digest() for x in im],dtype='V16')
    assert signature()==stamp
    tmp=fp.with_name('drawer-%s.npz'%os.getpid())
    np.savez(tmp,stamp=stamp,**frames)
    tmp.replace(fp)
    return frames

def aliases(rows,folder,size,base):
    start=time.time()
    index=drawer_frames(rows,folder)
    out=np.arange(size,dtype=np.int32);offset=base
    seen=defaultdict(dict)
    for row in rows:
        mul=1+(row['style']not in ('follow','recovery'))
        n=len(row['starts'])
        # The older fixed bank and original expert episodes are not remapped.
        if row['source']not in ('drawer','replayed') or 'folder'not in row:
            offset+=n*mul;continue
        p=Path(row['folder'])
        h=index[row['key']] if row['source']=='drawer'else np.load(p/'views.npy')
        assert h.dtype==np.dtype('V16') and len(h)>max(row['starts'])
        q=np.load(p/'q.npy',mmap_mode='r')
        group=seen[(row['t'],row['seed'],row['text'])]
        for t in row['starts']:
            key=(h[t].tobytes(),np.asarray(q[t],'<f4').tobytes())
            for j in range(mul):
                style=row['style'] if mul==2 and not j else ''
                out[offset]=group.setdefault((key,style),offset)
                offset+=1
    assert offset==size and np.array_equal(out[out],out)
    print('aliases',size,len(np.unique(out)),round(time.time()-start,1),flush=True)
    return out

def mapping(ids,alias):
    active=np.unique(ids)
    remap=alias[active]
    # Only representatives actually sampled in this segment are used for prefill.
    _,first,inverse=np.unique(remap,return_index=True,return_inverse=True)
    slots=np.full(len(alias),-1,dtype='i4')
    order=active[first]
    slots[active]=inverse
    assert np.array_equal(slots[order],np.arange(len(order)))
    assert np.array_equal(alias[order[slots[ids]]],alias[ids])
    return order,slots,len(active)

def estimate():
    from pool182 import A,BASE,NEW,build,event_catalog,drawing,read,write
    dst=A/'row_audit'
    info=build(dst,'single',None)
    event_catalog(dst,info)
    drawing(dst,info,32,'single')
    v=read(dst/'draws32.json')
    mask=aliases(info,A/'prefix-hashes',read(dst/'population.json')['expanded'],NEW)
    np.save(dst/'aliases.npy',mask)
    report=[]
    x=np.load(dst/'draws32.npy')
    for i,(l,r) in enumerate(zip(v['edges'],v['edges'][1:])):
        order,slots,n=mapping(x[l*32:r*32],mask)
        assert n==v['unique_slots_before'][i] and len(order)==v['maps'][i][0]
        assert np.array_equal(slots,np.load(dst/'active'/f'32-{i}'/'slots.npy'))
        report.append(dict(before=n,after=len(order),gib=round(len(order)*20987940/2**30,3)))
    write(dst/'report.json',report);print(report)
if __name__=='__main__':
    os.nice(14)
    estimate()
