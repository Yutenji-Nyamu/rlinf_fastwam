"""Bank format. One observation precedes command t. Tail padding is always outside the loss."""
import hashlib,json,numpy as np,os,sys
from pathlib import Path
H=Path(__file__).resolve().parent
P=H/'frames152'
def pack():
    rows=[]
    matched=json.loads((H/'match152.json').read_bytes())
    assert len(matched)==50
    seen={}
    changed=set()
    for f in sorted(P.glob('*.npz')):
        with np.load(f)as z:
            r=json.loads(str(z['meta']));n=r['n']
            rgb=z['rgb'];q=z['q'];physical=z['physical'];starts=r['starts']
        assert (len(starts),3,240,320,3)==rgb.shape and q.shape==(1+n,14) and physical.shape==(n,12)
        assert np.isfinite(q).all() and np.isfinite(physical).all() and starts[-1]<n
        if r['style']=='recovery':
            cut=r['cut']
            if r['tag']=='regrasp':
                assert r['stages'][1:3]==[[cut+24,'retry'],[cut+72,'lift']]
                assert q[cut+12,6]>.98
                r['targets']=[(cut+t,j)for t,j in [(12,6),(24,0),(56,0),(72,6),(40,0),(92,0)]]
                r['stop']=cut+92
                r['starts']=[i for i in starts if i<r['stop']]
            else:
                lo=next(i for i,k in r['stages']if k=='lower')
                r['targets']=[(lo,0),(n-1,0),(n,6)]
                r['stop']=n
        else:
            old=r['text']
            r['text']=matched[str(r['episode'])]['text']
            if old!=r['text']:changed.add(r['episode'])
            assert seen.setdefault(r['episode'],r['text'])==r['text']
            assert len(starts)==40 and starts[0]==0 and starts[-1]==n-1
            r['stop']=n
        # np.load on a zip member loads the whole episode. Split images once; mmap each view set directly.
        for key,val in [('rgb',rgb),('q',q)]:
            dst=P/f'{f.stem}-{key}.npy'
            if not dst.exists():
                with dst.with_suffix('.tmp').open('wb')as tmp:np.save(tmp,val)
                dst.with_suffix('.tmp').replace(dst)
            assert np.array_equal(np.load(dst,mmap_mode='r'),val)
        r['sha']=hashlib.sha256(f.read_bytes()).hexdigest()
        rows.append(r)
    print('paired text',len(seen),'adjusted',len(changed),flush=True)
    assert len(rows)==110 and len(seen)==34
    data=json.dumps(rows,sort_keys=True)
    (P/'manifest.json').write_text(data)
    print('pack',len(rows),sum(len(r['starts'])for r in rows),hashlib.sha256(data.encode()).hexdigest(),flush=True)
if __name__=='__main__':pack()
