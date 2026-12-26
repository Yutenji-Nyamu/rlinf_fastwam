"""Choose candidates that hold the object up to release. Keep first-round failures."""
from order181replay import D,read,save
import numpy as np,json,shutil

C=D/'cpu'
def check(p):
    r=read(p)
    if not r['success'] or not r['stable']:return False
    with np.load(p.with_suffix('.npz'))as z:
        e=json.loads(str(z['events']))
        w=z['physical']
        end=e['release'][0]-1
        zoff=w[:,0,2]-w[:,1,2]
        xy=np.linalg.norm(w[end,0,:2]-w[end,1,:2])
        return bool(xy<.065 and zoff[end]>.08 and np.min(zoff[e['lift'][1]:end])>.05)
def promote(seed,mode):
    raw=C/f'{seed}-{mode}.json'
    if not raw.exists()or check(raw):return
    for opt in sorted(C.glob(raw.stem+'_W*.json')):
        if not check(opt):continue
        prev=C/'attempts'
        prev.mkdir(exist_ok=True)
        for x in (raw,raw.with_suffix('.npz')):
            f=prev/x.name
            if not f.exists():shutil.copyfile(x,f)
        dst=raw.with_suffix('.npz')
        tmp=dst.with_suffix('.tmp')
        shutil.copyfile(opt.with_suffix('.npz'),tmp);tmp.replace(dst)
        save(raw,read(opt));print('selected',opt.stem,flush=True);return
if __name__=='__main__':promote(97,'OGLP')
