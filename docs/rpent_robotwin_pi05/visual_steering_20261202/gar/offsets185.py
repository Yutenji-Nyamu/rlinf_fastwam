"""Estimate usable observation offsets in the unmodified 182 registry. CPU only."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
def inspect(base):
    draws=np.load(base/'draws32.npy',mmap_mode='r')
    assert hashlib.sha256(draws.tobytes()).hexdigest()==json.loads((base/'draws32.json').read_bytes())['draw_sha256']
    flags=np.load(base/'catalog.npy',mmap_mode='r')
    counts=np.bincount(draws,minlength=len(flags))
    available=np.load(base/'lengths.npy')
    offsets=np.zeros(len(flags),dtype='int64')
    for a in range(0,len(flags),6000):
        m=(flags[a:a+6000]==2).any(2)
        assert m.sum(1).max()<=1
        offsets[a:a+len(m)]=np.where(m.any(1),1+m.argmax(1),0)
    # Length is capped at 160, so retain the step count before truncation.
    left=available.astype('int64')
    i=33540
    for r in json.loads((base/'dense158/manifest159.json').read_bytes()):
        n=np.repeat(r['stop']-np.array(r['starts']),1+int(r['style'] not in ('follow','recovery')))
        left[i:i+len(n)]=n
        i+=len(n)
    assert i==len(left) and np.array_equal(np.minimum(left,160),available)
    mandatory=offsets>0
    def total(a):return int(counts[a].sum())
    out=dict(n=int(counts.sum()),mandatory=total(mandatory),within=total(mandatory&(left>offsets)),base24=total(~mandatory&(left>24)),
             lead=[total((offsets>l)&(offsets<=h)) for l,h in ((0,50),(50,100),(100,160))],
             method='In-tape upper bound. No check of actual frame integrity. Exclude missing, invalid and hidden sources in the loader.')
    return out
if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1]))))
