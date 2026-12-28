"""Coverage and effective weights. Run on the frozen joint registry. No training or model calls."""
from pathlib import Path
import hashlib,json,sys
import numpy as np

def audit(base,mix):
    draw=np.load(base/'draws32.npy',mmap_mode='r')
    assert hashlib.sha256(draw.tobytes()).hexdigest()==json.loads((base/'draws32.json').read_bytes())['draw_sha256']
    entries=json.loads((base/'dense158/manifest159.json').read_bytes())
    # Expand the original unclipped lengths, including the 108 legacy drawer sequences.
    L=[]; segments=[]
    def add(starts,stop,dup):
        offset=len(L)
        L.extend(np.repeat(stop-np.array(starts),dup).tolist())
        segments.append((offset,len(L),dup))
    for r in json.loads(mix.read_bytes())['all']:
        (a,b),=r['spans'];add(range(a,b),b,1)
    assert len(L)==20068
    L.extend([50]*12);L.extend(L[:13460])
    for r in entries:add(r['starts'],r['stop'],1+int(r['style'] not in ('recovery','follow')))
    left=np.array(L)
    assert np.array_equal(left.clip(max=160),np.load(base/'lengths.npy'))
    counts=np.bincount(draw,minlength=len(left))
    assert counts[20068:20080].sum()==0
    mass=np.bincount(np.minimum((left-1)//40,4),weights=counts)
    ok=np.arange(5)[None,:]<=np.arange(5)[:,None]
    cover=(mass@ok).astype(int);assert cover[0]==len(draw)
    weights={}
    for gamma in (1.,.95,.9,.85,.8,.7,.5):
        raw=gamma**np.arange(5)
        valid=ok*raw
        eff=(mass@(valid/valid.sum(1,keepdims=True)))/len(draw)
        weights[str(gamma)]={'full':(raw/raw.sum()).round(6).tolist(),'with_short':eff.round(6).tolist()}
    return dict(offsets=[0,40,80,120,160],valid_upper=cover.tolist(),by_available_count=mass.astype(int).tolist(),
                average_valid=float(sum(cover)/len(draw)),weights=weights,
                policy='Original observation before action. Discard positions at/after stop. No distinction by guide count. Mask ambiguous arms separately in training.')
if __name__=='__main__':print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2))
