"""Count existing calibration fields without decompressing trajectory images."""
from pathlib import Path
import json, zipfile
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parents[2]/'handoff182'
def check():
    src=json.loads((H/'x185/sources.json').read_bytes())
    rows=json.loads((H/'joint/dense158/manifest159.json').read_bytes())
    lookup=np.load(H/'x185/lookup.npy',mmap_mode='r')
    ids=np.load(H/'pi185/physical.npy')
    n=np.bincount(lookup[ids,0])
    assert len(n)==len(src)==2713 and n.sum()==599683
    totals=Counter()
    for i,(typ,name) in enumerate(src):
        folder=Path(name)
        tid=0 if i<108 else int(rows[i-108]['t'])
        status='not_indexed'
        if typ!='parquet':
            f=folder/'cameras.npz'
            e=folder/'execution.npz'
            if f.is_file():
                with zipfile.ZipFile(f) as z:
                    expected={f'{v}_camera_{k}_cv.npy' for v in ['head','left','right'] for k in ['intrinsic','extrinsic']}
                    if expected<=set(z.namelist()):status='cameras'
            if e.is_file() and status=='not_indexed':
                with zipfile.ZipFile(e) as z:
                    if {'intrinsic.npy','extrinsic.npy'}<=set(z.namelist()):status='execution'
        totals[tid,typ,status,0]+=1
        totals[tid,typ,status,1]+=int(n[i])
    result=[dict(task=t,kind=k,source=s,episodes=a,starts=totals[t,k,s,1])
            for (t,k,s,v),a in sorted(totals.items()) if v==0]
    (H/'pi185/calibrations.json').write_text(json.dumps(result,indent=2))
    print('missing',sum(r['episodes'] for r in result if r['source']=='not_indexed'),
        sum(r['starts'] for r in result if r['source']=='not_indexed'))
if __name__=='__main__':check()
