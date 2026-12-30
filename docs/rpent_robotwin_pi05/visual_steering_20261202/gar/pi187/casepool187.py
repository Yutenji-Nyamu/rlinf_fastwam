import numpy as np
from lanes187 import select,H,R,w
from collections import Counter
def run():
    p=select()[0];dd=H/'pi187/joint185'
    rows=w.read(R/'paired180.json')['rows']
    m=w.read(dd/'dense158/manifest159.json')
    draw=np.load(dd/'draws64.npy',mmap_mode='r')
    index=np.load(H/'pool187/full/x186/lookup.npy',mmap_mode='r')
    pre=np.bincount(index[draw[:64*4500],0],minlength=2981)
    hits=np.bincount(index[draw,0],minlength=2981)
    out=[]
    for row in rows:
        if row['agent'] and row['rules']:continue
        t=row['task'];s=row['seed']
        d=p[f'{t}-{s}-pi']
        v=w.read(d/'result.json')
        y=H/f'joint/scores/180000/{t}/5/{s}/tape.npz'
        def z(path):
            with np.load(path)as nn:
                a=nn['world'];times=[60,80,120,min(len(a)-1,160),len(a)-1]
                return dict(first_height_mm=np.rint(1000*(a[times,0,2]-a[0,0,2])).astype(int).tolist(),
                    end160_relative_mm=np.rint(1000*(a[times[3],0]-a[times[3],1])).astype(int).tolist())
        matches=[]
        for i,g in enumerate(m,108):
            if i<2713 or (g['t'],g['seed'])!=(t,s):continue
            matches.append(dict(pool=185 if i<2799 else 186 if i<2923 else 187,
                cut=g.get('cut'),branch=str(g.get('branch'))[:50],first4500=int(pre[i]),windows=int(hits[i])))
        first=v['history'][0]['answer']['edits']
        out.append(dict(t=t,seed=s,rules=row['rules'],agent=row['agent'],plain=row['rules_autonomous'],
            edits0=[[e['slot'],e['arm'],e['target']]for e in first],
            astra=z(d/'executed.npz'),other=z(y),matched_recoveries=matches))
    assert len(out)==37
    return out
if __name__=='__main__':print(json.dumps(run()))