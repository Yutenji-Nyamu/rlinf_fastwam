"""Exact X186 endpoint crosswalk. Run under xlong186/follow187 with the 50k pool."""
import json,sys,os,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
folder=Path(__file__).resolve().parent
L=folder.parent
sys.path.insert(0,str(L))
from evalfollow import cases,sparse
from xdata import Windows,D,POOL,FK,Frames,read,resize
from xmodel import encode
from PIL import Image

def setup(w):
    lookup=np.load(D/'lookup.npy')
    rows=read(POOL/'dense158/manifest159.json')
    keys={}
    for i,r in enumerate(rows):
        if r['style']!='follow':continue
        keys[r['key']]=i+108
        if r['source']=='drawer':keys[(r['group'],float(r['branch']))]=i+108
    ep_time={(int(a),int(b)):i for i,(a,b,_,__) in enumerate(lookup)if a>=108 and rows[a-108]['style']=='follow'}
    def find(ref,u):
        k=next(v for t,v in ref['branch_keys'].items()if float(t)==u)
        ep=keys[(ref['name'].rsplit('-',1)[0],float(k))] if str(k)in('0','1','0.0','1.0') else keys[k]
        return ep_time[(ep,ref['clock'])]
    return find,lookup,rows
def main():
    w=Windows();fk=FK();img=Frames()
    find,lookup,rows=setup(w)
    freq=np.bincount(w.draws.ravel(),minlength=len(lookup))
    prompts=read(D/'prompts.json')
    total=Counter()
    mandatory=np.any(w.catalog==2,axis=(1,2))
    fl=np.array([False]*108+[r['style']=='follow'for r in rows])[lookup[:,0]]
    total.update(windows=int(freq.sum()),follow=int(freq[fl].sum()),mandatory=int(freq[mandatory].sum()))
    hist={}
    for t in range(5):
        valid=np.array([False]*108+[r['t']==t and r['style']=='follow' for r in rows])[lookup[:,0]]
        hist[t]=dict(follow=int(freq[valid].sum()),mandatory=int(freq[valid&mandatory].sum()))
    result=[]
    for ref,j,arm,rgb,q,paths in cases('joint'):
        values=[]
        ids=[]
        orig=np.stack([resize(Image.fromarray(v)) for v in rgb])
        for u in (0,1):
            k=find(ref,u)
            ids.append(k)
            c=arm.start//7
            s=slice(c*10,c*10+9)
            actual=w.action[w.starts[k]+j,s]
            g,m=sparse(fk,[dict(offset=arm.start,slot=j+1,values=paths[u][j,arm])])
            state=encode(fk.ee(q))
            pixels,token=img[k]
            assert w.length[k]>j
            values.append(dict(k=int(k),draws=int(freq[k]),target_error=float(abs(g[j,s]-actual).max()),
                    mask_cells=int(m.sum()),mandatory=bool(w.catalog[k,j,c]==2),
                    text_ok=prompts[token]==ref['text'],state_error=float(abs(w.state[k]-state).max()),
                    image_error=float(np.mean(abs(pixels.astype(float)-orig)))))
        result.append(dict(name=ref['name'],stage=ref['stage'],slot=j+1,branches=values))
        if len(result)%100==0:print('endpoint',len(result),flush=True)
    allv=[r for row in result for r in row['branches']]
    total.update(pairs=len(result),endpoints=len(allv),sampled=sum(r['draws']>0 for r in allv),
                 text_match=sum(r['text_ok']for r in allv),must=sum(r['mandatory'] for r in allv),
                 goal_match=sum(r['target_error']<1e-5 for r in allv),state_match=sum(r['state_error']<1e-5 for r in allv),
                 image_match=sum(r['image_error']==0 for r in allv),max_goal_error=max(r['target_error'] for r in allv),
                 max_state_error=max(r['state_error'] for r in allv),median_draws=float(np.median([r['draws']for r in allv])))
    doc=dict(totals=dict(total),by_task=hist,rows=result)
    (folder/'exposure.json').write_text(json.dumps(doc,allow_nan=False))
    print('done',total,hist)
if __name__=='__main__':main()
