"""Check a raw silhouette against the calibrated footprint before changing a grasp."""
import json,os,time
import numpy as np
from scipy import ndimage

def anisotropy(binary):
    labels,n=ndimage.label(binary,np.ones((3,3)))
    if not n:return 0.
    selected=labels==1+np.argmax(np.bincount(labels.ravel())[1:])
    cloud=np.column_stack(np.where(selected))
    if len(cloud)<16:return 0.
    low,high=np.linalg.eigvalsh(np.cov(cloud.T))
    return float(np.sqrt(high/low)) if low>1e-8 else 0.

def summarize(rows,ratios):
    enabled=[v for v in rows if ratios[v['tag'].split('-')[-1]]>=1.4 and v['changed']]
    return dict(flagged=len(rows),changed=len(enabled),before=sum(x['old']for x in rows),
                saved=sum(x['new']and not x['old']for x in enabled),
                lost=sum(x['old']and not x['new']for x in enabled),
                skipped_gains=[v['tag']for v in rows if v['new']and not v['old'] and v not in enabled],
                missed=[v['tag']for v in enabled if v['old']and not v['new']])

def study():
    from grip182 import read,A,V,inputs,rootof,calibrate,silhouette
    os.nice(15)
    cal=calibrate()
    linear={};delay=[]
    for c in read(V/'scan.json'):
        s=str(c['seed'])
        if s in linear:continue
        im=inputs(rootof(c),0)[0];start=time.monotonic()
        linear[s]=anisotropy(silhouette(im,cal))
        delay.append(time.monotonic()-start)
    assert len(linear)==192
    p=read(A/'shapes182.json')
    variants={'table':dict.fromkeys(linear,2.),'image':linear,'prism':{k:(r or {}).get('ratio',0)for k,r in p['data'].items()}}
    results={}
    for name,ratio in variants.items():
        results[name]={k:summarize(v['base']['rows'],ratio)for k,v in p['counterfactuals'].items()}
        print(name,'1730',round(ratio['1730'],2),[(v['changed'],v['saved'],v['lost']) for v in results[name].values()],flush=True)
    data=dict(image=linear,tests=results,median_ms=1000*float(np.median(delay)),prism_ms=p['median_ms'])
    (A/'aspect182.json').write_text(json.dumps(data,allow_nan=False))
if __name__=='__main__':study()
