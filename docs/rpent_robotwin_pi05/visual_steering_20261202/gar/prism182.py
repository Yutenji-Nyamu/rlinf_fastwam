"""Single RGB shadow test. Deproject a solid resting on the table, without a learned detector."""
import json,os,sys,time
from pathlib import Path
import numpy as np
from scipy import ndimage
def rectangle(points,eye,depth):
    """Infer the footprint and height from the support function of the projected 3-D box."""
    # Project the silhouette back onto the table. An elevated position projects
    # radially away from the camera's ground projection by depth/(depth-height).
    # For every rectangle angle and height, invert the observed four extremes.
    v=(points-eye[:2])
    ang=np.deg2rad(np.arange(0,360,2))
    basis=np.stack([np.cos(ang),np.sin(ang)])
    support=np.percentile(v@basis,99,axis=0)
    plane=np.arange(0.,.161,.004)
    ratio=1-plane[:,None]/depth
    pre=np.where(support>0,support*ratio,support)
    high=np.stack([pre[:,0:45],pre[:,45:90]],-1)
    low=-np.stack([pre[:,90:135],pre[:,135:180]],-1)
    width=high-low;ctr=(high+low)*.5
    # Compare the reconstructed envelope to 36 observed directions, including diagonals.
    dot=ang[None,::5]-ang[:45,None]
    vectors=np.stack((np.cos(dot),np.sin(dot)),axis=1)
    edge=(ctr[:,:,0,None]*vectors[None,:,0]+ctr[:,:,1,None]*vectors[None,:,1]+
           .5*(width[:,:,0,None]*abs(vectors[None,:,0])+width[:,:,1,None]*abs(vectors[None,:,1])))
    predicted=np.maximum(edge,edge/ratio[:,:,None])
    cost=np.mean(np.abs(predicted-support[None,None,::5]),axis=2)
    cost[(width<.008).any(2)]=np.inf
    i,j=np.unravel_index(np.argmin(cost),cost.shape)
    if not np.isfinite(cost[i,j]):return None
    x,y=width[i,j]
    return dict(ratio=float(max(x,y)/min(x,y)),mm=sorted(np.round(width[i,j]*1000,2).tolist()),
                height_mm=round(plane[i]*1000),axis_deg=int(j*2+90*(x>y)),residual_mm=round(float(cost[i,j]*1000),3))
def measure(rgb,camera,cal):
    from grip182 import silhouette,tabletop_points
    mask=silhouette(rgb,cal)
    labels,n=ndimage.label(mask,np.ones((3,3)))
    if not n:return None
    main=labels==1+np.argmax(np.bincount(labels.ravel())[1:])
    if main.sum()<16:return None
    pts=tabletop_points(main,camera)
    ext=np.array(camera['extrinsic_cv'])[:3]
    eye=np.linalg.solve(ext[:,:3],-ext[:,3])
    return rectangle(pts,eye,eye[2]-.741)
def study():
    from grip182 import read,A,V,inputs,rootof,calibrate,change_axis
    from assess182 import compare
    os.nice(15)
    cal=calibrate();scenes={}
    timing=[]
    for c in read(V/'scan.json'):
        s=str(c['seed'])
        if s in scenes:continue
        root=rootof(c)
        rgb,_,_,_=inputs(root,0)
        camera=read(root/'initial.json')['camera']
        start=time.monotonic()
        scenes[s]=measure(rgb,camera,cal)
        timing.append(time.monotonic()-start)
    assert len(scenes)==192
    r=read(A/'projected182.json')
    sets={'original':[k for k,v in r.items()if change_axis(v) and v['ratio']>=1.4]}
    other=read(A/'unseen182.json')['selected']
    for k in ('84500','100000'):sets[k]=[s for s in other if s.startswith(k+'-')]
    blocks={}
    for name,ids in sets.items():
        chosen=[k for k in ids if scenes[k.split('-')[-1]] and scenes[k.split('-')[-1]]['ratio']>=1.4]
        blocks[name]={'base':compare(ids,'early_pa'),'prism':compare(chosen,'early_pa')}
        print(name,[(r['count'],r['original'],r['held'],r['rescued'],r['lost']) for r in blocks[name].values()],flush=True)
    datum=dict(data=scenes,counterfactuals=blocks,median_ms=round(1000*float(np.median(timing)),3))
    (A/'shapes182.json').write_text(json.dumps(datum,allow_nan=False))
    print('1730',scenes['1730'],'time',datum['median_ms'],flush=True)
if __name__=='__main__':study()
