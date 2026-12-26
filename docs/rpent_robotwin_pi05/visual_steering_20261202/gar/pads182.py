"""Compare a planned open jaw to the initial head-camera silhouette. Offline only."""
import os,json,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
from grip182 import A,V,ARM,calibrate,inputs,key,read,rootof,fk,orientation,silhouette,short_axis,tabletop_points
from aspect182 import anisotropy

def pads():
    # Both inner and outer faces of the distal pads, in the closing hand frame.
    s=np.array([-1.,1.])
    return np.stack(np.meshgrid(np.linspace(-.025,.035,13),np.hstack([s[0]*np.linspace(.045,.055,3),
            s[1]*np.linspace(.045,.055,3)]),np.linspace(-.009,.009,5),indexing='ij'),axis=-1)
PADS=pads()
def calculate(head,cam,plan,cal):
    close=int(np.flatnonzero(plan[:,6]<.8)[0])
    q=plan[close:close+1,:6]
    p=fk(ARM,q)[0].copy();d=orientation(q)[0]
    mask=silhouette(head,cal)
    region=tabletop_points(mask,cam)
    angle=np.deg2rad(short_axis(region))-np.arctan2(d[1,1],d[0,1])
    turn=(angle+np.pi/2)%np.pi-np.pi/2
    moved=Rotation.from_rotvec([0,0,turn]).as_matrix()@d
    center=cal.locate(head,cam)
    samples=np.stack([PADS@d.T+p,PADS@moved.T+np.r_[center,p[2]]])
    # Camera model and projection are shared. Reject any below-table points.
    C=np.asarray(cam['intrinsic_K'])@np.asarray(cam['extrinsic_cv'])[:3]
    uv=samples@C[:,:3].T+C[:,3]
    xy=np.floor(uv[...,:2]/uv[...,2:]).astype('i4')-np.array([0,112])
    x,y=np.moveaxis(xy,-1,0)
    visible=((x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])&(samples[...,2]>=.741))
    projected=np.zeros_like(visible,dtype='f')
    projected[visible]=distance_transform_edt(mask)[y[visible],x[visible]]
    core=(projected>0)
    # The raw mask can conservatively overestimate true collision depth.
    worst=projected.max(axis=(1,2,3))
    mass=core.sum(axis=(1,2,3))
    clearance=projected.sum(axis=(1,2,3))
    return dict(raw=round(anisotropy(mask),4),contact=mass.tolist(),overlap=np.round(clearance,2).tolist(),
        depth=np.round(worst,2).tolist(),visible=visible.sum(axis=(1,2,3)).tolist())

def metrics(rows,enable):
    out=[r for r in rows if r['changed']and enable(r)]
    hit=[x for x in out if not x['old']and x['new']]
    lost=[x for x in out if x['old']and not x['new']]
    return [len(out),len(hit),len(lost),sum(x['old']for x in rows)+len(hit)-len(lost)]
def main():
    os.nice(16)
    cal=calibrate()
    sources={key(c):c for c in read(V/'scan.json')}
    sources.update(read(A/'unseen182.json')['selected'])
    cases=read(A/'shapes182.json')['counterfactuals']
    allrows=[];delay=[]
    for label,x in cases.items():
        for b in x['base']['rows']:
            path=rootof(sources[b['tag']])
            cam=read(path/'initial.json')['camera'];head,_,_,cmd=inputs(path,0)
            start=time.perf_counter()
            r=calculate(head,cam,cmd,cal)
            delay.append(1000*(time.perf_counter()-start))
            allrows.append(dict(**b,**r,step=label))
    assert len(allrows)==237
    scores={}
    for name,rule in [('prior',lambda r:r['raw']>=1.4),
                      ('surface',lambda r:r['contact'][0]>r['contact'][1]),
                      ('area',lambda r:r['overlap'][0]>r['overlap'][1]),
                      ('depth',lambda r:r['depth'][0]>r['depth'][1])]:
        scores[name]={label:metrics([r for r in allrows if r['step']==label],rule)for label in cases}
        scores[name]['total']=metrics(allrows,rule)
    doc=dict(ms=round(float(np.median(delay)),3),groups=scores,rows=allrows)
    (A/'pads182.json').write_text(json.dumps(doc,allow_nan=False))
    print(doc['ms'],{k:v['total']for k,v in scores.items()})
    for v in allrows:
        if v['new']!=v['old'] and (v['raw']<1.4 or v['old']):print(v['tag'],v['old'],v['contact'],v['depth'])
if __name__=='__main__':main()
