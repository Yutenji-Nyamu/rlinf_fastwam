"""Fast planar receivers for the drawer task. Dynamic shadows use poses, lights and reset geometry only."""
from pathlib import Path
import json,sys,time
import cv2,numpy as np

cv2.setNumThreads(1)

def envelope(v):
    # Keep extremal support points for a compact convex proxy, even on flat surfaces.
    v=v.astype('f')
    i=np.arange(48)+.5
    z=1.-2*i/len(i)
    a=i*2.39996323
    radius=(1.-z*z)**.5
    axes=np.array([radius*np.cos(a),radius*np.sin(a),z],'f')
    return v[np.unique((v@axes).argmax(0))]

def study(root):
    src=root/'accel75/detached'
    out=root/'accel77'
    plate=dict(np.load(src/'fixed-plate.npz'))
    base=plate['rgb'].astype('f')
    z=plate['z']
    h,w=z.shape
    frames=[dict(np.load(src/f'f{t}.npz')) for t in range(0,251,50)]
    f0=frames[0]
    C=f0['eye'][0];fx=f0['K'][0,0,0]
    y,x=np.indices((h,w))
    xyz=np.stack([(x+.5-w/2)/fx,(h/2-y-.5)/fx,-np.ones_like(x)],axis=2)*z[...,None]
    plane=float(np.median((xyz@C[:3,:3].T+C[:3,3])[:,:,2]))
    source=src/'geo.npz'
    lights=[([0,-5,10],False),([1,0,1.8],True),([-1,0,1.8],True)]
    start=time.perf_counter()
    import hashlib
    # Cache against the input archive's identity. Avoid decoding the full mesh on a warm load.
    from zipfile import ZipFile
    with ZipFile(source) as entries:
        signature=hashlib.sha256(repr([(f.filename,f.file_size,f.CRC) for f in entries.infolist()]).encode())
    cache=out/('proxy48-'+signature.hexdigest()+'.npz')
    if not cache.exists():
        with np.load(source)as g:
            np.savez(cache,*[envelope(g['v'+str(k)])for k in range(len(f0['poses']))])
    built=time.perf_counter()
    with np.load(cache)as saved:links=[saved[f'arr_{k}']for k in range(len(f0['poses']))]
    indices=np.repeat(np.arange(len(links)),[len(v) for v in links])
    splits=np.cumsum([0]+[len(v) for v in links]).tolist()
    points=np.concatenate(links)
    points=np.c_[points,np.ones(len(points),'f')]
    cam=C[:3,:3].astype('f')
    orig=C[:3,3].astype('f')
    def render(poses,blur):
        v=(poses[indices,:3,:]@points[...,None])[...,0]
        dz=(v[:,2:]-plane).clip(0)
        code=np.zeros((h,w),'uint8')
        mask=np.empty_like(code)
        for k,(pos,point) in enumerate(lights):
            light=np.asarray(pos,'f')
            d=light-v if point else light[None,:]
            p=v-d*(dz/d[:,2:].clip(.001))
            p[:,2]=plane
            u=(p-orig)@cam
            uv=np.rint(8*(u[:,:2]/(-u[:,2:]).clip(.01)*[fx,-fx]+[w/2-.5,h/2-.5])).astype('i')
            mask.fill(0)
            for b,e in zip(splits[:-1],splits[1:]):
                if e-b>=3:
                    cv2.fillConvexPoly(mask,cv2.convexHull(uv[b:e]),1<<k,shift=3)
            code|=mask
        if blur is None:return code
        attenuation=lut[code]
        if blur:attenuation=cv2.GaussianBlur(attenuation,(0,0),blur)
        return np.minimum(base*attenuation,255)
    # Reset calibration under this proxy. For a missing pattern use the closest seen bitset.
    code=render(f0['poses'],None)
    lut=np.ones((8,3),'f')
    observed=[]
    for i in range(8):
        mask=(code==i)&(np.abs(f0['z'][0]-z)<.001)
        if mask.sum()>=50:
            lut[i]=np.median(f0['rgb'][0][mask]/np.maximum(base[mask],1),axis=0)
            observed.append(i)
    for i in set(range(8))-set(observed):
        # Missing all-occluded cases have only ambient lighting. Use the darkest
        # observed attenuation among the subsets, not an arbitrary nearby mask.
        subsets=[k for k in observed if k&i==k]
        lut[i]=np.min(lut[subsets],axis=0) if subsets else np.ones(3,'f')
    prepare=time.perf_counter()-built
    for f in frames:assert np.allclose(f['eye'][0],C)
    rows=[];fig=[]
    for i,f in enumerate(frames):
        target=f['rgb'][0].astype('f')
        mask=np.abs(f['z'][0]-z)<.001
        images=[target,f0['blank'][0]]
        metrics={}
        for blur in (0,2):
            im=render(f['poses'],blur)
            ts=[]
            for _ in range(12):
                t=time.perf_counter()
                im=render(f['poses'],blur)
                ts.append(1000*(time.perf_counter()-t))
            images.append(im)
            metrics[str(blur)]=dict(error=float(np.abs(target[mask]-im[mask]).mean()),ms=float(np.median(ts)))
        rows.append(dict(t=i*50,**metrics))
        if i:fig.append(np.hstack([np.where(mask[...,None],img,58).astype('uint8')for img in images]))
    data=dict(plane=plane,links=len(links),points=len(points),cache_s=built-start,prepare=prepare,observed=observed,lut=lut.tolist(),rows=rows)
    (out/'occ.json').write_text(json.dumps(data,indent=2))
    cv2.imwrite(str(out/'occ.jpg'),np.vstack(fig)[:,:,::-1])
    print(data)
if __name__=='__main__':study(Path(sys.argv[1]))
