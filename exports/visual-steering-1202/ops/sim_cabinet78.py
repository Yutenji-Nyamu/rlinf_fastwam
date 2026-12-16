"""RoboTwin offline input A/B. Geometry-only silhouette; RGB-D only at reset and on a separate calibration trajectory."""
import sys,json,time
from pathlib import Path
import numpy as np,cv2
root=Path(sys.argv[1])
out=root/'accel78'
sys.path.insert(0,str(root/'accel72/src'))
from sim_atlas66 import zbuf
cv2.setNumThreads(1)

def setup(src,base,C,fx,plane):
    h,w=base.shape[:2]
    f0=np.load(src/'f0.npz')
    lut=np.asarray(json.loads((root/'accel77/occ.json').read_bytes())['lut'],'f')
    source=src/'geo.npz'
    lights=[([0,-5,10],False),([1,0,1.8],True),([-1,0,1.8],True)]
    start=time.perf_counter()
    import hashlib
    # Cache against the input archive's identity. Avoid decoding the full mesh on a warm load.
    from zipfile import ZipFile
    with ZipFile(source) as entries:
        signature=hashlib.sha256(repr([(f.filename,f.file_size,f.CRC) for f in entries.infolist()]).encode())
    cache=root/'accel77'/('proxy48-'+signature.hexdigest()+'.npz')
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

    return render

def study():
    src=root/'accel75/detached'
    atlas=root/'accel67/calib'
    assert json.loads((atlas/'capture.json').read_bytes())['seed']==0
    assert json.loads((src/'capture.json').read_bytes())['seed']==53
    tags=json.loads((src/'capture.json').read_bytes())['links']
    f0=dict(np.load(src/'f0.npz'))
    bank=[dict(np.load(atlas/f'f{t}.npz')) for t in range(0,251,50)]
    with np.load(src/'geo.npz')as f:g={k:f[k]for k in f.files if k[0]in 'vf'}
    fixed=dict(np.load(src/'fixed-plate.npz'))
    H,W=fixed['z'].shape
    K=f0['K'];C=f0['eye'][0];fx=K[0,0,0]
    lights=setup(src,fixed['rgb'].astype('f'),C,fx,.74)
    archive=np.load(root/'accel67/all-eyes/compact.npz')
    previous=archive['head_raw']
    y,x=np.indices((H,W));rays=np.stack([(x+.5-W/2)/fx,(H/2-y-.5)/fx,-np.ones_like(x)],axis=2)
    def plate(eye,background):
        # Horizontal table and vertical wall are stationary world geometry. No render call.
        ray=rays@eye[:3,:3].T
        start=eye[:3,3]
        dt=(.74-start[2])/np.minimum(ray[...,2],-1.e-6)
        dw=(.4-start[1])/np.maximum(ray[...,1],1.e-6)
        depth=np.minimum(dt,dw)
        pos=(start+ray*depth[...,None]-C[:3,3])@C[:3,:3]
        uv=pos[...,:2]*[fx,-fx]/np.maximum(-pos[...,2:],1.e-6)+[W/2-.5,H/2-.5]
        visible=((uv[...,0]>=0)&(uv[...,0]<W)&(uv[...,1]>=0)&(uv[...,1]<H))
        rgb=cv2.remap(background,uv.astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        rgb[dw<dt]=[232,217,217]
        return rgb,depth.astype('f'),visible
    def project(eye,M,d):
        tag=np.full((H,W),-1,'i')
        for j,T in enumerate(np.linalg.inv(eye)@M):
            v=g[f'v{j}']@T[:3,:3].T+T[:3,3]
            v[:,2]*=-1
            v[:,:2]=v[:,:2]*[fx,-fx]/v[:,2:].clip(.001)+[W/2-.5,H/2-.5]
            zbuf(v,g[f'f{j}'].astype('i'),d,tag,j)
        return tag
    restore_object = 'object' in sys.argv[2:]
    name = 'object' if restore_object else 'cabinet'
    # Reuse matching link surfaces regardless of the object selected for this episode.
    # Match by vertices and topology. Calibrate the held object solely from its own reset.
    with np.load(atlas/'geo.npz') as other:
        fixed_ids=[i for i in range(len(tags))if np.array_equal(g[f'v{i}'],other[f'v{i}']) and np.array_equal(g[f'f{i}'],other[f'f{i}'])]
    assert set(range(52,56))<=set(fixed_ids) and 56 not in fixed_ids
    mask=project(C,f0['poses'],fixed['z'].copy())==56
    inner=cv2.erode(mask.astype('uint8'),np.ones((3,3),'uint8'))>0
    assert inner.any()
    fallback=np.median(f0['rgb'][0][inner],0).astype('uint8')
    def compose(eye,M,depth,bg):
        label=project(eye,M,depth)
        yy,xx=np.nonzero(label>=0)
        ids=label[yy,xx]
        P=rays[yy,xx]*depth[yy,xx,None]
        T=(np.linalg.inv(M)@eye)[ids]
        local=(T[:,:3,:3]@P[...,None])[...,0]+T[:,:3,3]
        new=bg.copy()
        cabinet=np.array([k.startswith('link_')for k in tags])[ids]
        obj=ids==56
        color=np.full((len(ids),3),183,'uint8')
        color[cabinet]=[189,137,90];color[obj]=fallback
        seen=np.zeros(len(ids),bool)
        # Prefer this reset for visible cabinet panels and transfer only unseen surfaces.
        for source in [f0,*bank]:
            rest=np.flatnonzero(~seen&((cabinet | obj if restore_object else cabinet) if source is f0 else np.isin(ids,fixed_ids)))
            for n,anchor in enumerate(source['eye']):
                if not len(rest):break
                tr=(np.linalg.inv(anchor)@source['poses'])[ids[rest]]
                pos=(tr[:,:3,:3]@local[rest,:,None])[...,0]+tr[:,:3,3]
                z=-pos[:,2]
                u,v=np.floor(pos[:,:2]*[fx,-fx]/z[:,None].clip(.001)+[W/2,H/2]).astype('i').T
                ok=(z>.01)&(u>=0)&(v>=0)&(u<W)&(v<H)
                u=u.clip(0,W-1);v=v.clip(0,H-1)
                ok&=np.abs(source['z'][n,v,u]-z)<.005
                color[rest[ok]]=source['rgb'][n,v[ok],u[ok]]
                seen[rest[ok]]=True
                rest=rest[~ok]
        new[yy,xx]=color
        return new,label,float(seen.mean())
    rows=[];images=[];heads=[];wrists=[];bare=[];first=[]
    for t in [50,100,150,200,250]:
        with np.load(src/f'f{t}.npz')as data:
            E=data['eye'];M=data['poses']
        assert np.array_equal(E[0],C)
        timer=time.monotonic()
        bg=lights(M,2).astype('uint8')
        tag=project(C,M,fixed['z'].copy())
        old=previous[t//50]
        head=old.copy()
        # Transfer the drawer interior also into the original head image.
        alternative=compose(E[0],M,fixed['z'].copy(),bg)[0]
        head[(tag==53)|(tag==56)]=alternative[(tag==53)|(tag==56)]
        heads.append(head)
        bare.append(np.where((tag<0)[...,None],fixed['rgb'],old))
        first.append(np.where((tag<0)[...,None],f0['blank'][0],old))
        new=[];row=dict(t=t)
        for n in [1,2]:
            rgb,d,visible=plate(E[n],bg)
            im,label,coverage=compose(E[n],M,d,rgb)
            row[str(n)]=dict(texture=coverage,visible=float(visible[label<0].mean()) if (label<0).any() else None)
            new.append(im)
        wrists.append(np.stack(new))
        row['cpu_s']=time.monotonic()-timer
        # Native target observations enter only the score and the contact sheet.
        target=archive['head_native'][t//50]
        err=lambda a,b:float(abs(a.astype('f')-b).mean())
        row['head']=[err(v,target)for v in [old,first[-1],bare[-1],head]]
        for n,side in enumerate(['left','right']):
            truth=archive[side+'_native'][t//50]
            prior=archive[side+'_raw'][t//50]
            row[str(n+1)]['mae']=[err(v,truth)for v in [prior,new[n]]]
        rows.append(row)
        print(row,flush=True)
        for n,side in enumerate(['head','left','right']):
            images.append(np.hstack([archive[side+'_native'][t//50],archive[side+'_raw'][t//50],head if n==0 else new[n-1]]))
    cv2.imwrite(str(out/f'{name}.jpg'),np.vstack(images)[:,:,::-1])
    np.savez(out/('object.npz' if restore_object else 'material.npz'),head_shadow=np.stack(heads),arms_library=np.stack(wrists))
    (out/f'{name}.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':study()
