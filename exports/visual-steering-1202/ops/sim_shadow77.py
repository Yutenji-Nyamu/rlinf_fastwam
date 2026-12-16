"""CPU geometric reference for the split-space renderer. All scoring frames are held out."""
import json,time,sys
from pathlib import Path
import numpy as np
import open3d as o3d
import cv2

def visible(scene,pos,vector,point):
    d=np.broadcast_to(np.array(vector,'f'),pos.shape)
    ray=d-pos if point else d
    norm=np.linalg.norm(ray,axis=-1)
    ray=ray/norm[...,None]
    rays=np.concatenate((pos+.001*ray,ray),-1).astype('f')
    occ=scene.cast_rays(o3d.core.Tensor(rays),nthreads=3)['t_hit'].numpy()<norm-.001
    power=(1/np.maximum(norm,.01)**2 if point else .5)*np.maximum(ray[...,2],0)
    return occ.astype('f'),power

def apply(root):
    src=root/'accel75/detached'
    out=root/'accel77'
    out.mkdir(exist_ok=True)
    phys=json.loads((src/'capture.json').read_bytes())
    plate=np.load(src/'fixed-plate.npz')
    base=plate['rgb'].astype('f')
    z=plate['z']
    h,w=z.shape
    f0=np.load(src/'f0.npz')
    C=f0['eye'][0];fx=f0['K'][0,0,0]
    y,x=np.indices((h,w))
    xyz=np.stack([(x+.5-w/2)/fx,(h/2-y-.5)/fx,-np.ones_like(x)],axis=2)*z[...,None]
    xyz=(xyz@C[:3,:3].T+C[:3,3]).astype('f')
    g=dict(np.load(src/'geo.npz'))
    lights=[([0,-5,10],False),([1,0,1.8],True),([-1,0,1.8],True)]
    result=[];pictures=[]
    for t in range(0,251,50):
        tic=time.monotonic()
        data=dict(np.load(src/f'f{t}.npz'))
        assert np.array_equal(data['eye'][0],C)
        scene=o3d.t.geometry.RaycastingScene(nthreads=3)
        for k,T in enumerate(data['poses']):
            v=g['v'+str(k)]@T[:3,:3].T+T[:3,3]
            scene.add_triangles(o3d.core.Tensor(v.astype('f')),o3d.core.Tensor(g['f'+str(k)].astype('uint32')))
        built=time.monotonic()
        a=[visible(scene,xyz,pos,point) for pos,point in lights]
        traced=time.monotonic()
        occ=np.stack([x[0]for x in a],-1)
        power=np.stack([x[1]for x in a],-1)
        frac=(occ*power).sum(2)/(.5+power.sum(2))
        shadow=base*np.power(np.maximum(1-frac,.01),1/2.2)[...,None]
        # The calibration uses the natural image at reset only. Each bit encodes a visible light.
        code=(occ@np.array([1,2,4],'f')).astype('i')
        target=data['rgb'][0].astype('f')
        mask=abs(data['z'][0]-z)<.001
        if t==0:
            lut=np.ones((8,3))
            for j in range(8):
                which=mask&(code==j)
                if which.sum()>=50:lut[j]=np.median(target[which]/np.maximum(base[which],1.),axis=0)
                elif (code==j).any():lut[j]=np.median((shadow/np.maximum(base,1))[code==j],axis=0)
        tuned=np.clip(base*lut[code],0,255)
        score=lambda b:float(np.abs(target[mask]-b[mask]).mean())
        row=dict(t=t,exposed=int(mask.sum()),bare=score(base),frozen=score(f0['blank'][0]),physics=score(shadow),calibrated=score(tuned),
                 hidden=score(data['blank'][0]),light_coverage=[float(x[0][mask].mean())for x in a],
                 build_s=built-tic,trace_s=traced-built)
        print(row,flush=True)
        result.append(row)
        # Only for inspection. Foreground coloured uniformly on all candidates.
        def expose(p):return np.where(mask[...,None],p,58).astype('uint8')
        pictures.append(np.hstack([expose(p)for p in [target,base,f0['blank'][0],shadow,tuned]]))
        del scene
    cv2.imwrite(str(out/'shadow.jpg'),np.vstack(pictures)[:,:,::-1])
    (out/'shadow.json').write_text(json.dumps(dict(lights=lights,calibration=lut.tolist(),rows=result),indent=2))
if __name__=='__main__':apply(Path(sys.argv[1]))
