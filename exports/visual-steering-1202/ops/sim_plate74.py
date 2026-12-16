"""Audit the fixed-view background assumption from archived poses and native captures only."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import cv2
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'accel72/src'))
from sim_atlas66 import zbuf

def metric(error,mask):
    if not mask.any():return None
    return dict(fraction=round(float(mask.mean()),5),mae=round(float(error[mask].mean()),3),
        p95=round(float(np.percentile(error[mask],95)),3))

def twin():
    answer={}
    for tag in ['accel66/light','accel67/calib']:
        folder=root/tag
        first=np.load(folder/'f0.npz')
        stats=[]
        for f in sorted(folder.glob('f[0-9]*.npz')):
            with np.load(f)as d:
                c=d['blank'][0]
                diff=abs(first['blank'][0].astype(float)-c).mean(-1)
                z=d['empty_z'][0]; zz=first['empty_z'][0]
                valid=(z>0)&(zz>0)&np.isfinite(z)&np.isfinite(zz)
                stats.append(dict(step=int(f.stem[1:]),eye=float(abs(first['eye'][0]-d['eye'][0]).max()),
                     rgb=float(diff.mean()),vary=float((diff>10).mean()),
                     z_1mm=float((abs(z[valid]-zz[valid])>.001).mean()) if valid.any()else None))
        answer[tag]=stats
    return answer

def dojo(j):
    folder=root/'accel61/policy3/0/case/worker'
    g=dict(np.load(folder/f'layout{j}/meshes.npz'))
    names=json.loads((folder/f'layout{j}/links.json').read_text())['links']
    imgs=[]; masks=[];cameras=[]
    for tick in range(0,601,50):
        with np.load(folder/f'input{tick}.npz')as p:
            view=p['view'][j-4];cameras.append(view)
            pose=p[f'physics{j}']
            img=p['main'][j]
        h,w=img.shape[:2]
        tag=np.full((h,w),-1,'i')
        d=np.full(tag.shape,1.e4,'f')
        for k,r in enumerate(pose):
            if not np.isfinite(r).all():raise ValueError((j,k,names[k]))
            v=g['v'+str(k)]
            x=(v@Rotation.from_quat(r[3:]).as_matrix().T+(r[:3]-view[:3]))@Rotation.from_quat(view[[4,5,6,3]]).as_matrix()
            x[:,2]*=-1
            x[:,:2]=x[:,:2]*[288.13254,-288.13254]/np.maximum(x[:,2:],1e-7)+[w*.5-.5,h*.5-.5]
            zbuf(x,g['f'+str(k)].astype('i'),d,tag,k)
        masks.append(cv2.dilate((tag>=0).astype('uint8'),np.ones((9,9),'uint8'))>0)
        imgs.append(img)
    assert np.array_equal(np.stack(cameras),np.repeat(cameras[0][None],len(cameras),0))
    seen=np.zeros((h,w),bool);prior=imgs[0].copy()
    for img,mask in zip(imgs[:11],masks[:11]):
        prior[~mask]=img[~mask]; seen|=~mask
    out=[]
    for idx in (11,12):
        static=~masks[idx]
        reveal=static & masks[0]
        base=np.abs(imgs[idx].astype('f')-imgs[0]).mean(-1)
        recent=np.abs(imgs[idx].astype('f')-prior).mean(-1)
        extra={}
        if j==7:
            src=np.load(root/'accel65'/f'filtered-uv-{idx*50}.npy')
            base_err=np.abs(src.astype('f')-imgs[idx]).mean(-1)
            for period in (0,100,200,500):
                plate=imgs[0].copy()
                known=~masks[0]
                if period:
                    for t in range(period//50,11,period//50):
                        plate[~masks[t]]=imgs[t][~masks[t]]
                        known|=~masks[t]
                adjusted=src.copy()
                update=static&known&masks[0]
                adjusted[update]=plate[update]
                err=np.abs(adjusted.astype('f')-imgs[idx]).mean(-1)
                extra[str(period)]=dict(region=metric(err,reveal),whole=metric(err,np.ones_like(reveal)))
        out.append(dict(control=extra,step=idx*50,static=metric(base,static),initial_reveal=metric(base,reveal),
                      past_reveal=metric(recent,reveal),no_prior=float((static&~seen).mean()),
                      always_visible=metric(base,~np.stack(masks).any(0))))
    return out

if __name__=='__main__':
    out=dict(twin=twin(),dojo={})
    for j in range(4,8):
        out['dojo'][j]=dojo(j)
        (root/'accel74/frq.json').write_text(json.dumps(out))
        print(j,out['dojo'][j][-1],flush=True)
