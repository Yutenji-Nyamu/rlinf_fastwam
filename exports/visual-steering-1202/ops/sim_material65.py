"""Diagnostic for the rotating bottle. Reuse USDZ face-corner UV and measure object pixels only.
The sole calibration frame is frame zero. Other head images are used only to compute error.
"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import open3d as o
from scipy.spatial.transform import Rotation


def bench(root):
    cv2.setNumThreads(1)
    data=root.parent/'accel61/policy3/0/case/worker'
    with np.load(data/'layout7/meshes.npz') as z:
        v,tri=z['v3'],z['f3']
    folder=root/'uvtest'
    item=next(x for x in json.loads((folder/'textures.json').read_bytes()) if x['asset']==50)
    assert item['index']==3
    textures=[cv2.imread(str(folder/s))[:,:,::-1].copy() for s in item['files']]
    with np.load(folder/'uv3.npz') as z:
        assert np.array_equal(tri,z['index'].reshape(-1,3))
        corners=z['uv'].reshape(-1,3,2)
        layers=z['layer'][::3]
    # USDZ asset 50. Both baseColorTex shaders report these values.
    # Transform in the top-left texture convention before periodic sampling.
    scale=np.array([39.37008,39.37008])
    offset=np.array([0.,-38.37008])
    world=o.t.geometry.RaycastingScene(nthreads=2)
    world.add_triangles(v.astype(np.float32),tri.astype(np.uint32))
    records=[]
    for tick in [0,500,550,600]:
        with np.load(data/f'input{tick}.npz') as z:
            view,pose,gt=z['view'][3],z['physics7'][3],z['main'][7]
        assert 0.74<pose[2]<0.90
        H,W=gt.shape[:2]
        mat=Rotation.from_quat(pose[3:]).as_matrix()
        camera=Rotation.from_quat(view[[4,5,6,3]]).as_matrix()
        ori=(view[:3]-pose[:3])@mat
        y,x=np.mgrid[:H,:W]
        rays=np.stack([(x+.5-W/2)/288.13254,(H/2-y-.5)/288.13254,-np.ones_like(x)],-1)@camera.T@mat
        results=world.cast_rays(o.core.Tensor(np.concatenate([np.broadcast_to(ori,rays.shape),rays],axis=-1).astype('f')),nthreads=2)
        region=np.isfinite(results['t_hit'].numpy())
        interior=cv2.erode(region.astype('uint8'),np.ones((5,5),np.uint8))>0
        ids=results['primitive_ids'].numpy()[region]
        bc=results['primitive_uvs'].numpy()[region]
        uv=(corners[ids]*np.c_[1-bc.sum(1),bc][...,None]).sum(1)
        norm=results['primitive_normals'].numpy()[region]@mat.T
        pal=[]
        for key in ('raw','usd','gltf'):
            tex=np.full((len(ids),3),255.,'f')
            for j,t in enumerate(textures):
                use=layers[ids]==j
                if not use.any():continue
                st=uv[use].copy()
                if key=='usd':st=st*scale+offset
                if key=='gltf':
                    st[:,1]=1-st[:,1]
                    st=st*scale+offset
                    st[:,1]=1-st[:,1]
                coords=st*[t.shape[1],-t.shape[0]]+[-.5,t.shape[0]-.5]
                tex[use]=cv2.remap(t,coords.astype('f')[:,None],None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE if key=='raw' else cv2.BORDER_WRAP)[:,0]
            pal.append(tex)
        bare,usd,tex=pal
        # Separate base colour from directional brightness, fitted on initial visible surface.
        fit=np.column_stack([tex/255.,norm,np.ones(len(ids))])
        if not tick:
            pick=interior[region]
            weights=np.linalg.solve(fit[pick].T@fit[pick]+np.eye(fit.shape[-1])*3,fit[pick].T@gt[interior].astype(float))
            continue
        prior=np.load(root/f'hull7-{tick}.npy')
        scores=dict(tick=tick,count=int(interior.sum()))
        def err(img):
            return float(np.mean(abs(img[interior].astype(float)-gt[interior])))
        scores['current']=err(prior)
        images=[gt,prior]
        for k,c in [('uv',bare),('usd',usd),('gltf',tex),('lit',fit@weights)]:
            new=prior.copy()
            new[region]=np.clip(c,0,255).round().astype(np.uint8)
            scores[k]=err(new)
            images.append(new)
            if k=='gltf':
                # Test a local antialiasing filter and a separate diffuse approximation.
                np.save(root/f'raw-uv-{tick}.npy',new)
                for key,col in [('filtered',tex),('diffuse',tex*(.78+.23*np.maximum(0,norm[:,2:]))+6)]:
                    scene=new.copy()
                    scene[region]=np.clip(col,0,255).round().astype(np.uint8)
                    patch=cv2.GaussianBlur(scene,(5,5),.85)
                    region2=cv2.dilate(region.astype(np.uint8),np.ones((3,3),np.uint8))>0
                    scene[region2]=patch[region2]
                    np.save(root/f'{key}-uv-{tick}.npy',scene)
                    images.append(scene)
                    scores[key]=err(scene)
        ys,xs=np.where(region)
        cut=(slice(ys.min()-12,ys.max()+13),slice(xs.min()-12,xs.max()+13))
        cv2.imwrite(str(root/f'uv-scale-{tick}.png'),np.hstack([a[cut] for a in images])[:,:,::-1])
        records.append(scores)
    print(records)
    (root/'uv-scale.json').write_text(json.dumps(records))


if __name__=='__main__':
    bench(Path(sys.argv[1]))
