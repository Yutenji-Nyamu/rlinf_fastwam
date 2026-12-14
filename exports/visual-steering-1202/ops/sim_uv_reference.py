"""CPU diagnostic: full visible geometry, UV atlas sampling after the ray hit.
Uses original USDZ face indices. No truth-frame colour is consulted after calibration.
"""
import sys, os, json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, binary_erosion
from scipy.spatial.transform import Rotation

def atlas(folder,geo,spec):
    from spatialrt.adapters.robolab import _load_texture_rgb_srgb
    j=spec['index']
    face=geo[f'f{j}']
    src=np.load(folder/f'uv{j}.npz')
    idx=src['index']
    if len(face)*3==len(idx):
        corners=np.arange(len(idx)).reshape(-1,3)
    else:
        assert len(face)*2==len(idx)
        u=np.arange(len(idx)).reshape(-1,4)
        corners=np.concatenate([u[:,[0,1,2]],u[:,[0,2,3]]])
    assert np.array_equal(idx[corners],face)
    tex=[_load_texture_rgb_srgb(str(folder/f)) for f in spec['files']]
    assert all(x is not None for x in tex)
    return src['uv'][corners],src['layer'][corners[:,0]],tex

def main(root):
    import open3d as o
    from spatialrt.adapters.robolab import _sample_uv_bilinear_srgb
    capture=root/'round59/DE/spatial/worker'
    output=root/'uv59/DE/spatial/worker'
    output.mkdir(parents=True,exist_ok=True)
    for name in ("measurement.json","observations.npz"):
        if not (output/name).exists():(output/name).symlink_to(capture/name)
    usd=capture/'usd'
    geo=dict(np.load(usd/'meshes.npz'))
    sample=np.load(capture/'spatial-lod.npz')
    alternate=np.load(root/'tex59/DE/spatial/worker/spatial-lod.npz')
    ghost=np.load(root/'deghost/DE/spatial/worker/spatial-lod.npz')
    meta=json.loads((root/'assets/textures.json').read_bytes())
    atlas_data={x['index']:atlas(root/'assets',geo,x) for x in meta}
    sides=('head','left','right')
    keep={k:sample[k] for k in sample.files if k.split('_')[1] in ('native','baked','raw','repeat','mixed')}
    out={}; info={}; fitting={j:[] for j in atlas_data}
    H,W=sample['head_native'].shape[1:3]
    gy,gx=np.mgrid[:H,:W]
    times=[0,50,100,150,200]
    for i,t in enumerate(times):
        st=np.load(usd/f'state{t}.npz')
        world=o.t.geometry.RaycastingScene(nthreads=2)
        for j,M in enumerate(st["transforms"]):
            xyz=np.ascontiguousarray(geo[f"v{j}"]@M[:3,:3].T+M[:3,3],dtype="f")
            gid=world.add_triangles(xyz,geo[f"f{j}"].astype(np.uint32))
            assert j==gid
        for ci,side in enumerate(sides):
            cpose=st[f"pose{ci}"]
            ori=cpose[:3]
            f=float(st[f'lens{ci}'][0,0])
            dirs=np.stack([(gx+.5-W/2)/f,(H/2-gy-.5)/f,-np.ones_like(gx)],2)@Rotation.from_quat(cpose[[4,5,6,3]]).as_matrix().T
            rays=np.concatenate([np.broadcast_to(ori,dirs.shape),dirs],axis=-1).astype('f')
            hits=world.cast_rays(o.core.Tensor(rays),nthreads=2)
            label=hits["geometry_ids"].numpy()
            uv=hits["primitive_uvs"].numpy()
            fid=hits["primitive_ids"].numpy()
            z=hits["t_hit"].numpy()
            dist=(.765-ori[2])/np.minimum(dirs[...,2],-1.e-6)
            table=ori+dirs*dist[...,None]
            behind=(dirs[...,2]<0)&(dist>0)&(dist<z)&(abs(table[...,0]-3.59)<.5)&(abs(table[...,1]+3.65)<.55)
            palette=np.zeros((H,W,3),'f')
            ids=np.zeros((H,W),np.uint8)
            for j,(corners,layers,tex) in atlas_data.items():
                region=(label==j)&~behind
                if not region.any():continue
                y,x=np.where(region)
                face=fid[y,x]
                bary=uv[y,x]
                w=np.c_[1-bary.sum(1),bary]
                pos=(w[...,None]*corners[face]).sum(1)
                for l,pair in enumerate(tex):
                    a=layers[face]==l
                    if a.any():
                        palette[y[a],x[a]]=255*_sample_uv_bilinear_srgb(pair,pos[a])
                        ids[y[a],x[a]]=j
                if i==0:
                    valid=binary_erosion(ids==j,iterations=2)
                    if valid.any(): fitting[j].append(np.c_[palette[valid],sample[side+'_native'][0][valid]])
            out[i,side]=(ids,palette)
            print(t,side, int(np.sum(ids>0)),flush=True)
        del world
    shifts={}
    for j,pairs in fitting.items():
        if not pairs:continue
        arr=np.concatenate(pairs,axis=0)
        shifts[j]=np.median(arr[:,3:]-arr[:,:3],0)
    info["t0_offsets"]={j:v.tolist()for j,v in shifts.items()}
    for side in sides:
        native=sample[side+'_native']
        base=ghost[side+'_feather']
        vertex=alternate[side+'_mixed']
        rgb=base.copy()
        corrected=base.copy()
        detail=base.copy()
        masks=[]
        for i in range(5):
            ids,raw=out[i,side]
            hit=ids>0
            masks.append(hit)
            rgb[i][hit]=np.clip(raw[hit],0,255).round()
            for j in atlas_data:
                mask=ids==j
                corrected[i][mask]=np.clip(raw[mask]+shifts.get(j,0.),0,255).round()
            if hit.any():
                blur=lambda x:gaussian_filter(x,(2,2,0))
                edge=raw-blur(raw)/np.maximum(blur(hit[...,None].astype('f')),1e-6)
                detail[i][hit]=np.clip(base[i][hit]+edge[hit],0,255).round()
        hits=np.stack(masks)
        info[side]={"texels_by_frame":hits.sum((1,2)).tolist()}
        for tag,pixels in [('feather',base),('vertex',vertex),('uv',rgb),('tint',corrected),('detail',detail)]:
            if tag!='vertex':keep[side+'_'+tag]=pixels
            diff=abs(pixels[1:].astype('f')-native[1:])
            info[side][tag]=dict(mae=float(diff.mean()),frame_mae=diff.mean((1,2,3)).tolist(),
                   visible_mae=float(diff[hits[1:]].mean()) if hits[1:].any() else None)
        print(side,info[side],flush=True)
    (output/'metrics.json').write_text(json.dumps(info,indent=2))
    np.savez(output/'spatial-lod.npz',**keep)

if __name__=='__main__':main(Path(sys.argv[1]))
