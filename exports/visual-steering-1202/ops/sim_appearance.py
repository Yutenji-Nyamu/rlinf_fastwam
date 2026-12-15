"""Diagnose link appearance vs disoccluded table. Open3D supplies an offline ID pass only."""
from pathlib import Path
import json, sys, time
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,maximum_filter,binary_erosion
from scipy.spatial.transform import Rotation
import open3d as o

def study(root):
    start=time.perf_counter()
    dst=root/'shadow/DE/spatial/worker'
    raw=root.parent/'profile58/DE/spatial/worker/usd'
    geo=np.load(raw/'meshes.npz')
    frames=np.load(root.parent/'accel59/uv59/DE/spatial/worker/spatial-lod.npz')
    bg=np.load(raw/'plate0.npz')['im0']
    names=[n.split('/')[-1]for n in json.loads((raw/'links.json').read_bytes())["links"]]
    data=dict(np.load(dst/'spatial-lod.npz'))
    gt=data['head_native'];old=data['head_leftdetail']
    y,x=np.mgrid[:bg.shape[0],:bg.shape[1]]
    seen=[]
    for t in range(0,201,50):
        st=np.load(raw/f"state{t}.npz")
        c=st['pose0'];f=st['lens0'][0,0];R=Rotation.from_quat(c[[4,5,6,3]]).as_matrix()
        dirs=np.stack([(x+.5-bg.shape[1]/2)/f,(bg.shape[0]/2-y-.5)/f,-np.ones_like(x)],-1)@R.T
        table=c[:3]+dirs*((.765-c[2])/np.minimum(-1.e-7,dirs[:,:,2:]))
        tableok=(abs(table[:,:,0]-3.59)<.5)&(abs(table[:,:,1]+3.65)<.55)&(dirs[:,:,2]<0)
        # Reuse only the first plate. Identify newly uncovered parts of the table.
        path=dst/f'id-{t}.npz'
        if not path.is_file():
            scene=o.t.geometry.RaycastingScene(nthreads=2)
            for j,ph in enumerate(st["physics"]):
                mat=st["transforms"][j].copy()
                if np.isfinite(ph).all() and np.linalg.norm(ph[3:])>.8:
                    mat[:3,:3]=Rotation.from_quat(ph[3:]).as_matrix()
                    mat[:3,3]=ph[:3]
                verts=geo[f'v{j}']@mat[:3,:3].T+mat[:3,3]
                i=scene.add_triangles(np.ascontiguousarray(verts,dtype='f'),geo[f'f{j}'].astype('uint32'))
                assert i==j
            rays=np.concatenate([np.broadcast_to(c[:3],dirs.shape),dirs],axis=-1)
            hit=scene.cast_rays(o.core.Tensor(rays.astype('f')),nthreads=2)
            ids=hit['geometry_ids'].numpy().astype('i')
            z=hit['t_hit'].numpy()
            ids[tableok&(z>(.765-c[2])/np.minimum(-1.e-7,dirs[:,:,2])+.002)]=-1
            np.savez(path,ids=ids,n=hit['primitive_normals'].numpy())
            del scene,hit
        buf=np.load(path)
        seen.append((buf['ids'],buf['n'],st["physics"]))
    masks=np.stack([a[0]for a in seen])
    normal=np.stack([a[1]for a in seen])
    white=np.isin(masks,[i for i,n in enumerate(names) if n in ("link3","camera")])
    arm=(masks>=5)&(masks<=15)
    # Camera housing and link3 use a light material, other moving X5 links are dark.
    light=np.abs(normal@np.array([.22,-.38,.9]))
    luminance=np.where(white,170.+72*light,12.+31*light)
    moving=(np.abs(frames['head_mixed'].astype('f')-frames['head_mixed'][0]).max(-1)>4)
    region=gaussian_filter(maximum_filter(moving.astype('f'),size=(1,7,7)),(0,1.3,1.3))
    def blend(src,tgt,wt):
        return (src+(tgt.astype('f')-src)*wt[...,None]).clip(0,255).round().astype('uint8')
    weight=region*arm
    shade=blend(old,luminance[...,None],weight)
    whiteonly=blend(old,luminance[...,None],weight*white)
    blackonly=blend(old,luminance[...,None],weight*(~white))
    # Table receives light from the arms. Include motion of both arms in the shadow footprint.
    powers=[]
    for ids,n,poses in seen:
        density=np.zeros_like(x,dtype='f')
        for j in [6,8,9,10,11,12,13,14,15,17,19,20,21,22,23,24,25,26]:
            h=max(poses[j,2]-.765,0)
            dx=table[:,:,0]-poses[j,0]-.1*h
            dy=table[:,:,1]-poses[j,1]-.1*h
            radius=.043+h*.33
            density+=.115*np.exp(-(dx*dx+dy*dy)/(radius*radius))/(1+2*h)
        powers.append(np.minimum(.40,density))
    todark=np.stack(powers)*(masks<0)*tableok*maximum_filter(moving,size=(1,35,35))
    def mask_bg(a):
        return blend(a,np.zeros_like(a),todark)
    # Oracle variants are diagnostic bounds only. Never give these images to a rollout.
    probes={'warp':whiteonly,'fixed':blackonly,'guard':shade,'wide':mask_bg(old),'feather':mask_bg(shade),
            'nearplate':blend(old,gt,arm.astype('f')),'wideplate':blend(old,gt,(~arm).astype('f'))}
    results={}
    for tag,im in dict(probes,leftdetail=old).items():
        for side in ("left","right"):data[side+"_"+tag]=data[side+"_leftdetail"]
        data["head_"+tag]=im
        results[tag]=[float(abs(b.astype("f")-a).mean()) for a,b in zip(gt[1:],im[1:])]
    stats=[]
    for j in range(5,16):
        mask=(masks==j)
        if mask[1:].any():
            stats.append((names[j],int(mask[0].sum()),int(mask[1:].sum()),round(float(gt[1:][mask[1:]].mean()),1),
                          round(float(old[1:][mask[1:]].mean()),1),round(float((abs(gt[1:].astype('f')-old[1:])*mask[1:,...,None]).mean()),3)))
    print(stats)
    print({k:round(float(np.mean(v)),3) for k,v in results.items()})
    (dst/'arms.json').write_text(json.dumps(dict(by_frame=results,stats=stats,offline_s=time.perf_counter()-start),indent=2))
    np.savez(dst/'staged.npz',**data)
    (dst/'staged.npz').replace(dst/'spatial-lod.npz')
if __name__=="__main__":study(Path(sys.argv[1]))
