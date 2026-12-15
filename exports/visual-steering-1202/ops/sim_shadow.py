"""Dojo head camera diagnostic. Warp only first-frame illumination onto the moving table footprint."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter,map_coordinates,distance_transform_edt
from scipy.spatial import ConvexHull
from PIL import Image,ImageDraw

def estimate(root):
    prior=root.parent/'accel59/uv59/DE/spatial/worker'
    src=root.parent/'profile58/DE/spatial/worker'
    dst=root/'shadow/DE/spatial/worker'
    dst.mkdir(exist_ok=True,parents=True)
    for name in ["measurement.json","observations.npz"]:
        if not (dst/name).exists():(dst/name).symlink_to(src/name)
    seq=[dict(np.load(src/f"usd/state{t}.npz"))for t in (0,50,100,150,200)]
    mesh=np.load(src/"usd/meshes.npz")
    frames=np.load(prior/'spatial-lod.npz')
    out={k:frames[k] for k in frames.files if k.split('_')[1] in ['native','raw','baked','repeat','leftdetail']}
    ref=out['head_leftdetail'];gt=out['head_native'];repeat=out['head_repeat']
    bg=np.load(src/'usd/plate0.npz')["im0"]
    H,W=bg.shape[:2]
    assert ref.shape[1:]==bg.shape
    M=seq[0]['view0'].copy()
    cam=seq[0]['pose0']
    M[:3,:3]=Rotation.from_quat(cam[[4,5,6,3]]).as_matrix()
    M[:3,3]=cam[:3]
    f=seq[0]["lens0"][0,0]
    rows,cols=np.mgrid[:H,:W]
    rays=np.stack([(cols+.5-W/2)/f,(H/2-rows-.5)/f,-np.ones_like(rows)],-1)@M[:3,:3].T
    Z=.765
    xy=M[:3,3]+rays*((Z-M[2,3])/np.minimum(rays[:,:,2:],-1.e-7))
    table=(abs(xy[...,0]-3.59)<.5)&(abs(xy[...,1]+3.65)<.55)&(rays[...,2]<0)
    def project(x):
        q=(x-M[:3,3])@M[:3,:3]
        return np.stack([W/2-.5-f*q[...,0]/q[...,2],H/2-.5+f*q[...,1]/q[...,2]],-1)
    def footprint(v):
        pts=project(v)
        patch=Image.new('L',(W,H))
        ImageDraw.Draw(patch).polygon([tuple(a) for a in pts[ConvexHull(pts).vertices]],fill=1)
        return np.array(patch,dtype=bool)
    def obj(s,j):
        p=s["physics"][j]
        return mesh["v"+str(j)]@Rotation.from_quat(p[3:]).as_matrix().T+p[:3]
    base=(bg.astype('f').mean(-1)+10)
    b0=(frames['head_mixed'][0]!=bg).any(-1)
    # Reference illumination on first-frame background only. No other policy frames used.
    ratio=(1-(gt[0].astype('f').mean(-1)+10)/base).clip(0,.55)
    shadow0=gaussian_filter(ratio*(~b0),3)/np.maximum(gaussian_filter((~b0).astype('f'),3),.12)
    paths={tag:[] for tag in ["soft","linear","depth","surface"]}
    info=[]
    for i,s in enumerate(seq):
        occ=(frames['head_mixed'][i]!=bg).any(-1)
        occlusion=table&~occ
        mapped=np.zeros_like(base);ao=mapped.copy()
        for j in range(1,5):
            xyz=obj(s,j)
            z=xyz[:,2].min()
            scale=np.exp(-max(z-Z,0)/.05)
            plane=xyz.copy();plane[:,2]=Z
            mask=footprint(plane)
            fall=gaussian_filter(mask.astype('f'),7)*scale
            ao+=fall
            uv=project(xy+np.r_[obj(seq[0],j).mean(0)[:2]-xyz.mean(0)[:2],0])
            mapped+=map_coordinates(shadow0,[uv[...,1],uv[...,0]],order=1)*fall
        faded=np.abs(ref[i].astype("f")-bg).max(-1)<4
        use=occlusion & faded
        entry={"frame":50*i,"active":int((use&(ao>.05)).sum())}
        for tag,atten in [("soft",.12*ao),("linear",.28*ao),("depth",mapped),("surface",.18*ao+mapped*.5)]:
            new=(ref[i]*(1-np.clip(use*atten,0,.5)[...,None])).round().astype('uint8')
            paths[tag].append(new)
        for label,mask in [('changed',abs(ref[i].astype("i")-gt[0]).max(-1)>3),('background',occlusion),('foreground',occ),('table_contact',use&(ao>.05))]:
            err=abs(ref[i].astype('f')-gt[i])
            entry[label]=[round(float(mask.mean()),4),round(float((err*mask[...,None]).mean()),4)]
        info.append(entry)
    scores={}
    for tag,arr in paths.items():
        for side in ["left","right"]:out[side+"_"+tag]=out[side+"_leftdetail"]
        out["head_"+tag]=np.stack(arr)
    for tag in ("leftdetail","repeat",*paths):
        scores[tag]=float(abs(out["head_"+tag][1:].astype("f")-gt[1:]).mean())
    (dst/"pixels.json").write_text(json.dumps(dict(scores=scores,split=info),indent=2))
    print(scores,info[-1])
    np.savez(dst/'spatial-lod.npz',**out)
if __name__=="__main__":estimate(Path(sys.argv[1]))
