"""Test metric visibility independently of the archived renderer's RGB change mask.

Only the reset camera, a fixed clean plate, current geometry and the existing SpatialRT
output enter the reconstruction. Native query frames are read by the scorer separately.
"""
import sys,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from sim_regions82 import main,mesh


def tabletop(cam):
    h,w=480,640
    rot=Rotation.from_quat(cam[[4,5,6,3]]).as_matrix()
    xy,yy=np.meshgrid((np.arange(w)-319.5)/288.13254,(239.5-np.arange(h))/288.13254)
    dirs=np.stack([xy,yy,-np.ones_like(xy)],-1)@rot.T
    plane=(.765-cam[2])/np.minimum(dirs[:,:,2],-1.e-6)
    # The calibrated desktop (one metre across) projects to x=192..503 at row 80.
    # The far edge is ~0.90 m forward of the optical centre.
    board=(abs(plane*dirs[:,:,0]-.09)<=.5)&(abs(plane*dirs[:,:,1]-.40)<=.5)
    return np.where(board,plane+.001,100.).astype('f'),board


def labels(g,poses,cam):
    from sim_atlas66 import zbuf
    rot=Rotation.from_quat(cam[[4,5,6,3]]).as_matrix()
    d,board=tabletop(cam)
    h,w=d.shape
    ids=np.full((h,w),-1,'i')
    for k,r in enumerate(poses):
        x=(g['v'+str(k)]@Rotation.from_quat(r[3:]).as_matrix().T+(r[:3]-cam[:3]))@rot
        x[:,2]*=-1
        x[:,:2]=x[:,:2]*[288.13254,-288.13254]/np.maximum(x[:,2:],1e-7)+[319.5,239.5]
        zbuf(x,g['f'+str(k)].astype('i'),d,ids,k)
    return ids,board


def expand(mask,r):
    return cv2.dilate(mask.astype('uint8'),np.ones((2*r+1,2*r+1),'u1'))>0


def blend(a,b,mask):
    m=cv2.GaussianBlur(mask.astype('f'),(5,5),.85)[...,None]
    return np.rint(a+(b.astype('f')-a)*m).clip(0,255).astype('u1')


@lru_cache(20)
def reset(s,p,i):
    with np.load(p/'input0.npz')as z:
        image=z['main'][i]
        cam=z['view'][i-4]
        pose=z[f'physics{i}']
    plate=np.load(s/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
    g=mesh(p/f'layout{i}')
    tags,table=labels(g,pose,cam)
    # Fixed walls and the bin can be reused wherever they were visible at reset.
    plate=np.where(((~table|expand(tags==0,2))&~expand(tags>0,2))[...,None],image,plate)
    return plate,image,cam,pose,tags,g


def render(out,k,synthetic):
    key,t,i,layout=k
    s=out.parents[1]
    p=s/'accel65'/key/'case/worker'
    plate,first,cam,initial,initial_ids,g=reset(s,p,i)
    with np.load(p/f'input{t}.npz')as r:
        assert np.allclose(cam,r['view'][i-4])
        pose=r[f'physics{i}']
    assert np.allclose(pose[0],initial[0])
    code=f"{key.replace('/','-')}-{i}-{t}"
    uv=synthetic.copy()
    with np.load(out.parent/'surface83'/f'{code}.npz')as z:
        uv.reshape(-1,3)[z['index']]=z['color']
    st=time.perf_counter()
    ids,board=labels(g,pose,cam)
    rendered=expand(ids>=1,1)
    bg=blend(plate,synthetic,rendered)
    mid=time.perf_counter()
    same=np.zeros_like(board)
    for j in range(1,5):
        delta=np.linalg.norm(pose[j,:3]-initial[j,:3])
        turn=abs(pose[j,3:]@initial[j,3:])
        if delta<.001 and turn>.99995:same|=(initial_ids==j)&(ids==j)
    # Stable, visible object pixels can retain their true view-dependent illumination.
    stable=blend(bg,first,same)
    tex=blend(plate,uv,rendered)
    tex=blend(tex,first,same)
    end=time.perf_counter()
    return dict(depth=bg,stable=stable,uv=tex),dict(
        ms=1000*(mid-st),ms_other=1000*(end-mid),static_pixels=int(same.sum()),
        dynamic_pixels=int(rendered.sum()),board=int(board.sum()))


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]),render)
