"""Original pinned SpatialRT kernel, Dojo desktop depth, isolated shadow interventions.

No Kit is launched. A fixed head camera is calibrated at reset, then sees only mesh
transforms. The scorer alone reads the real head view at the query, alongside wrists.
"""
from pathlib import Path
import hashlib,os,sys,time
import numpy as np
import torch
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.spatial.transform import Rotation
from functools import lru_cache

from sim_cpu79 import save
from sim_plate84 import tabletop
from sim_regions82 import main,read
from sim_image79 import device

PIN='SpatialRT-3efb6ca85f67396130b714274e786a7a793dde11'


def matrix(view):
    M=np.eye(4)
    M[:3,3]=view[:3]
    M[:3,:3]=Rotation.from_quat(view[[4,5,6,3]]).as_matrix()
    return M


def record(folder,i,tick):
    with np.load(folder/f'input{tick}.npz')as f:
        ph=f[f'physics{i}']
        cam=f['view'][i-4]
        first=f['main'][i] if not tick else None
        link=f[f'world{i}']
    assert np.isfinite(ph).all() and (np.linalg.norm(ph[:,3:],axis=1)>.8).all()
    link[:,:3,:3]=Rotation.from_quat(ph[:,3:]).as_matrix()
    link[:,:3,3]=ph[:,:3]
    return first,cam,link,ph


def prepare(folder,i):
    from spatialrt.adapters.robolab import _decimate_single_group
    from spatialrt.ops.splitspace import DynamicMeshRegistry
    names=read(folder/f'layout{i}/links.json')['links']
    assert '/dustbin/'in names[0]and all('/bottle/'in k for k in names[1:5])
    registry=DynamicMeshRegistry()
    geom=[]
    with np.load(folder/f'layout{i}/meshes.npz')as z:
        for j,name in enumerate(names):
            v,t,c=(z[f"{k}{j}"]for k in "vfc")
            v,t,c,_,_=_decimate_single_group(v,t,c,np.full(len(v),.4,dtype='f'),None,1800)
            registry.add_link_mesh(v,t,name=name,vertex_colors_rgb=c)
            geom.append((v,c))
    return names,registry,geom


def mapping(n):
    # Exchange pose slots & the per-vertex pose indices together. The triangles, depth
    # order, geometry and lamp parameters stay fixed. Only the four shadow centres move.
    remap=np.arange(n)
    for a,b in zip([0,6,8,11],[1,2,3,4],strict=True):
        remap[a],remap[b]=remap[b],remap[a]
    assert (remap[remap]==np.arange(n)).all()
    return remap


def gpu(x):
    return torch.as_tensor(x,dtype=torch.float32,device='cuda:0')


class Head:
    def __init__(self,root,d,i):
        from sim_spatial_render import GBufferSplitSpaceSensor,camera,remap
        from sim_ground64 import Table
        tick=time.perf_counter()
        self.d,self.i=d,i
        frame,c,link,ph=record(d,i,0)
        self.first=frame
        self.origin=c
        raw=root/'profile58/DE/spatial/worker/usd'
        with np.load(raw/'state0.npz')as z:
            base=z['pose0']
            f=float(z['lens0'][0,0])
        self.offset=c[:3]-base[:3]
        self.camera=matrix(base)
        self.view=gpu(camera(self.camera)[None])
        self.idx=torch.zeros(1,dtype=torch.int32,device='cuda:0')
        self.plate=np.load(raw/'plate0.npz')['im0']
        self.descriptor=Table(d,i,frame,c,ph,self.plate)
        names,registry,geo=prepare(d,i)
        self.n=len(names)
        dep,board=tabletop(c)
        self.board=board
        self.depth=gpu(dep[None]*100.)
        self.plane=np.asarray(dep,dtype=np.float16)
        self.s=GBufferSplitSpaceSensor(registry,self.plate[None].copy(),np.full((1,*dep.shape),1.e4,'f'),1,
                      fov_deg=np.degrees(2*np.arctan(dep.shape[1]/(2*f))),exposure_scale=1.)
        self.native=self.s.v_link.clone()
        self.perm=torch.tensor(mapping(self.n),device='cuda:0')
        self.order=self.perm[self.native.long()].to(self.native.dtype)
        link[:,:3,3]-=self.offset
        poses=self.transforms(link)
        z0=self.s.render(poses,self.view,self.idx,True)[0,:,:,3].float().cpu().numpy()
        colors=[]
        for j,(v,co)in enumerate(geo):
            cols,_=remap(v,link[j],self.camera,f,frame,z0,self.plate,co)
            colors.append(cols)
        self.s.v_col[:,:3].copy_(gpu(np.concatenate(colors)))
        self.s.v_col[:,3].fill_(-1.)
        self.old=self.s.render(poses,self.view,self.idx,False)[0].cpu().numpy().copy()
        self.s.bg_depth.copy_(self.depth)
        init=self.draw(poses,False)
        self.reset_rgb,self.reset_receiver=init[:2]
        self.reset_shifted=self.draw(poses,True)[0]
        self.peak=0
        self.setup_s=time.perf_counter()-tick

    def transforms(self,link):
        from sim_spatial_render import SplitSpaceSensor,pose
        return SplitSpaceSensor.convert_rh_links_to_cuda(gpu(pose(link)[None]))

    def legacy(self,raw,ph):
        moving=abs(raw.astype('f')-self.old).max(-1)>5
        mask=gaussian_filter(maximum_filter(moving.astype('f'),size=7),1.35)
        mixed=(self.first+(raw.astype('f')-self.first)*mask[...,None]).clip(0,255).round().astype('uint8')
        return self.descriptor.variants(mixed,ph)['shadow']

    def draw(self,poses,swapped):
        self.s.v_link.copy_(self.order if swapped else self.native)
        args=poses[:,self.perm,:]if swapped else poses
        frame=self.s.render(args,self.view,self.idx,True)[0].cpu().numpy()
        rgb=np.rint(frame[:,:,:3].astype('f')*255.).clip(0,255).astype('u1')
        return rgb,(frame[:,:,3]==self.plane)&self.board,frame[:,:,3]

    def run(self,t,baseline):
        from sim_spatial_render import MAX_TILE_TRIS
        _,c,link,ph=record(self.d,self.i,t)
        assert np.allclose(c,self.origin)
        link[:,:3,3]-=self.offset
        poses=self.transforms(link)
        self.s.v_link.copy_(self.native)
        self.s.bg_depth.fill_(10000.)
        far=self.s.render(poses,self.view,self.idx,False)[0].cpu().numpy()
        legacy=self.legacy(far,ph)
        self.s.bg_depth.copy_(self.depth)
        raw,ground,z=self.draw(poses,False)
        swap,newground,z2=self.draw(poses,True)
        assert np.array_equal(z,z2)and np.array_equal(ground,newground)
        # Metric Z can change visibility of a body behind the worktop. Separately
        # compare a clean plate, the kernel's original shadow and a changed caster set.
        control=legacy.copy()
        control[ground]=self.plate[ground]
        upstream=control.copy()
        upstream[ground]=raw[ground]
        mapped=control.copy()
        mapped[ground]=swap[ground]
        # Preserve illumination on the exposed fixed surface by applying only the
        # ratio of the new and reset attenuation. No later native frame is used.
        relight=mapped.copy()
        keep=ground&self.reset_receiver
        target=self.first[keep].astype('f')*swap[keep]/np.maximum(self.reset_shifted[keep],1.)
        relight[keep]=np.rint(target).clip(0,255).astype('u1')
        # A paired upper bound for fixing only hidden geometry. Keep the previous
        # approximation of lighting on pixels which were not occluded by the table.
        self.s.v_link.copy_(self.native)
        self.s.bg_depth.fill_(10000.)
        before=self.s.render(poses,self.view,self.idx,True)[0,:,:,3].cpu().numpy()
        hidden=ground&(before<99.)&(before>self.plane)
        fixed=legacy.copy()
        fixed[hidden]=self.plate[hidden]
        self.s.bg_depth.copy_(self.depth)
        # The following timing is only the batched kernel itself with poses on GPU.
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):self.s.render(poses,self.view,self.idx,False)
        end.record();end.synchronize()
        ms=start.elapsed_time(end)/10
        peak=int(self.s.tile_counts.max().item())
        assert peak<MAX_TILE_TRIS
        moving=np.max(abs(raw.astype('i')-swap.astype('i')),2)>0
        return dict(occlusion=fixed,plane=control,standard=upstream,bottles=mapped,relative=relight),dict(
           legacy_mae=float(np.abs(legacy.astype('i')-baseline).mean()),legacy_max=int(abs(legacy.astype('i')-baseline).max()),
           receiver=int(ground.sum()),behind=int(hidden.sum()),changed=int(moving.sum()),off_receiver=int((moving&~ground).sum()),
           init_s=self.setup_s,ms=ms,peak=peak)


@lru_cache(maxsize=4)
def instance(root,d,i):
    return Head(root,d,i)


def variant(out,key,synthetic):
    k,t,i,_=key
    s=out.parents[1]
    return instance(s,s/'accel65'/k/'case/worker',i).run(t,synthetic)


def quick(root):
    from sim_regions82 import paths
    modes=[]
    for src,t,i,index in paths(root):
        p=root/'accel65'/src/'case/worker'
        first,view,links,ph=record(p,i,t)
        assert first is None
        if t==50:
            names,reg,geo=prepare(p,i)
            v=reg.build_dict()
            perm=mapping(len(names))
            recorded=np.asarray(v['v_link'])
            assert np.array_equal(ph[perm][perm[recorded]],ph[recorded])
            depth,valid=tabletop(view)
            assert (depth[valid]>.40).all()and(depth[valid]<1).all()
            modes.append((src,index,int(valid.sum()),len(names),len(geo),len(recorded)))
    print('all observations checked, first',modes[0],'sets',len(modes),flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1])
    s=root.parents[1]
    sys.path.insert(0,str(s/PIN))
    lib=s/PIN/'spatialrt/_bin/libspatialrt_cuda_sm90.so'
    assert hashlib.sha256(lib.read_bytes()).hexdigest().startswith('19b1a5517e')
    if sys.argv[2]=='check':quick(s)
    else:
        print('SpatialRT GPU',device(),flush=True)
        main(root,int(sys.argv[2]),variant,'cuda')
        save(root/'gpu.json',dict(peak_gib=torch.cuda.max_memory_allocated()/2**30))
