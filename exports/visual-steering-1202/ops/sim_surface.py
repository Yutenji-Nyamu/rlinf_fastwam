"""Reproject link surfaces from one calibration frame with a native depth test.

The head camera only reuses its first background. Moving wrists are diagnostic:
their empty backgrounds are provided by the native simulator for each view.
"""
import numpy as np
import torch
from spatialrt.ops.splitspace import GBufferSplitSpaceSensor


def test(reg,side,idx,bg,plate,repeats,view,mats,f,poses,cams,indices,live,truth,real,outputs,stats,metrics,benchmark,only_warp=False):
    N,H,W,_=bg.shape
    key=f"z{idx}"
    def scene_z(row,eye):
        if key in row:
            return row[key]
        # On some Kit builds adding annotators after startup returns no data.
        # In that case intersect rays with the actual work surface instead.
        u,y=np.meshgrid((np.arange(W)+.5-W/2)/f,(H/2-np.arange(H)-.5)/f)
        rays=np.stack([u,y,-np.ones_like(u)],-1)@eye[:3,:3].T
        d=(.765-eye[2,3])/np.minimum(rays[...,2],-1.e-6)
        pos=eye[:3,3]+rays*d[...,None]
        # Eval layout 1/put_bottles_into_dustbin_0, tabletop centred at
        # (0.09,-0.05,0.74), extents (1.0,1.1,0.05), env origin (3.5,-3.6,0).
        table=(abs(pos[...,0]-3.59)<.5)&(abs(pos[...,1]+3.65)<.55)&(rays[...,2]<0)
        return np.where(table,d,100.)
    stats["plane_xy"]=[3.59,-3.65,1.,1.1]
    stats["from_camera"]=[key in row for row in plate]
    z=np.stack([scene_z(row,eye) for row,eye in zip(plate,view)])
    if side=="head": z[:]=z[0].copy()
    depth=np.where(np.isfinite(z)&(z>.01)&(z<100),100*z,10000).astype("f")
    assert (depth[0]<10000).any()
    live.bg_depth.copy_(torch.as_tensor(depth))
    def direct(p,c,d):
        return live.render(p,c,d,False)
    # Use a second 8-bit colour buffer to identify the visible link.
    ids=GBufferSplitSpaceSensor(reg,np.zeros_like(bg),depth,N,
                               fov_deg=np.degrees(2*np.arctan(W/(2*f))),exposure_scale=1.)
    ids.v_col[:,0]=(ids.v_link.float()+1)/255
    ids.v_col[:,3]=-1.
    first=torch.as_tensor(truth[0],device='cuda')
    plate_gpu=torch.as_tensor(bg,device='cuda')
    label0=ids.render(poses[:1],cams[:1],indices[:1],False)[0,:,:,0].clone().long()
    depth0=live.render(poses[:1],cams[:1],indices[:1],True)[0,:,:,3].float().clone()
    if key in repeats[0]:
        anchor=torch.as_tensor(repeats[0][key],device="cuda")
        source_z=torch.where(torch.isfinite(anchor)&(anchor>0),anchor,depth0)
    else:source_z=depth0
    gpu=lambda a:torch.as_tensor(a,dtype=torch.float32,device='cuda')
    v=gpu(view)
    m=gpu(mats)
    # Camera-space point now -> link local -> reference camera. A held wrist
    # housing may be stationary *in camera space* even with moving world pose.
    rel=torch.linalg.inv(v)[:,None] @ m
    guide=rel[:1].clone()
    rows,cols=torch.meshgrid(torch.arange(H,device="cuda"),torch.arange(W,device="cuda"),indexing="ij")
    rx=(cols+.5-W/2)/f
    ry=(H/2-rows-.5)/f
    def combined(p,c,d,k,flavor):
        label=ids.render(p,c,d,False)[...,0].long()
        rendered=live.render(p,c,d,True)
        rgb=(rendered[...,:3].float()*255+.5).clamp(0,255).byte()
        # The upstream soft-shadow approximation uses hard-coded caster indices.
        # Preserve the measured background on pixels outside moving geometry.
        rgb=torch.where((label==0)[...,None],plate_gpu[k],rgb)
        if flavor=="surface":return rgb
        R=rel[k]
        A=guide[:,:,:3,:3]@R[:,:,:3,:3].transpose(-1,-2)
        b=guide[:,:,:3,3]-(A@R[:,:,:3,3,None]).squeeze(-1)
        if flavor=="rigid":
            stable=((A-torch.eye(3,device="cuda")).abs().amax((2,3))<.003)&(b.abs().amax(2)<.0007)
            mask=stable.gather(1,(label-1).clamp_min(0).flatten(1)).view_as(label)
            return torch.where((mask & (label==label0)&(label>0))[...,None],first,rgb)
        lut=torch.cat((A,b[...,None]),-1).reshape(-1,12)
        M=lut[(label-1).clamp_min(0)+torch.arange(label.size(0),device="cuda")[:,None,None]*A.shape[1]]
        dist=rendered[...,3].float()
        def transform(i):
            return (M[...,i]*rx+M[...,i+1]*ry-M[...,i+2])*dist+M[...,i+3]
        D=-transform(8)
        u=(W/2+f*transform(0)/D.clamp_min(.002)).floor().long()
        y=(H/2-f*transform(4)/D.clamp_min(.002)).floor().long()
        ok=(u>=0)&(u<W)&(y>=0)&(y<H)&(D>.005)&(label>0)
        y=y.clamp(0,H-1)
        u=u.clamp(0,W-1)
        ok &= (label==label0[y,u])&((D-source_z[y,u]).abs()<.006)
        warped=torch.where(ok[...,None],first[y,u],rgb)
        if flavor=="warp":return warped
        F=torch.nn.functional
        if side=="head":
            # Fixed camera only. Exclude BOTH silhouettes at disocclusion.
            stable=((A-torch.eye(3,device="cuda")).abs().amax((2,3))<.003)&(b.abs().amax(2)<.0007)
            mask=F.pad(stable,(1,0),value=True).gather(1,label.flatten(1)).view_as(label)
            same=(label==label0)&mask
            if flavor in ("guard","soft","linear"):
                same=F.max_pool2d((~same).float()[:,None],9,1,4)[:,0]==0
            warped=torch.where(same[...,None],first,warped)
        else:
            same=torch.zeros_like(ok)
        if flavor in ("fixed","guard"):return warped
        if flavor=="linear":
            grid=torch.stack((2*f*transform(0)/W,-2*f*transform(4)/H),-1)/D.clamp_min(.002)[...,None]
            source=first.float().permute(2,0,1)[None].expand(label.size(0),-1,-1,-1)
            filt=F.grid_sample(source,grid,mode="bilinear",padding_mode="border",align_corners=False)
            warped=torch.where((ok & ~same)[...,None],filt.permute(0,2,3,1).round().byte(),warped)
        # Approximate native edge filtering only at link boundaries.
        l=label.float()[:,None]
        edge=(F.max_pool2d(l,3,1,1)+F.max_pool2d(-l,3,1,1))[:,0]>0
        blur=F.avg_pool2d(warped.float().permute(0,3,1,2),3,1,1,count_include_pad=False)
        return torch.where((edge & ~same)[...,None],blur.permute(0,2,3,1).round().byte(),warped)
    stats["bg_depth_med"]=float(np.median(depth[0]))
    stats["depth_ok"]=float((depth<1e4).mean())
    for mode in (("warp","fixed","guard","soft","linear") if only_warp else ("depth","surface","rigid","warp")):
        def go(a,b):
            if mode=="depth":
                return direct(poses[a:b],cams[a:b],indices[a:b])
            return combined(poses[a:b],cams[a:b],indices[a:b],slice(a,b),mode)
        frames=go(0,N).cpu().numpy().copy()
        stat=metrics(frames,truth,real)
        stat["single_ms"]=benchmark(lambda:go(2,3))
        stat["batch4_ms"]=benchmark(lambda:go(1,5))
        stats["mixed" if only_warp and mode=="warp" else mode]=stat
        outputs[side+"_"+mode]=frames
        print("refine",side,mode,round(stat["mae"],3),round(stat["batch4_ms"],3),flush=True)
    stats["lod_batch4_ms"]=benchmark(lambda:direct(poses[1:5],cams[1:5],indices[1:5]))
